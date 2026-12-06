from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from slrresearch.prompts.writing_prompts import (
    build_writing_prompt,
    build_writing_system_prompt,
)
from slrresearch.rag.embedding_provider import EmbeddingProvider
from slrresearch.rag.writing_retriever import WritingRetriever
from slrresearch.schemas.research_question import ResearchQuestion
from slrresearch.schemas.writing import (
    WritingChunk,
    WritingLLMOutput,
    WritingResult,
)
from slrresearch.services.llm_service import invoke_model
from slrresearch.validators.writing_validator import WritingValidator


class WritingAgent:
    """
    Agent autonome responsable de rédiger une synthèse scientifique structurée
    pour chaque Research Question à partir des données d'extraction, avec
    retrieval Top-K et validation stricte des preuves et provenances.
    """

    def __init__(
        self,
        model: Any,
        provider: str = "demo",
        top_k: int = 5,
        embedding_provider: EmbeddingProvider | None = None,
        retriever: WritingRetriever | None = None,
        validator: WritingValidator | None = None,
    ):
        self.model = model
        self.provider = provider
        self.retriever = retriever or WritingRetriever(
            top_k=top_k,
            embedding_provider=embedding_provider,
        )
        self.validator = validator or WritingValidator()

    @staticmethod
    def _extract_json(content: str) -> dict[str, Any]:
        """Extrait un objet JSON valide depuis la réponse textuelle du LLM."""
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            content.strip(),
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s*```$", "", cleaned)

        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start < 0 or end < start:
            raise ValueError(
                "Aucun objet JSON trouvé dans la réponse du Writing LLM."
            )

        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as error:
            raise ValueError(
                "Le Writing LLM a retourné un JSON invalide."
            ) from error

        if not isinstance(data, dict):
            raise ValueError("Le résultat JSON du Writing LLM doit être un objet.")

        return data

    def _invoke_llm(
        self,
        research_question: str,
        chunks: list[WritingChunk],
        question_id: str,
    ) -> WritingLLMOutput:
        system_prompt = build_writing_system_prompt()
        user_prompt = build_writing_prompt(
            research_question=research_question,
            chunks=chunks,
            question_id=question_id,
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        response = invoke_model(
            model=self.model,
            messages=messages,
            provider=self.provider,
        )

        raw_data = self._extract_json(response.content)
        return WritingLLMOutput.model_validate(raw_data)

    def _build_insufficient_result(
        self,
        question_id: str,
        question_text: str,
    ) -> WritingResult:
        answer = (
            "Les données extraites disponibles sont insuffisantes pour "
            f"répondre de manière fiable à la question '{question_text}'. "
            "Aucune preuve pertinente n'a été retrouvée dans les articles analysés."
        )
        llm_output = WritingLLMOutput(
            synthetic_answer=answer,
            insufficient_information=True,
            similarities=[],
            differences=[],
            findings=[],
            confidence=0.0,
        )
        validation = self.validator.validate(
            research_question=question_text,
            llm_output=llm_output,
            retrieved_chunks=[],
        )
        return WritingResult(
            question_id=question_id,
            research_question=question_text,
            synthetic_answer=llm_output.synthetic_answer,
            findings=[],
            similarities=[],
            differences=[],
            referenced_papers=[],
            retrieved_chunks=[],
            insufficient_information=True,
            confidence=validation.confidence,
            validation_status=validation.status,
            validation_issues=validation.issues,
        )

    def run(
        self,
        research_question: ResearchQuestion | str,
        extraction_results: Any,
        question_id: str | None = None,
        top_k: int | None = None,
        paper_titles: dict[str, str] | None = None,
    ) -> WritingResult:
        """
        Exécute le workflow complet du Writing Agent pour une Research Question :
        1. Retrieve Top-K chunks
        2. Analyze retrieved chunks & generate synthesis
        3. Validate evidence and provenance
        4. Return WritingResult
        """
        if isinstance(research_question, ResearchQuestion):
            resolved_qid = question_id or research_question.identifier
            question_text = research_question.question.strip()
        else:
            resolved_qid = (question_id or "RQ1").strip() or "RQ1"
            question_text = str(research_question).strip()

        if not question_text:
            raise ValueError("La Research Question ne doit pas être vide.")

        # 1. Retrieve Top-K chunks
        retrieved_chunks = self.retriever.retrieve(
            research_question=question_text,
            extraction_results=extraction_results,
            question_id=resolved_qid,
            top_k=top_k,
            paper_titles=paper_titles,
        )

        # 2. Aucun chunk pertinent -> réponse prudente sans appel LLM halluciné
        if not retrieved_chunks:
            return self._build_insufficient_result(
                question_id=resolved_qid,
                question_text=question_text,
            )

        # 3. Générer la synthèse scientifique avec le LLM
        llm_output = self._invoke_llm(
            research_question=question_text,
            chunks=retrieved_chunks,
            question_id=resolved_qid,
        )

        # 4. Valider les preuves et les provenances
        validation = self.validator.validate(
            research_question=question_text,
            llm_output=llm_output,
            retrieved_chunks=retrieved_chunks,
        )

        # 5. Extraire les références uniques des articles cités
        seen_papers: set[str] = set()
        referenced_papers: list[str] = []
        for finding in llm_output.findings:
            pid = finding.source.paper_id
            if pid not in seen_papers:
                seen_papers.add(pid)
                referenced_papers.append(pid)

        return WritingResult(
            question_id=resolved_qid,
            research_question=question_text,
            synthetic_answer=llm_output.synthetic_answer,
            findings=llm_output.findings,
            similarities=llm_output.similarities,
            differences=llm_output.differences,
            referenced_papers=referenced_papers,
            retrieved_chunks=retrieved_chunks,
            insufficient_information=llm_output.insufficient_information,
            confidence=validation.confidence,
            validation_status=validation.status,
            validation_issues=validation.issues,
        )
