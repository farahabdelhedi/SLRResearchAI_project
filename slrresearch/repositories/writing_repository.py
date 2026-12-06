from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from slrresearch.core.adaptive_rag.contracts import (
    ExtractionAgentResult,
    ExtractionResult,
    RetrievalProvenance,
    RetrievedChunk,
)
from slrresearch.schemas.evidence_extraction import (
    Chunk,
    ProposedEvidence,
    VerifiedEvidence,
)
from slrresearch.schemas.writing import (
    WritingChunk,
    WritingWorkflowResult,
)


class WritingResultNotFoundError(FileNotFoundError):
    """Levée lorsqu'un rapport de rédaction demandé n'existe pas."""


class WritingRepository:
    """
    Charge et normalise les données produites par l'Extraction Agent,
    et gère la persistance des résultats du Writing Agent.
    """

    def __init__(self, storage_dir: Path | str | None = None):
        if storage_dir is None:
            project_root = Path(__file__).resolve().parents[2]
            storage_dir = project_root / "data" / "writing"

        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _get_result_path(self, project_id: str) -> Path:
        if not project_id or Path(project_id).name != project_id:
            raise ValueError("Identifiant de projet invalide.")

        return self.storage_dir / f"{project_id}.json"

    def save_result(
        self,
        project_id: str,
        result: WritingWorkflowResult,
    ) -> Path:
        """Enregistre un résultat de rédaction au format JSON de façon atomique."""
        path = self._get_result_path(project_id)
        data = result.model_dump(mode="json")
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(data, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_path.replace(path)
        return path

    def get_result(self, project_id: str) -> WritingWorkflowResult:
        """Charge un résultat de rédaction précédemment sauvegardé."""
        path = self._get_result_path(project_id)
        if not path.exists():
            raise WritingResultNotFoundError(
                f"Résultat de rédaction introuvable : {project_id}"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return WritingWorkflowResult.model_validate(data)

    @classmethod
    def load_from_json_file(
        cls,
        file_path: Path | str,
        paper_titles: dict[str, str] | None = None,
    ) -> list[WritingChunk]:
        """Charge et normalise des résultats d'extraction depuis un fichier JSON."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Fichier d'extraction introuvable : {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.load_extraction_chunks(payload, paper_titles=paper_titles)

    @classmethod
    def load_extraction_chunks(
        cls,
        extraction_results: Any,
        paper_titles: dict[str, str] | None = None,
    ) -> list[WritingChunk]:
        """
        Convertit les différentes structures d'extraction du projet
        en une liste homogène de WritingChunk avec preuves et provenances.
        """
        if extraction_results is None:
            return []

        titles = paper_titles or {}

        # Fichier JSON
        if isinstance(extraction_results, (str, Path)):
            return cls.load_from_json_file(
                extraction_results,
                paper_titles=titles,
            )

        # ExtractionWorkflowResult (accès par attribut pour éviter un import lourd)
        if hasattr(extraction_results, "extraction_result"):
            return cls.load_extraction_chunks(
                extraction_results.extraction_result,
                paper_titles=titles,
            )

        # ExtractionAgentResult
        if isinstance(extraction_results, ExtractionAgentResult):
            chunks: list[WritingChunk] = []
            for item in extraction_results.results:
                chunks.extend(
                    cls._from_extraction_result(item, paper_titles=titles)
                )
            return cls._deduplicate_chunks(chunks)

        # ExtractionResult (pour une seule RQ)
        if isinstance(extraction_results, ExtractionResult):
            return cls._deduplicate_chunks(
                cls._from_extraction_result(
                    extraction_results,
                    paper_titles=titles,
                )
            )

        # Dictionnaire brut
        if isinstance(extraction_results, dict):
            return cls._deduplicate_chunks(
                cls._from_dict(extraction_results, paper_titles=titles)
            )

        # Liste / séquence d'éléments
        if isinstance(extraction_results, (list, tuple)):
            chunks = []
            for index, item in enumerate(extraction_results, start=1):
                chunks.extend(
                    cls._from_single_item(
                        item=item,
                        index=index,
                        paper_titles=titles,
                    )
                )
            return cls._deduplicate_chunks(chunks)

        raise TypeError(
            "Format de données d'extraction non supporté : "
            f"{type(extraction_results).__name__}"
        )

    @classmethod
    def _from_extraction_result(
        cls,
        result: ExtractionResult,
        paper_titles: dict[str, str],
    ) -> list[WritingChunk]:
        chunks: list[WritingChunk] = []
        for retrieved in result.retrieved_chunks:
            chunks.append(
                cls._from_retrieved_chunk(
                    retrieved=retrieved,
                    question_id=result.question_id,
                    paper_titles=paper_titles,
                )
            )
        return chunks

    @classmethod
    def _from_retrieved_chunk(
        cls,
        retrieved: RetrievedChunk,
        question_id: str = "",
        paper_titles: dict[str, str] | None = None,
    ) -> WritingChunk:
        titles = paper_titles or {}
        chunk = retrieved.chunk
        return WritingChunk(
            chunk_id=chunk.chunk_id,
            paper_id=chunk.paper_id,
            research_question_id=question_id,
            article_title=titles.get(chunk.paper_id, ""),
            section="",
            page=chunk.page,
            text=chunk.text,
            extracted_content="",
            evidence=chunk.text,
            provenance=list(retrieved.provenance),
        )

    @classmethod
    def _from_single_item(
        cls,
        item: Any,
        index: int,
        paper_titles: dict[str, str],
    ) -> list[WritingChunk]:
        if isinstance(item, WritingChunk):
            if not item.article_title and item.paper_id in paper_titles:
                return [
                    item.model_copy(
                        update={"article_title": paper_titles[item.paper_id]}
                    )
                ]
            return [item]

        if isinstance(item, RetrievedChunk):
            return [
                cls._from_retrieved_chunk(
                    retrieved=item,
                    paper_titles=paper_titles,
                )
            ]

        if isinstance(item, Chunk):
            return [
                WritingChunk(
                    chunk_id=item.chunk_id,
                    paper_id=item.paper_id,
                    article_title=paper_titles.get(item.paper_id, ""),
                    page=item.page,
                    text=item.text,
                    evidence=item.text,
                )
            ]

        if isinstance(item, VerifiedEvidence):
            if item.status == "rejected":
                return []
            return [
                WritingChunk(
                    chunk_id=item.chunk_id,
                    paper_id=item.paper_id,
                    article_title=paper_titles.get(item.paper_id, ""),
                    page=item.page,
                    text=item.supporting_quote,
                    extracted_content=item.answer,
                    evidence=item.supporting_quote,
                )
            ]

        if isinstance(item, ProposedEvidence):
            return [
                WritingChunk(
                    chunk_id=item.chunk_id,
                    paper_id=item.paper_id,
                    article_title=paper_titles.get(item.paper_id, ""),
                    page=item.page,
                    text=item.supporting_quote,
                    extracted_content=item.answer,
                    evidence=item.supporting_quote,
                )
            ]

        if isinstance(item, ExtractionResult):
            return cls._from_extraction_result(item, paper_titles=paper_titles)

        if isinstance(item, dict):
            return cls._from_dict(
                item,
                paper_titles=paper_titles,
                default_index=index,
            )

        raise TypeError(
            f"Élément d'extraction non supporté : {type(item).__name__}"
        )

    @classmethod
    def _from_dict(
        cls,
        data: dict[str, Any],
        paper_titles: dict[str, str],
        default_index: int = 1,
    ) -> list[WritingChunk]:
        # Format ExtractionWorkflowResult sérialisé
        if "extraction_result" in data and isinstance(
            data["extraction_result"], dict
        ):
            return cls._from_dict(
                data["extraction_result"],
                paper_titles=paper_titles,
                default_index=default_index,
            )

        # Format ExtractionAgentResult sérialisé
        if "results" in data and isinstance(data["results"], list):
            chunks: list[WritingChunk] = []
            for idx, entry in enumerate(data["results"], start=1):
                if isinstance(entry, dict):
                    chunks.extend(
                        cls._from_dict(
                            entry,
                            paper_titles=paper_titles,
                            default_index=idx,
                        )
                    )
            return chunks

        # Format ExtractionResult sérialisé
        if "retrieved_chunks" in data and isinstance(
            data["retrieved_chunks"], list
        ):
            question_id = str(data.get("question_id", ""))
            chunks = []
            for entry in data["retrieved_chunks"]:
                retrieved = RetrievedChunk.model_validate(entry)
                chunks.append(
                    cls._from_retrieved_chunk(
                        retrieved=retrieved,
                        question_id=question_id,
                        paper_titles=paper_titles,
                    )
                )
            return chunks

        # Format cible structuré par article (Étape 2) :
        # {"article_id": ..., "research_question_id": ..., "extracted_information": [...]}
        if "extracted_information" in data and isinstance(
            data["extracted_information"], list
        ):
            paper_id = str(
                data.get("article_id") or data.get("paper_id") or ""
            ).strip()
            if not paper_id:
                raise ValueError(
                    "article_id ou paper_id est obligatoire dans les données extraites."
                )

            rq_id = str(
                data.get("research_question_id")
                or data.get("question_id")
                or ""
            ).strip()

            chunks = []
            for idx, info in enumerate(data["extracted_information"], start=1):
                if not isinstance(info, dict):
                    continue
                source = info.get("source") or {}
                if not isinstance(source, dict):
                    source = {}

                content = str(info.get("content") or "").strip()
                evidence = str(
                    info.get("evidence")
                    or info.get("supporting_quote")
                    or content
                ).strip()
                text = evidence or content
                if not text:
                    continue

                page_raw = source.get("page", info.get("page", 1))
                page = int(page_raw) if page_raw is not None else 1
                section = str(
                    source.get("section") or info.get("section") or ""
                ).strip()
                article_title = str(
                    source.get("article_title")
                    or data.get("article_title")
                    or paper_titles.get(paper_id, "")
                ).strip()
                chunk_id = str(
                    info.get("chunk_id")
                    or source.get("chunk_id")
                    or f"{paper_id}_{rq_id or 'rq'}_p{page}_c{idx}"
                ).strip()

                chunks.append(
                    WritingChunk(
                        chunk_id=chunk_id,
                        paper_id=paper_id,
                        research_question_id=rq_id,
                        article_title=article_title,
                        section=section,
                        page=max(1, page),
                        text=text,
                        extracted_content=content,
                        evidence=evidence,
                    )
                )
            return chunks

        # Format RetrievedChunk sérialisé
        if "chunk" in data and isinstance(data["chunk"], dict):
            retrieved = RetrievedChunk.model_validate(data)
            return [
                cls._from_retrieved_chunk(
                    retrieved=retrieved,
                    question_id=str(data.get("research_question_id", "")),
                    paper_titles=paper_titles,
                )
            ]

        # Format WritingChunk direct
        if "chunk_id" in data and "paper_id" in data and "text" in data:
            if "evidence" in data or "section" in data or "article_title" in data:
                chunk = WritingChunk.model_validate(data)
                if not chunk.article_title and chunk.paper_id in paper_titles:
                    chunk = chunk.model_copy(
                        update={"article_title": paper_titles[chunk.paper_id]}
                    )
                return [chunk]

            # Format Chunk simple
            base_chunk = Chunk.model_validate(data)
            return [
                WritingChunk(
                    chunk_id=base_chunk.chunk_id,
                    paper_id=base_chunk.paper_id,
                    article_title=paper_titles.get(base_chunk.paper_id, ""),
                    page=base_chunk.page,
                    text=base_chunk.text,
                    evidence=base_chunk.text,
                )
            ]

        # Format ProposedEvidence / VerifiedEvidence sérialisé
        if "supporting_quote" in data and "answer" in data and "paper_id" in data:
            status = data.get("status")
            if status == "rejected":
                return []
            paper_id = str(data["paper_id"])
            quote = str(data["supporting_quote"]).strip()
            if not quote:
                return []
            return [
                WritingChunk(
                    chunk_id=str(
                        data.get("chunk_id") or f"{paper_id}_ev_{default_index}"
                    ),
                    paper_id=paper_id,
                    research_question_id=str(
                        data.get("research_question_id", "")
                    ),
                    article_title=paper_titles.get(paper_id, ""),
                    section=str(data.get("section", "")),
                    page=int(data.get("page", 1)),
                    text=quote,
                    extracted_content=str(data["answer"]).strip(),
                    evidence=quote,
                )
            ]

        raise ValueError(
            "Dictionnaire d'extraction non reconnu par WritingRepository."
        )

    @staticmethod
    def _deduplicate_chunks(chunks: list[WritingChunk]) -> list[WritingChunk]:
        """Fusionne les doublons exacts de chunk tout en préservant les provenances."""
        by_key: dict[tuple[str, str, str], WritingChunk] = {}

        for chunk in chunks:
            key = (
                chunk.chunk_id,
                chunk.research_question_id,
                chunk.extracted_content,
            )
            existing = by_key.get(key)
            if existing is None:
                by_key[key] = chunk
                continue

            merged_provenance: list[RetrievalProvenance] = list(
                existing.provenance
            )
            seen_prov = {
                (p.retriever, p.query, p.iteration) for p in merged_provenance
            }
            for prov in chunk.provenance:
                prov_key = (prov.retriever, prov.query, prov.iteration)
                if prov_key not in seen_prov:
                    seen_prov.add(prov_key)
                    merged_provenance.append(prov)

            by_key[key] = existing.model_copy(
                update={
                    "provenance": merged_provenance,
                    "article_title": existing.article_title or chunk.article_title,
                    "section": existing.section or chunk.section,
                }
            )

        return list(by_key.values())
