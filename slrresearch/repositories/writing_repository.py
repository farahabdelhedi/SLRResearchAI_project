import json
from pathlib import Path
from typing import Any

from slrresearch.core.adaptive_rag.contracts import ExtractionAgentResult
from slrresearch.schemas.evidence_extraction import (
    Chunk,
    ProposedEvidence,
    VerifiedEvidence,
)
from slrresearch.schemas.writing import WritingWorkflowResult


class WritingResultNotFoundError(FileNotFoundError):
    """Raised when a writing result does not exist in storage."""


class WritingRepository:
    """Load extraction evidence and persist writing workflow results."""

    def __init__(self, storage_dir: Path | str | None = None):
        if storage_dir is None:
            project_root = Path(__file__).resolve().parents[2]
            storage_dir = project_root / "data" / "writing"

        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def load_extraction_chunks(
        extraction: Any,
        paper_titles: dict[str, str] | None = None,
    ) -> list["WritingChunk"]:
        """Normalize supported extraction formats into writing chunks."""
        from slrresearch.rag.writing_retriever import WritingChunk

        titles = paper_titles or {}

        if isinstance(extraction, (str, Path)):
            payload = json.loads(Path(extraction).read_text(encoding="utf-8"))
            return WritingRepository.load_extraction_chunks(payload, titles)

        if isinstance(extraction, ExtractionAgentResult):
            chunks = []
            for result in extraction.results:
                for retrieved in result.retrieved_chunks:
                    chunk = retrieved.chunk
                    chunks.append(
                        WritingChunk(
                            paper_id=chunk.paper_id,
                            chunk_id=chunk.chunk_id,
                            page=chunk.page,
                            text=chunk.text,
                            evidence=chunk.text,
                            research_question_id=result.question_id,
                            article_title=titles.get(chunk.paper_id),
                            provenance=retrieved.provenance,
                        )
                    )
            return chunks

        if isinstance(extraction, (ProposedEvidence, VerifiedEvidence)):
            records = [extraction]
        elif isinstance(extraction, Chunk):
            records = [extraction]
        elif isinstance(extraction, dict):
            if "results" in extraction:
                return WritingRepository.load_extraction_chunks(
                    ExtractionAgentResult.model_validate(extraction),
                    titles,
                )
            records = [extraction]
        elif isinstance(extraction, list):
            records = extraction
        else:
            raise TypeError(
                "Format d'extraction non pris en charge : "
                f"{type(extraction).__name__}."
            )

        chunks = []
        for record_index, record in enumerate(records):
            if isinstance(record, (ProposedEvidence, VerifiedEvidence)):
                if (
                    isinstance(record, VerifiedEvidence)
                    and record.status == "rejected"
                ):
                    continue
                chunks.append(
                    WritingChunk(
                        paper_id=record.paper_id,
                        chunk_id=record.chunk_id,
                        page=record.page,
                        text=record.supporting_quote,
                        evidence=record.supporting_quote,
                        extracted_content=record.answer,
                        article_title=titles.get(record.paper_id),
                    )
                )
                continue

            if isinstance(record, Chunk):
                chunks.append(
                    WritingChunk(
                        paper_id=record.paper_id,
                        chunk_id=record.chunk_id,
                        page=record.page,
                        text=record.text,
                        evidence=record.text,
                        article_title=titles.get(record.paper_id),
                    )
                )
                continue

            if not isinstance(record, dict):
                raise TypeError(
                    "Chaque élément d'extraction doit être un objet "
                    "ou une preuve typée."
                )

            if "article_id" in record:
                paper_id = record["article_id"]
                question_id = record.get("research_question_id")
                for evidence_index, item in enumerate(
                    record.get("extracted_information", [])
                ):
                    source = item.get("source") or {}
                    content = item.get("content") or ""
                    evidence = item.get("evidence") or content
                    page = source.get("page", 1)
                    chunk_id = item.get(
                        "chunk_id",
                        f"{paper_id}_p{page}_e{evidence_index + 1}",
                    )
                    chunks.append(
                        WritingChunk(
                            paper_id=paper_id,
                            chunk_id=chunk_id,
                            page=page,
                            text=evidence or content,
                            evidence=evidence or content,
                            extracted_content=content,
                            research_question_id=question_id,
                            article_title=(
                                source.get("article_title")
                                or titles.get(paper_id)
                            ),
                            section=source.get("section"),
                        )
                    )
                continue

            paper_id = record["paper_id"]
            chunk_id = record.get("chunk_id", f"{paper_id}_{record_index + 1}")
            text = record.get("text") or record.get("evidence") or record.get(
                "content", ""
            )
            chunks.append(
                WritingChunk(
                    paper_id=paper_id,
                    chunk_id=chunk_id,
                    page=record.get("page", 1),
                    text=text,
                    evidence=record.get("evidence") or text,
                    extracted_content=record.get("content", ""),
                    research_question_id=record.get("research_question_id"),
                    article_title=(
                        record.get("article_title")
                        or titles.get(paper_id)
                    ),
                    section=record.get("section"),
                )
            )

        return chunks

    def _get_result_path(self, project_id: str) -> Path:
        if not project_id or Path(project_id).name != project_id:
            raise ValueError("Identifiant de projet invalide.")
        return self.storage_dir / f"{project_id}.json"

    def save_result(
        self,
        project_id: str,
        result: WritingWorkflowResult,
    ) -> WritingWorkflowResult:
        if project_id != result.project_id:
            raise ValueError(
                "project_id doit correspondre au résultat à enregistrer."
            )
        path = self._get_result_path(project_id)
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(
                result.model_dump(mode="json"),
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        temporary_path.replace(path)
        return result

    def get_result(self, project_id: str) -> WritingWorkflowResult:
        path = self._get_result_path(project_id)
        if not path.exists():
            raise WritingResultNotFoundError(
                f"Résultat de rédaction introuvable : {project_id}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        return WritingWorkflowResult.model_validate(payload)
