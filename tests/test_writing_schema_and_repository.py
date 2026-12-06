import json

import pytest
from pydantic import ValidationError

from slrresearch.core.adaptive_rag.contracts import (
    ExtractionAgentResult,
    ExtractionResult,
    RetrievalProvenance,
    RetrievedChunk,
)
from slrresearch.repositories.writing_repository import (
    WritingRepository,
    WritingResultNotFoundError,
)
from slrresearch.schemas.evidence_extraction import (
    Chunk,
    ProposedEvidence,
    VerifiedEvidence,
)
from slrresearch.schemas.writing import (
    WritingFinding,
    WritingResult,
    WritingSource,
    WritingWorkflowResult,
)


def test_writing_schema_validation_rejects_invalid_fields():
    with pytest.raises(ValidationError):
        WritingSource(paper_id="", page=1)

    with pytest.raises(ValidationError):
        WritingSource(paper_id="article_001", page=0)

    with pytest.raises(ValidationError):
        WritingFinding(
            statement=" ",
            evidence="Valid quote",
            source=WritingSource(paper_id="article_001", page=1),
        )


def test_repository_loads_extraction_agent_result_and_preserves_provenance():
    provenance = RetrievalProvenance(
        retriever="semantic",
        query="agentic architectures in education",
        iteration=1,
    )
    chunk = Chunk(
        paper_id="paper_001",
        chunk_id="paper_001_p4_c1",
        page=4,
        text="The proposed framework consists of multiple specialized agents.",
    )
    extraction_result = ExtractionAgentResult(
        results=[
            ExtractionResult(
                question_id="RQ1",
                question="What are the architectures used in Agentic AI in Education?",
                retrieved_chunks=[
                    RetrievedChunk(chunk=chunk, provenance=[provenance])
                ],
                covered_facets=["RQ1_F1"],
                missing_facets=[],
                status="completed",
            )
        ]
    )

    chunks = WritingRepository.load_extraction_chunks(
        extraction_result,
        paper_titles={"paper_001": "Agentic AI in Education"},
    )

    assert len(chunks) == 1
    assert chunks[0].paper_id == "paper_001"
    assert chunks[0].research_question_id == "RQ1"
    assert chunks[0].article_title == "Agentic AI in Education"
    assert chunks[0].page == 4
    assert chunks[0].evidence == chunk.text
    assert chunks[0].provenance == [provenance]


def test_repository_loads_target_json_format_with_section_and_title(tmp_path):
    payload = [
        {
            "article_id": "article_001",
            "research_question_id": "RQ1",
            "extracted_information": [
                {
                    "content": "The system uses a multi-agent architecture.",
                    "evidence": "The proposed framework consists of multiple specialized agents.",
                    "source": {
                        "article_title": "Example Article",
                        "section": "Methodology",
                        "page": 4,
                    },
                }
            ],
        }
    ]

    json_file = tmp_path / "extraction.json"
    json_file.write_text(json.dumps(payload), encoding="utf-8")

    chunks = WritingRepository.load_extraction_chunks(json_file)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.paper_id == "article_001"
    assert chunk.research_question_id == "RQ1"
    assert chunk.article_title == "Example Article"
    assert chunk.section == "Methodology"
    assert chunk.page == 4
    assert chunk.extracted_content == "The system uses a multi-agent architecture."
    assert (
        chunk.evidence
        == "The proposed framework consists of multiple specialized agents."
    )


def test_repository_filters_rejected_verified_evidence():
    evidences = [
        VerifiedEvidence(
            answer="Uses multi-agent orchestration.",
            supporting_quote="Multi-agent orchestration coordinates tutor roles.",
            paper_id="paper_1",
            chunk_id="c1",
            page=2,
            status="verified",
            verification_reason="Exact match",
        ),
        VerifiedEvidence(
            answer="Hallucinated claim.",
            supporting_quote="Not in paper.",
            paper_id="paper_2",
            chunk_id="c2",
            page=3,
            status="rejected",
            verification_reason="Quote missing",
        ),
        ProposedEvidence(
            answer="Uses RAG memory.",
            supporting_quote="Retrieval-augmented memory stores learner state.",
            paper_id="paper_3",
            chunk_id="c3",
            page=5,
        ),
    ]

    chunks = WritingRepository.load_extraction_chunks(evidences)

    assert [c.paper_id for c in chunks] == ["paper_1", "paper_3"]


def test_repository_save_and_get_writing_result(tmp_path):
    repo = WritingRepository(storage_dir=tmp_path)
    workflow_result = WritingWorkflowResult(
        project_id="proj_123",
        results=[
            WritingResult(
                question_id="RQ1",
                research_question="What architectures are used?",
                synthetic_answer="Multi-agent architectures are commonly used.",
                validation_status="valid",
                confidence=0.9,
            )
        ],
        report_markdown="# Report",
        overall_validation_status="valid",
        ready_for_quality_check=True,
    )

    repo.save_result("proj_123", workflow_result)
    loaded = repo.get_result("proj_123")

    assert loaded.project_id == "proj_123"
    assert loaded.results[0].question_id == "RQ1"

    with pytest.raises(WritingResultNotFoundError):
        repo.get_result("missing_proj")
