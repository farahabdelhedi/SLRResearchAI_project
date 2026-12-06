import json
from types import SimpleNamespace

import pytest

from slrresearch.core.adaptive_rag.contracts import (
    ExtractionAgentResult,
    ExtractionResult,
    RetrievalProvenance,
    RetrievedChunk,
)
from slrresearch.core.react.contracts import PaperRecord
from slrresearch.repositories.writing_repository import WritingRepository
from slrresearch.schemas.download_eligibility import (
    DownloadEligibilityResult,
    FullTextEligibilityDecision,
    PDFRetrievalResult,
    PaperDownloadEligibilityResult,
)
from slrresearch.schemas.evidence_extraction import Chunk
from slrresearch.schemas.research_question import ResearchQuestion
from slrresearch.workflows.writing_workflow import WritingWorkflow


class SequencedFakeModel:
    """Retourne successivement une réponse JSON par question."""

    def __init__(self, payloads: list[dict]):
        self.payloads = list(payloads)

    def invoke(self, messages):
        payload = self.payloads.pop(0)
        return SimpleNamespace(
            content=json.dumps(payload, ensure_ascii=False),
            usage_metadata={"input_tokens": 50, "output_tokens": 40},
            response_metadata={"finish_reason": "stop"},
        )


def test_writing_workflow_integrates_extraction_and_download_results(tmp_path):
    questions = [
        ResearchQuestion(
            identifier="RQ1",
            question="What architectures are used in Agentic AI in Education?",
        ),
        ResearchQuestion(
            identifier="RQ2",
            question="What evaluation metrics are reported across studies?",
        ),
    ]

    download_result = DownloadEligibilityResult(
        papers=[
            PaperDownloadEligibilityResult(
                paper_id="paper_1",
                retrieval=PDFRetrievalResult(
                    paper_id="paper_1",
                    status="found",
                ),
                eligibility=FullTextEligibilityDecision(
                    paper_id="paper_1",
                    decision="include",
                    confidence=0.95,
                ),
                status="completed",
            )
        ],
        included_papers=[
            PaperRecord(
                id="paper_1",
                title="Agentic AI Architectures for Education",
                source="openalex",
            )
        ],
    )

    extraction_result = ExtractionAgentResult(
        results=[
            ExtractionResult(
                question_id="RQ1",
                question=questions[0].question,
                retrieved_chunks=[
                    RetrievedChunk(
                        chunk=Chunk(
                            paper_id="paper_1",
                            chunk_id="paper_1_p3_c1",
                            page=3,
                            text="The system uses a multi-agent planner-tutor architecture.",
                        ),
                        provenance=[
                            RetrievalProvenance(
                                retriever="semantic",
                                query="architectures agentic AI",
                                iteration=1,
                            )
                        ],
                    )
                ],
                status="completed",
            ),
            ExtractionResult(
                question_id="RQ2",
                question=questions[1].question,
                retrieved_chunks=[],
                status="abstained",
            ),
        ]
    )

    model = SequencedFakeModel(
        [
            {
                "synthetic_answer": "Studies use a multi-agent planner-tutor architecture.",
                "insufficient_information": False,
                "similarities": ["Multi-agent coordination is emphasized."],
                "differences": [],
                "findings": [
                    {
                        "statement": "A multi-agent planner-tutor architecture is employed.",
                        "theme": "Architecture",
                        "evidence": "The system uses a multi-agent planner-tutor architecture.",
                        "source": {
                            "paper_id": "paper_1",
                            "chunk_id": "paper_1_p3_c1",
                            "article_title": "Agentic AI Architectures for Education",
                            "section": "",
                            "page": 3,
                        },
                    }
                ],
                "confidence": 0.9,
            }
        ]
    )

    repo = WritingRepository(storage_dir=tmp_path)
    workflow = WritingWorkflow(model=model, top_k=5, repository=repo)

    report = workflow.run(
        questions=questions,
        extraction_results=extraction_result,
        project_id="slr_proj_1",
        download_result=download_result,
        save=True,
    )

    assert report.project_id == "slr_proj_1"
    assert len(report.results) == 2
    assert report.results[0].validation_status == "valid"
    assert report.results[1].validation_status == "insufficient_evidence"
    assert report.overall_validation_status == "partial"
    assert report.ready_for_quality_check is True
    assert "Agentic AI Architectures for Education" in report.report_markdown
    assert (tmp_path / "slr_proj_1.json").exists()


def test_writing_workflow_rejects_empty_or_duplicate_questions():
    workflow = WritingWorkflow(model=SequencedFakeModel([]))

    with pytest.raises(ValueError, match="Au moins une question"):
        workflow.run(questions=[], extraction_results=[])

    dup_questions = [
        ResearchQuestion(
            identifier="RQ1",
            question="What architectures are used in Agentic AI in Education?",
        ),
        ResearchQuestion(
            identifier="RQ1",
            question="What datasets are used in Agentic AI in Education?",
        ),
    ]

    with pytest.raises(ValueError, match="uniques"):
        workflow.run(questions=dup_questions, extraction_results=[])
