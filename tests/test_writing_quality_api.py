from fastapi.testclient import TestClient

from slrresearch.api import main as api
from slrresearch.core.adaptive_rag.contracts import (
    EvidenceFacet,
    ExtractionAgentResult,
    ExtractionResult,
    RetrievedChunk,
    RetrievalProvenance,
)
from slrresearch.schemas.evidence_extraction import Chunk
from slrresearch.schemas.quality import QualityReport
from slrresearch.schemas.research_question import ResearchQuestion
from slrresearch.schemas.writing_plan import (
    WritingExecutionResult,
    WritingPlanCandidate,
    WritingPlanMetrics,
    WritingPlanStep,
    WritingStepResult,
)
from slrresearch.workflows.extraction_workflow import ExtractionWorkflowResult


def make_extraction_result() -> ExtractionWorkflowResult:
    question_id = "RQ1"
    chunk = Chunk(
        paper_id="PAPER_01",
        chunk_id="CHUNK_01",
        page=3,
        text="Machine learning improves software testing.",
    )
    provenance = RetrievalProvenance(
        retriever="semantic",
        query="machine learning software testing",
        iteration=1,
    )
    result = ExtractionResult(
        question_id=question_id,
        question="How is machine learning used in software testing?",
        retrieved_chunks=[
            RetrievedChunk(
                chunk=chunk,
                provenance=[provenance],
            )
        ],
        covered_facets=["applications"],
        missing_facets=[],
        status="completed",
    )
    return ExtractionWorkflowResult(
        project_id="PROJECT_01",
        processed_papers=["PAPER_01"],
        total_chunks=1,
        facets_by_question={
            question_id: [
                EvidenceFacet(
                    id="applications",
                    label="Applications",
                    keywords=["applications"],
                    query_hint="Applications of machine learning",
                )
            ]
        },
        extraction_result=ExtractionAgentResult(results=[result]),
    )


def make_questions() -> list[ResearchQuestion]:
    return [
        ResearchQuestion(
            identifier="RQ1",
            question="How is machine learning used in software testing?",
        )
    ]


class FakeWritingAgent:
    def run(self, **kwargs) -> WritingExecutionResult:
        evidence = kwargs["evidence_catalog"][0]
        evidence_id = evidence["id"]
        return WritingExecutionResult(
            status="completed",
            plan=WritingPlanCandidate(
                objective=kwargs["objective"],
                steps=[
                    WritingPlanStep(
                        id="S1",
                        question_ids=["RQ1"],
                        objective="Summarize the retrieved evidence.",
                        evidence_ids=[evidence_id],
                    )
                ],
            ),
            plan_metrics=WritingPlanMetrics(
                valid=True,
                question_coverage=1.0,
                evidence_coverage=1.0,
                facet_coverage=1.0,
                dependency_consistency=1.0,
            ),
            sections=[
                WritingStepResult(
                    step_id="S1",
                    status="success",
                    content=f"{evidence['text']} [[{evidence_id}]]",
                    citations=[evidence_id],
                )
            ],
        )


class FakeQualityAgent:
    init_calls = []
    evaluation_calls = []

    def __init__(self, model, provider):
        self.init_calls.append((model, provider))

    def evaluate(self, **kwargs) -> QualityReport:
        self.evaluation_calls.append(kwargs)
        return QualityReport(
            project_id=kwargs["project_id"],
            objective=kwargs["objective"],
            writing_status="completed",
            verdict="ACCEPT",
            quality_score=0.95,
            rq_coverage=1.0,
            covered_rq_ids=["RQ1"],
            feedback="The report is grounded.",
        )


def make_request(include_quality: bool) -> api.WritingWorkflowRequest:
    return api.WritingWorkflowRequest(
        objective="Study machine learning in software testing.",
        questions=make_questions(),
        extraction_result=make_extraction_result().model_dump(mode="json"),
        include_quality=include_quality,
    )


def test_writing_endpoint_can_include_quality_report(monkeypatch):
    FakeQualityAgent.init_calls.clear()
    FakeQualityAgent.evaluation_calls.clear()
    model = object()
    monkeypatch.setattr(api, "model", model)
    monkeypatch.setattr(api, "WritingAgent", lambda **kwargs: FakeWritingAgent())
    monkeypatch.setattr(api, "QualityAgent", FakeQualityAgent)

    response = TestClient(api.app).post(
        "/api/writing/execute",
        json=make_request(include_quality=True).model_dump(mode="json"),
    )

    assert response.status_code == 200
    response_body = response.json()
    assert response_body["project_id"] == "PROJECT_01"
    assert response_body["quality_report"]["verdict"] == "ACCEPT"
    assert FakeQualityAgent.init_calls == [(model, api.settings.provider)]
    evaluation = FakeQualityAgent.evaluation_calls[0]
    assert evaluation["project_id"] == "PROJECT_01"
    assert evaluation["questions"] == make_questions()
    assert evaluation["evidence_catalog"][0]["id"] == (
        "RQ1::PAPER_01::CHUNK_01"
    )
    assert evaluation["available_facets_by_question"] == {
        "RQ1": {"applications"}
    }


def test_writing_endpoint_skips_quality_unless_requested(monkeypatch):
    monkeypatch.setattr(api, "WritingAgent", lambda **kwargs: FakeWritingAgent())

    def quality_should_not_run(**kwargs):
        raise AssertionError("QualityAgent should not run by default.")

    monkeypatch.setattr(api, "QualityAgent", quality_should_not_run)

    response = TestClient(api.app).post(
        "/api/writing/execute",
        json=make_request(include_quality=False).model_dump(mode="json"),
    )

    assert response.status_code == 200
    response_body = response.json()
    assert "quality_report" not in response_body
    assert response_body["project_id"] == "PROJECT_01"


def test_quality_failures_return_an_explicit_server_error(monkeypatch):
    class FailingQualityAgent:
        def __init__(self, model, provider):
            pass

        def evaluate(self, **kwargs):
            raise ValueError("Invalid structured judge response.")

    monkeypatch.setattr(api, "WritingAgent", lambda **kwargs: FakeWritingAgent())
    monkeypatch.setattr(api, "QualityAgent", FailingQualityAgent)

    response = TestClient(api.app).post(
        "/api/writing/execute",
        json=make_request(include_quality=True).model_dump(mode="json"),
    )

    assert response.status_code == 500, response.json()
    assert "Erreur pendant l'évaluation qualité" in response.json()["detail"]
    assert "Invalid structured judge response." in response.json()["detail"]


def test_swagger_documents_quality_toggle_and_response():
    schema = api.app.openapi()
    schemas = schema["components"]["schemas"]
    request_schema = schemas["WritingWorkflowRequest"]
    response_schema = schemas["WritingExecutionResponse"]

    assert request_schema["properties"]["include_quality"]["default"] is False
    assert "quality_report" in response_schema["properties"]

