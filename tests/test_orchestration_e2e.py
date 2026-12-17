import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from slrresearch.api import main as api
from slrresearch.core.adaptive_rag.contracts import (
    AgentTraceEvent,
    EvidenceFacet,
    ExtractionAgentResult,
    ExtractionResult,
    RetrievalProvenance,
    RetrievedChunk,
)
from slrresearch.core.orchestration import (
    CriteriaGenerationWorker,
    FullTextEligibilityWorker,
    OrchestrationStep,
    Orchestrator,
    QualityWorker,
    QueryConstructionWorker,
    RAGExtractionWorker,
    ResearchQuestionsWorker,
    ScreeningWorker,
    SearchWorker,
    Supervisor,
    WritingWorker,
    build_worker_registry,
)
from slrresearch.core.react.contracts import (
    Observation,
    PaperRecord,
    SearchState,
    TraceEvent,
)
from slrresearch.repositories.orchestration_repository import (
    OrchestrationSessionRepository,
)
from slrresearch.repositories.project_repository import ProjectRepository
from slrresearch.schemas.download_eligibility import (
    DownloadEligibilityResult,
    FullTextEligibilityDecision,
    PDFPageText,
    PDFRetrievalResult,
    PDFTextExtractionResult,
    PaperDownloadEligibilityResult,
)
from slrresearch.schemas.evidence_extraction import Chunk
from slrresearch.schemas.quality import QualityReport
from slrresearch.schemas.query_construction import QueryConstructionResult
from slrresearch.schemas.research_question import (
    ResearchQuestion,
    WorkflowOutcome,
)
from slrresearch.schemas.screening import (
    ComparisonResult,
    DeduplicationResult,
    LLMScreeningDecision,
    ScreeningCriteria,
    ScreeningDecision,
    ScreeningIndicators,
    ScreeningResult,
    SemanticScreeningResult,
)
from slrresearch.schemas.writing_plan import (
    WritingExecutionEvent,
    WritingExecutionResult,
    WritingPlanCandidate,
    WritingPlanMetrics,
    WritingPlanStep,
    WritingStepResult,
)
from slrresearch.workflows.criteria_generation_workflow import (
    CriteriaGenerationWorkflow,
)
from slrresearch.workflows.extraction_workflow import ExtractionWorkflowResult
from slrresearch.workflows.writing_workflow import (
    WritingWorkflow,
    WritingWorkflowResult,
)


QUESTIONS = [
    ResearchQuestion(
        identifier="RQ1",
        question="How are large language models applied in systematic reviews?",
    ),
    ResearchQuestion(
        identifier="RQ2",
        question="What methods evaluate their screening and extraction accuracy?",
    ),
    ResearchQuestion(
        identifier="RQ3",
        question="What reliability challenges require human-in-the-loop review?",
    ),
]

PAPER_1 = PaperRecord(
    id="P1",
    title="LLM Screening in Software Engineering",
    abstract="Empirical evaluation of LLMs for systematic review screening.",
    doi="10.1000/p1",
    source="openalex",
    open_access=True,
)
PAPER_2 = PaperRecord(
    id="P2",
    title="Automated Evidence Extraction with RAG",
    abstract="Borderline paper requiring human review.",
    doi="10.1000/p2",
    source="crossref",
    open_access=True,
)


def _build_full_e2e_orchestrator(state, request):
    rq_agent = SimpleNamespace(
        run=lambda topic, objective, context: WorkflowOutcome(
            status="accepted",
            text="\n".join(f"{q.identifier}. {q.question}" for q in QUESTIONS),
            questions=QUESTIONS,
        )
    )
    query_workflow = SimpleNamespace(
        run=lambda questions: QueryConstructionResult(
            technologies=["Large Language Models", "RAG"],
            domain_concepts=["Systematic Literature Review"],
            research_tasks=["screening", "evidence extraction"],
            queries={
                "openalex": '("Large Language Models" OR "RAG") AND ("Systematic Literature Review")',
                "crossref": '("Large Language Models" OR "RAG") AND ("Systematic Literature Review")',
            },
        )
    )
    criteria_agent = SimpleNamespace(
        generate=lambda objective, approved_questions: ScreeningCriteria(
            inclusion_criteria=["Empirical study using LLMs in SLR."],
            exclusion_criteria=["Non-peer-reviewed editorial."],
            inclusion_terms=["LLM", "systematic review"],
            exclusion_terms=["editorial"],
        )
    )
    search_agent = SimpleNamespace(
        run=lambda objective, query_result, max_steps, target_papers: SearchState(
            objective=objective,
            queries=query_result.queries,
            papers=[PAPER_1, PAPER_2],
            trace=[
                TraceEvent(
                    step=1,
                    action={"action": "search", "tool": "openalex", "limit": 5},
                    observation=Observation(
                        tool="openalex",
                        status="success",
                        count=2,
                        latency_seconds=0.25,
                    ),
                )
            ],
            step=1,
            finished=True,
            stop_reason="target_reached",
        )
    )
    screening_agent = SimpleNamespace(
        run=lambda papers, criteria: ScreeningResult(
            deduplication=DeduplicationResult(
                unique_papers=[PAPER_1, PAPER_2],
                total_input=2,
                total_unique=2,
            ),
            title_abstract_decisions=[
                ComparisonResult(
                    paper_id="P1",
                    deterministic_decision=ScreeningDecision(
                        paper_id="P1",
                        decision="include",
                        confidence=0.95,
                        reasons=["Matches LLM and systematic review."],
                        indicators=ScreeningIndicators(
                            inclusion_matches=["LLM"],
                            exclusion_matches=[],
                            information_sufficient=True,
                            conflict=False,
                        ),
                    ),
                    semantic_result=SemanticScreeningResult(paper_id="P1"),
                    llm_decision=LLMScreeningDecision(
                        paper_id="P1",
                        decision="include",
                        confidence=0.92,
                        reasons=["Relevant empirical study."],
                    ),
                    final_decision="include",
                    agreement=True,
                    needs_human_review=False,
                ),
                ComparisonResult(
                    paper_id="P2",
                    deterministic_decision=ScreeningDecision(
                        paper_id="P2",
                        decision="uncertain",
                        confidence=0.55,
                        reasons=["Borderline abstract."],
                        indicators=ScreeningIndicators(
                            inclusion_matches=[],
                            exclusion_matches=[],
                            information_sufficient=False,
                            conflict=False,
                        ),
                        needs_human_review=True,
                    ),
                    semantic_result=SemanticScreeningResult(paper_id="P2"),
                    llm_decision=LLMScreeningDecision(
                        paper_id="P2",
                        decision="uncertain",
                        confidence=0.58,
                        reasons=["Needs human verification."],
                        needs_human_review=True,
                    ),
                    final_decision="uncertain",
                    agreement=True,
                    needs_human_review=True,
                    escalation_reason="Borderline relevance in abstract.",
                ),
            ],
            human_review_queue=["P2"],
            selected_papers=[PAPER_1],
        )
    )
    download_agent = SimpleNamespace(
        run=lambda papers, inclusion_criteria, exclusion_criteria, previous_result=None, progress_callback=None: DownloadEligibilityResult(
            papers=[
                PaperDownloadEligibilityResult(
                    paper_id="P1",
                    retrieval=PDFRetrievalResult(
                        paper_id="P1",
                        status="found",
                        pdf_url="https://example.org/p1.pdf",
                    ),
                    extraction=PDFTextExtractionResult(
                        paper_id="P1",
                        full_text="Full text content of P1",
                        pages=[
                            PDFPageText(
                                page_number=1,
                                text="LLMs automate SLR screening with high recall.",
                                extraction_method="direct",
                            )
                        ],
                        extraction_method="direct",
                        success=True,
                    ),
                    eligibility=FullTextEligibilityDecision(
                        paper_id="P1",
                        decision="uncertain",
                        confidence=0.62,
                        reasons=["Sample size unclear; verify manually."],
                        needs_human_review=True,
                    ),
                    status="human_review_required",
                )
            ],
            included_papers=[],
            excluded_papers=[],
            human_review_queue=["P1"],
        )
    )

    facets = {
        q.identifier: [
            EvidenceFacet(
                id=f"F-{q.identifier}",
                label=f"Aspect {q.identifier}",
                keywords=["LLM"],
                query_hint="LLM SLR",
            )
        ]
        for q in QUESTIONS
    }
    extraction_workflow = SimpleNamespace(
        project_id=state.project_id,
        run=lambda download_result, questions: ExtractionWorkflowResult(
            project_id=state.project_id,
            processed_papers=["P1"],
            total_chunks=3,
            facets_by_question=facets,
            extraction_result=ExtractionAgentResult(
                results=[
                    ExtractionResult(
                        question_id=q.identifier,
                        question=q.question,
                        retrieved_chunks=[
                            RetrievedChunk(
                                chunk=Chunk(
                                    paper_id="P1",
                                    chunk_id=f"C-{q.identifier}-1",
                                    page=1,
                                    text=f"Evidence supporting {q.identifier} from P1.",
                                ),
                                provenance=[
                                    RetrievalProvenance(
                                        retriever="semantic",
                                        query="LLM SLR",
                                        iteration=1,
                                    )
                                ],
                            )
                        ],
                        covered_facets=[f"F-{q.identifier}"],
                        missing_facets=[],
                        status="completed",
                        trace=[
                            AgentTraceEvent(
                                iteration=1,
                                action="retrieve",
                                tool="semantic",
                                query="LLM SLR",
                                found=1,
                                covered_facets=[f"F-{q.identifier}"],
                                missing_facets=[],
                                reason="Retrieved relevant chunk.",
                            )
                        ],
                    )
                    for q in questions
                ]
            ),
        ),
    )

    class FakeWritingWorkflow:
        _build_evidence_catalog = staticmethod(
            WritingWorkflow._build_evidence_catalog
        )
        _build_available_facets = staticmethod(
            WritingWorkflow._build_available_facets
        )

        def run(
            self,
            extraction_result,
            questions,
            objective,
            max_retries=1,
            max_revisions=1,
            max_actions=10,
        ):
            steps = [
                WritingPlanStep(
                    id="S1",
                    question_ids=[q.identifier for q in questions],
                    objective="Synthesize all RQs",
                    evidence_ids=[f"{q.identifier}::P1::C-{q.identifier}-1" for q in questions],
                )
            ]
            return WritingWorkflowResult(
                project_id=extraction_result.project_id,
                execution_result=WritingExecutionResult(
                    status="completed",
                    plan=WritingPlanCandidate(objective=objective, steps=steps),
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
                            content="Synthesized report covering RQ1, RQ2, and RQ3 [[RQ1::P1::C-RQ1-1]].",
                            citations=[f"{q.identifier}::P1::C-{q.identifier}-1" for q in questions],
                        )
                    ],
                    trace=[
                        WritingExecutionEvent(
                            step_id="S1",
                            attempt=1,
                            decision="finish",
                            reason="All questions synthesized.",
                        )
                    ],
                ),
                evidence_count=3,
                source_paper_ids=["P1"],
            )

    quality_calls = {"count": 0}

    def fake_quality_evaluate(**kwargs):
        quality_calls["count"] += 1
        if quality_calls["count"] == 1:
            return QualityReport(
                project_id=state.project_id,
                objective=state.objective,
                writing_status="completed",
                verdict="REVISE",
                quality_score=0.65,
                rq_coverage=0.67,
                covered_rq_ids=["RQ1", "RQ2"],
                missing_rq_ids=["RQ3"],
                feedback="Needs stronger synthesis for RQ3.",
                recommendation="Revise writing section S1.",
                repair_target="writing",
            )
        return QualityReport(
            project_id=state.project_id,
            objective=state.objective,
            writing_status="completed",
            verdict="ACCEPT",
            quality_score=0.94,
            rq_coverage=1.0,
            covered_rq_ids=["RQ1", "RQ2", "RQ3"],
            missing_rq_ids=[],
            feedback="All research questions are well grounded.",
        )

    workers = [
        ResearchQuestionsWorker(rq_agent, api.research_question_workflow),
        QueryConstructionWorker(query_workflow),
        CriteriaGenerationWorker(criteria_agent, CriteriaGenerationWorkflow()),
        SearchWorker(search_agent),
        ScreeningWorker(screening_agent),
        FullTextEligibilityWorker(download_agent),
        RAGExtractionWorker(extraction_workflow),
        WritingWorker(FakeWritingWorkflow()),
        QualityWorker(SimpleNamespace(evaluate=fake_quality_evaluate)),
    ]
    return Orchestrator(
        supervisor=Supervisor(),
        worker_registry=build_worker_registry(workers),
        max_steps=request.max_worker_executions,
    )


@pytest.fixture(autouse=True)
def isolated_repositories(tmp_path, monkeypatch):
    api._orchestration_sessions.clear()
    api._session_snapshots.clear()
    api._session_configs.clear()
    api._session_threads.clear()
    api._session_locks.clear()
    monkeypatch.setattr(
        api,
        "_orchestration_repository",
        OrchestrationSessionRepository(tmp_path / "sessions"),
    )
    monkeypatch.setattr(
        api,
        "_project_repository",
        ProjectRepository(tmp_path / "projects"),
    )
    yield
    api._orchestration_sessions.clear()
    api._session_snapshots.clear()
    api._session_configs.clear()
    api._session_threads.clear()
    api._session_locks.clear()


def _wait_until_not_running(client: TestClient, session_id: str) -> dict:
    deadline = time.time() + 5.0
    while time.time() < deadline:
        state = client.get(f"/api/orchestration/{session_id}").json()
        trace = client.get(f"/api/orchestration/{session_id}/trace").json()
        if state["status"] != "in_progress" and not trace["is_running"]:
            return state
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for background orchestration.")


def test_full_slr_e2e_from_creation_through_human_gates_to_final_report(
    monkeypatch,
):
    monkeypatch.setattr(api, "_build_orchestrator", _build_full_e2e_orchestrator)
    client = TestClient(api.app)

    # 1. Start without project_id (async)
    start_resp = client.post(
        "/api/orchestration/start?async_run=true",
        json={
            "topic": "LLMs in Systematic Literature Reviews",
            "objective": "Evaluate automated screening and evidence extraction",
            "context": "Peer-reviewed software engineering studies 2022-2026",
        },
    )
    assert start_resp.status_code == 200
    session_id = start_resp.json()["session_id"]

    # 2. Wait for Research Questions human review
    s1 = _wait_until_not_running(client, session_id)
    assert s1["status"] == "waiting_for_human"
    assert s1["current_step"] == "research_questions"
    assert len(s1["validated_questions"]) == 3

    # Cannot resume before approval
    assert client.post(f"/api/orchestration/{session_id}/resume").status_code == 409

    # Edit questions first, then approve
    edited = client.put(
        f"/api/orchestration/{session_id}/questions/edit",
        json={
            "questions_text": (
                "RQ1. How are LLMs applied in systematic literature reviews?\n"
                "RQ2. What metrics evaluate their screening and extraction accuracy?\n"
                "RQ3. Which challenges require human-in-the-loop supervision?"
            )
        },
    )
    assert edited.status_code == 200
    assert edited.json()["human_question_approval"] == "pending"

    approved_rq = client.post(
        f"/api/orchestration/{session_id}/questions/review",
        json={"approve": True},
    )
    assert approved_rq.status_code == 200
    assert approved_rq.json()["human_question_approval"] == "approved"

    # 3. Resume -> runs query_construction -> pauses at screening_criteria
    assert client.post(f"/api/orchestration/{session_id}/resume?async_run=true").status_code == 200
    s2 = _wait_until_not_running(client, session_id)
    assert s2["status"] == "waiting_for_human"
    assert s2["current_step"] == "screening_criteria"
    assert "query_construction" in s2["completed_steps"]

    # Edit criteria and approve
    assert client.put(
        f"/api/orchestration/{session_id}/criteria/edit",
        json={
            "inclusion_criteria": ["Empirical study evaluating LLMs in SLR."],
            "exclusion_criteria": ["Non-peer-reviewed editorial."],
            "inclusion_terms": ["LLM"],
            "exclusion_terms": ["editorial"],
        },
    ).status_code == 200
    assert client.post(
        f"/api/orchestration/{session_id}/criteria/review",
        json={"approve": True},
    ).status_code == 200

    # 4. Resume -> runs search + screening -> pauses at screening review queue (P2)
    assert client.post(f"/api/orchestration/{session_id}/resume?async_run=true").status_code == 200
    s3 = _wait_until_not_running(client, session_id)
    assert s3["status"] == "waiting_for_human"
    assert s3["current_step"] == "screening"
    assert s3["screening_result"]["human_review_queue"] == ["P2"]

    assert client.post(
        f"/api/orchestration/{session_id}/screening/review",
        json=[
            # Intentionally test schema validation wrapper below
        ] if False else {
            "decisions": [
                {
                    "paper_id": "P2",
                    "decision": "exclude",
                    "reason": "Does not include empirical evaluation metrics.",
                }
            ]
        },
    ).status_code == 200

    # 5. Resume -> runs full_text_eligibility -> pauses at eligibility queue (P1)
    assert client.post(f"/api/orchestration/{session_id}/resume?async_run=true").status_code == 200
    s4 = _wait_until_not_running(client, session_id)
    assert s4["status"] == "waiting_for_human"
    assert s4["current_step"] == "full_text_eligibility"
    assert s4["download_eligibility"]["human_review_queue"] == ["P1"]

    assert client.post(
        f"/api/orchestration/{session_id}/eligibility/review",
        json={
            "decisions": [
                {
                    "paper_id": "P1",
                    "decision": "include",
                    "reason": "Full text confirms empirical benchmark.",
                }
            ]
        },
    ).status_code == 200

    # 6. Resume -> rag_extraction -> writing -> quality(REVISE -> writing repair) -> quality(ACCEPT) -> finish
    assert client.post(f"/api/orchestration/{session_id}/resume?async_run=true").status_code == 200
    final_state = _wait_until_not_running(client, session_id)
    assert final_state["status"] == "completed"
    assert final_state["current_step"] == "finish"
    assert final_state["revision_count"] == 1
    assert final_state["quality_report"]["verdict"] == "ACCEPT"
    assert len(final_state["writing_result"]["sections"]) == 1

    # 7. Verify trace contains orchestrator, agents, human decisions, and repair
    trace = client.get(f"/api/orchestration/{session_id}/trace").json()
    events = trace["events"]
    assert any(e["category"] == "orchestrator" for e in events)
    assert any(e["category"] == "agent" for e in events)
    assert any(e["category"] == "human" for e in events)
    assert any(e["is_retry_or_repair"] for e in events)


def test_question_rejection_transitions_to_failed_on_resume(monkeypatch):
    monkeypatch.setattr(api, "_build_orchestrator", _build_full_e2e_orchestrator)
    client = TestClient(api.app)

    started = client.post(
        "/api/orchestration/start",
        json={
            "topic": "LLMs in SLR",
            "objective": "Test rejection flow",
            "context": "Validation test",
        },
    ).json()
    session_id = started["session_id"]

    rejected = client.post(
        f"/api/orchestration/{session_id}/questions/review",
        json={"approve": False, "reason": "Scope too broad"},
    )
    assert rejected.status_code == 200
    assert rejected.json()["human_question_approval"] == "rejected"
    assert rejected.json()["question_rejection_reason"] == "Scope too broad"

    resumed = client.post(f"/api/orchestration/{session_id}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "failed"


def test_frontend_static_assets_are_served():
    client = TestClient(api.app)

    index_resp = client.get("/ui/")
    assert index_resp.status_code == 200
    assert "SLRResearchAI" in index_resp.text

    for asset_path in [
        "/ui/css/style.css",
        "/ui/css/layout.css",
        "/ui/css/components.css",
        "/ui/js/app.js",
        "/ui/js/api/client.js",
        "/ui/js/api/orchestration.api.js",
        "/ui/js/services/session.service.js",
        "/ui/js/components/trace-panel.js",
        "/ui/js/pages/dashboard.js",
        "/ui/js/reviews/questions-review.js",
    ]:
        resp = client.get(asset_path)
        assert resp.status_code == 200, f"Asset not served: {asset_path}"
