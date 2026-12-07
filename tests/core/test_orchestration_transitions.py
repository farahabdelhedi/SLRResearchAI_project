import pytest

from slrresearch.core.orchestration.contracts import (
    HumanApprovalStatus,
    OrchestrationStep,
    SLRExecutionStatus,
    SupervisorDecisionType,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState
from slrresearch.core.orchestration.transitions import (
    determine_next_decision,
)
from slrresearch.core.react.contracts import PaperRecord, SearchState
from slrresearch.schemas.download_eligibility import DownloadEligibilityResult
from slrresearch.schemas.quality import QualityReport
from slrresearch.schemas.query_construction import QueryConstructionResult
from slrresearch.schemas.research_question import (
    ResearchQuestion,
    WorkflowOutcome,
)
from slrresearch.schemas.screening import (
    DeduplicationResult,
    ScreeningResult,
)
from slrresearch.schemas.writing_plan import (
    WritingExecutionResult,
    WritingPlanCandidate,
    WritingPlanMetrics,
    WritingPlanStep,
)


def make_state(step: OrchestrationStep) -> SLRState:
    return SLRState(
        topic="AI-assisted screening",
        objective="Measure screening quality",
        context="Software engineering",
        current_step=step,
    )


def make_question() -> ResearchQuestion:
    return ResearchQuestion(
        identifier="RQ1",
        question="How does AI improve literature screening?",
    )


def approve_question(state: SLRState) -> None:
    state.validated_questions = [make_question()]
    state.approved_questions = [make_question()]
    state.human_question_approval = HumanApprovalStatus.APPROVED
    state.research_question_outcome = WorkflowOutcome(
        status="accepted",
        text="RQ1. How does AI improve literature screening?",
        questions=state.validated_questions,
    )


def make_paper(paper_id: str = "P1") -> PaperRecord:
    return PaperRecord(
        id=paper_id,
        title="AI screening",
        abstract="An empirical study",
        source="openalex",
    )


def make_writing() -> WritingExecutionResult:
    step = WritingPlanStep(
        id="S1",
        question_ids=["RQ1"],
        objective="Summarize evidence",
    )
    return WritingExecutionResult(
        status="completed",
        plan=WritingPlanCandidate(
            objective="Measure screening quality",
            steps=[step],
        ),
        plan_metrics=WritingPlanMetrics(
            valid=True,
            question_coverage=1.0,
            evidence_coverage=1.0,
            facet_coverage=1.0,
            dependency_consistency=1.0,
        ),
    )


def test_research_questions_wait_for_human():
    state = make_state(OrchestrationStep.RESEARCH_QUESTIONS)
    state.validated_questions = [make_question()]
    state.research_question_outcome = WorkflowOutcome(
        status="accepted",
        text="RQ1. How does AI improve literature screening?",
        questions=state.validated_questions,
    )

    decision = determine_next_decision(state)

    assert decision.decision_type == SupervisorDecisionType.WAIT_FOR_HUMAN
    assert decision.next_step == OrchestrationStep.WAIT_FOR_HUMAN
    assert "question_approval: unsatisfied" in decision.preconditions


def test_wait_for_human_resumes_after_approval():
    state = make_state(OrchestrationStep.WAIT_FOR_HUMAN)
    approve_question(state)

    decision = determine_next_decision(state)

    assert decision.decision_type == SupervisorDecisionType.NEXT_STEP
    assert decision.next_step == OrchestrationStep.QUERY_CONSTRUCTION


def test_nominal_query_and_search_transitions():
    state = make_state(OrchestrationStep.QUERY_CONSTRUCTION)
    approve_question(state)
    state.query_construction = QueryConstructionResult(
        technologies=["AI"],
        domain_concepts=["screening"],
        research_tasks=["evaluate"],
        queries={"openalex": "(AI AND screening)"},
    )
    decision = determine_next_decision(state)
    assert decision.next_step == OrchestrationStep.SCREENING_CRITERIA

    state.current_step = OrchestrationStep.SEARCH
    state.search_state = SearchState(
        objective=state.objective,
        queries={"openalex": "(AI AND screening)"},
        papers=[make_paper()],
    )
    decision = determine_next_decision(state)
    assert decision.next_step == OrchestrationStep.SCREENING


def test_missing_approved_questions_fails():
    state = make_state(OrchestrationStep.QUERY_CONSTRUCTION)

    decision = determine_next_decision(state)

    assert decision.decision_type == SupervisorDecisionType.FAIL
    assert "questions_approved: unsatisfied" in decision.preconditions


def test_missing_queries_retries():
    state = make_state(OrchestrationStep.QUERY_CONSTRUCTION)
    approve_question(state)

    decision = determine_next_decision(state)

    assert decision.decision_type == SupervisorDecisionType.RETRY
    assert "usable_queries: unsatisfied" in decision.preconditions


def test_missing_search_results_retries_until_limit():
    state = make_state(OrchestrationStep.SEARCH)
    state.query_construction = QueryConstructionResult(
        technologies=["AI"],
        domain_concepts=["screening"],
        research_tasks=["evaluate"],
        queries={"openalex": "(AI AND screening)"},
    )

    retry = determine_next_decision(state)
    assert retry.decision_type == SupervisorDecisionType.RETRY

    state.retry_counts[OrchestrationStep.SEARCH] = state.max_retries
    failed = determine_next_decision(state)
    assert failed.decision_type == SupervisorDecisionType.FAIL


def test_screening_to_full_text_and_missing_included_papers():
    state = make_state(OrchestrationStep.SCREENING)
    state.search_state = SearchState(
        objective=state.objective,
        queries={"openalex": "(AI AND screening)"},
        papers=[make_paper()],
    )
    state.screening_result = ScreeningResult(
        deduplication=DeduplicationResult(
            unique_papers=[make_paper()],
            total_input=1,
            total_unique=1,
        ),
        selected_papers=[make_paper()],
    )

    decision = determine_next_decision(state)
    assert decision.next_step == OrchestrationStep.FULL_TEXT_ELIGIBILITY

    state.current_step = OrchestrationStep.FULL_TEXT_ELIGIBILITY
    state.download_eligibility = None
    decision = determine_next_decision(state)
    assert decision.decision_type == SupervisorDecisionType.FAIL
    assert "included_papers: unsatisfied" in decision.preconditions


def test_missing_evidence_for_one_rq_retries():
    state = make_state(OrchestrationStep.RAG_EXTRACTION)
    approve_question(state)
    state.download_eligibility = DownloadEligibilityResult(
        included_papers=[make_paper()],
    )

    decision = determine_next_decision(state)

    assert decision.decision_type == SupervisorDecisionType.RETRY
    assert "evidence_for_all_questions: unsatisfied" in decision.preconditions


def test_missing_writing_result_retries():
    state = make_state(OrchestrationStep.WRITING)
    approve_question(state)
    state.download_eligibility = DownloadEligibilityResult(
        included_papers=[make_paper()],
    )
    state.evidence_catalog = [{"question_id": "RQ1", "id": "E1"}]

    decision = determine_next_decision(state)

    assert decision.decision_type == SupervisorDecisionType.RETRY
    assert "writing_completed: unsatisfied" in decision.preconditions


@pytest.mark.parametrize(
    ("verdict", "repair_target", "decision_type", "next_step"),
    [
        ("ACCEPT", None, SupervisorDecisionType.FINISH, OrchestrationStep.FINISH),
        ("REVISE", "rag", SupervisorDecisionType.REPAIR, OrchestrationStep.RAG_EXTRACTION),
        ("REVISE", "writing", SupervisorDecisionType.REPAIR, OrchestrationStep.WRITING),
        ("ESCALATE", None, SupervisorDecisionType.WAIT_FOR_HUMAN, OrchestrationStep.WAIT_FOR_HUMAN),
    ],
)
def test_quality_verdict_transitions(
    verdict,
    repair_target,
    decision_type,
    next_step,
):
    state = make_state(OrchestrationStep.QUALITY)
    approve_question(state)
    state.download_eligibility = DownloadEligibilityResult(
        included_papers=[make_paper()],
    )
    state.evidence_catalog = [{"question_id": "RQ1", "id": "E1"}]
    state.writing_result = make_writing()
    state.quality_report = QualityReport(
        project_id="P1",
        objective=state.objective,
        writing_status="completed",
        verdict=verdict,
        quality_score=0.8,
        rq_coverage=1.0,
        feedback="Quality feedback",
        repair_target=repair_target,
    )

    decision = determine_next_decision(state)

    assert decision.decision_type == decision_type
    assert decision.next_step == next_step


def test_revision_limit_prevents_quality_repair():
    state = make_state(OrchestrationStep.QUALITY)
    approve_question(state)
    state.download_eligibility = DownloadEligibilityResult(
        included_papers=[make_paper()],
    )
    state.evidence_catalog = [{"question_id": "RQ1", "id": "E1"}]
    state.writing_result = make_writing()
    state.revision_count = state.max_revisions
    state.quality_report = QualityReport(
        writing_status="completed",
        verdict="REVISE",
        quality_score=0.5,
        rq_coverage=0.5,
        feedback="Needs repair",
        repair_target="writing",
    )

    decision = determine_next_decision(state)

    assert decision.decision_type == SupervisorDecisionType.FAIL
    assert "revision_limit: unsatisfied" in decision.preconditions


def test_worker_error_retries_then_fails_at_limit():
    state = make_state(OrchestrationStep.SEARCH)
    worker_result = WorkerExecutionResult(
        step=OrchestrationStep.SEARCH,
        status=WorkerExecutionStatus.FAILURE,
        attempt=1,
        error="External search provider failed",
    )

    retry = determine_next_decision(state, worker_result)
    assert retry.decision_type == SupervisorDecisionType.RETRY

    worker_result.attempt = state.max_retries + 1
    failed = determine_next_decision(state, worker_result)
    assert failed.decision_type == SupervisorDecisionType.FAIL


def test_pending_human_approval_waits():
    state = make_state(OrchestrationStep.WAIT_FOR_HUMAN)
    state.status = SLRExecutionStatus.WAITING_FOR_HUMAN

    decision = determine_next_decision(state)

    assert decision.decision_type == SupervisorDecisionType.WAIT_FOR_HUMAN


def test_decision_json_serialization():
    state = make_state(OrchestrationStep.RESEARCH_QUESTIONS)
    state.validated_questions = [make_question()]
    state.research_question_outcome = WorkflowOutcome(
        status="accepted",
        text="RQ1. How does AI improve literature screening?",
        questions=state.validated_questions,
    )

    decision = determine_next_decision(state)
    restored = type(decision).model_validate_json(decision.model_dump_json())

    assert restored == decision
