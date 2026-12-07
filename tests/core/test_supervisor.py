from copy import deepcopy
from datetime import datetime, timezone

from slrresearch.core.adaptive_rag.contracts import EvidenceFacet
from slrresearch.core.orchestration.contracts import (
    HumanApprovalStatus,
    OrchestrationError,
    OrchestrationStep,
    SLRExecutionStatus,
    SupervisorDecisionType,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState
from slrresearch.core.orchestration.supervisor import Supervisor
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


def approve_questions(state: SLRState) -> None:
    questions = [make_question()]
    state.validated_questions = questions
    state.approved_questions = questions
    state.human_question_approval = HumanApprovalStatus.APPROVED
    state.research_question_outcome = WorkflowOutcome(
        status="accepted",
        text="RQ1. How does AI improve literature screening?",
        questions=questions,
    )


def make_paper() -> PaperRecord:
    return PaperRecord(
        id="P1",
        title="AI screening",
        abstract="An empirical study",
        source="openalex",
    )


def make_writing() -> WritingExecutionResult:
    return WritingExecutionResult(
        status="completed",
        plan=WritingPlanCandidate(
            objective="Measure screening quality",
            steps=[
                WritingPlanStep(
                    id="S1",
                    question_ids=["RQ1"],
                    objective="Summarize evidence",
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
    )


def prepare_quality_state(verdict: str, repair_target: str | None = None) -> SLRState:
    state = make_state(OrchestrationStep.QUALITY)
    approve_questions(state)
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
    return state


def test_first_decision_initializes_research_questions():
    state = make_state(OrchestrationStep.RESEARCH_QUESTIONS)

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.FAIL
    assert decision.current_step == OrchestrationStep.RESEARCH_QUESTIONS


def test_moves_to_human_validation_for_valid_questions():
    state = make_state(OrchestrationStep.RESEARCH_QUESTIONS)
    state.validated_questions = [make_question()]
    state.research_question_outcome = WorkflowOutcome(
        status="accepted",
        text="RQ1. How does AI improve literature screening?",
        questions=state.validated_questions,
    )

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.WAIT_FOR_HUMAN
    assert decision.next_step == OrchestrationStep.WAIT_FOR_HUMAN


def test_waits_while_human_approval_is_pending():
    state = make_state(OrchestrationStep.WAIT_FOR_HUMAN)
    state.status = SLRExecutionStatus.WAITING_FOR_HUMAN

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.WAIT_FOR_HUMAN


def test_resumes_to_query_construction_after_approval():
    state = make_state(OrchestrationStep.WAIT_FOR_HUMAN)
    approve_questions(state)

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.NEXT_STEP
    assert decision.next_step == OrchestrationStep.QUERY_CONSTRUCTION


def test_successful_worker_result_uses_state():
    state = make_state(OrchestrationStep.QUERY_CONSTRUCTION)
    approve_questions(state)
    state.query_construction = QueryConstructionResult(
        technologies=["AI"],
        domain_concepts=["screening"],
        research_tasks=["evaluate"],
        queries={"openalex": "(AI AND screening)"},
    )
    result = WorkerExecutionResult(
        step=OrchestrationStep.QUERY_CONSTRUCTION,
        status=WorkerExecutionStatus.SUCCESS,
    )

    decision = Supervisor().decide(state, result)

    assert decision.decision_type == SupervisorDecisionType.NEXT_STEP
    assert decision.next_step == OrchestrationStep.SCREENING_CRITERIA


def test_failed_worker_result_is_retryable():
    state = make_state(OrchestrationStep.SEARCH)
    result = WorkerExecutionResult(
        step=OrchestrationStep.SEARCH,
        status=WorkerExecutionStatus.FAILURE,
        attempt=1,
        error="Search provider unavailable",
    )

    decision = Supervisor().decide(state, result)

    assert decision.decision_type == SupervisorDecisionType.RETRY
    assert decision.next_step == OrchestrationStep.SEARCH


def test_failed_worker_result_exceeds_retry_limit():
    state = make_state(OrchestrationStep.SEARCH)
    state.retry_counts[OrchestrationStep.SEARCH] = state.max_retries
    result = WorkerExecutionResult(
        step=OrchestrationStep.SEARCH,
        status=WorkerExecutionStatus.FAILURE,
        attempt=4,
        error="Search provider unavailable",
    )

    decision = Supervisor().decide(state, result)

    assert decision.decision_type == SupervisorDecisionType.FAIL
    assert "status" in decision.optional_state_updates


def test_worker_waiting_for_human_is_respected():
    state = make_state(OrchestrationStep.SCREENING)
    result = WorkerExecutionResult(
        step=OrchestrationStep.SCREENING,
        status=WorkerExecutionStatus.WAITING_FOR_HUMAN,
    )

    decision = Supervisor().decide(state, result)

    assert decision.decision_type == SupervisorDecisionType.WAIT_FOR_HUMAN
    assert decision.optional_state_updates["status"] == "waiting_for_human"


def test_worker_abstention_is_not_recovered():
    state = make_state(OrchestrationStep.RAG_EXTRACTION)
    result = WorkerExecutionResult(
        step=OrchestrationStep.RAG_EXTRACTION,
        status=WorkerExecutionStatus.ABSTAINED,
        error="No evidence can be retrieved",
    )

    decision = Supervisor().decide(state, result)

    assert decision.decision_type == SupervisorDecisionType.FAIL


def test_rag_repair_decision():
    state = prepare_quality_state("REVISE", "rag")

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.REPAIR
    assert decision.next_step == OrchestrationStep.RAG_EXTRACTION


def test_writing_repair_decision():
    state = prepare_quality_state("REVISE", "writing")

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.REPAIR
    assert decision.next_step == OrchestrationStep.WRITING


def test_quality_accept_finishes():
    state = prepare_quality_state("ACCEPT")

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.FINISH
    assert decision.next_step == OrchestrationStep.FINISH


def test_quality_escalate_waits_for_human():
    state = prepare_quality_state("ESCALATE")

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.WAIT_FOR_HUMAN
    assert decision.next_step == OrchestrationStep.WAIT_FOR_HUMAN


def test_quality_revise_without_repair_target_fails():
    state = prepare_quality_state("REVISE")

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.FAIL


def test_revision_limit_is_enforced():
    state = prepare_quality_state("REVISE", "writing")
    state.revision_count = state.max_revisions

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.FAIL
    assert "revision_limit: unsatisfied" in decision.preconditions


def test_recorded_worker_error_is_not_ignored():
    state = make_state(OrchestrationStep.SEARCH)
    state.error = OrchestrationError(
        step=OrchestrationStep.SEARCH,
        message="Provider connection failed",
    )

    decision = Supervisor().decide(state)

    assert decision.decision_type == SupervisorDecisionType.FAIL


def test_successful_result_from_wrong_step_is_rejected():
    state = make_state(OrchestrationStep.SEARCH)
    result = WorkerExecutionResult(
        step=OrchestrationStep.QUALITY,
        status=WorkerExecutionStatus.SUCCESS,
    )

    decision = Supervisor().decide(state, result)

    assert decision.decision_type == SupervisorDecisionType.FAIL
    assert "worker_step_matches_current_step: unsatisfied" in decision.preconditions


def test_decisions_do_not_mutate_shared_state():
    state = make_state(OrchestrationStep.RESEARCH_QUESTIONS)
    state.validated_questions = [make_question()]
    state.research_question_outcome = WorkflowOutcome(
        status="accepted",
        text="RQ1. How does AI improve literature screening?",
        questions=state.validated_questions,
    )
    before = state.model_dump(mode="json")

    first = Supervisor().decide(state)
    second = Supervisor().decide(state)

    assert first == first.model_copy(deep=True)
    assert second == second.model_copy(deep=True)
    assert state.model_dump(mode="json") == before


def test_decision_is_json_serializable():
    decision = Supervisor().decide(make_state(OrchestrationStep.RESEARCH_QUESTIONS))

    restored = type(decision).model_validate_json(decision.model_dump_json())

    assert restored == decision
