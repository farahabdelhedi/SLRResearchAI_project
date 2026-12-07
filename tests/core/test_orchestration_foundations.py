from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from slrresearch.core.orchestration.contracts import (
    ExecutionAttempt,
    HumanApprovalStatus,
    OrchestrationStep,
    SLRExecutionStatus,
    SupervisorDecision,
    SupervisorDecisionType,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState
from slrresearch.schemas.query_construction import QueryConstructionResult
from slrresearch.schemas.research_question import (
    ResearchQuestion,
    WorkflowOutcome,
)


def make_minimal_state() -> SLRState:
    return SLRState(
        topic="LLM-assisted screening",
        objective="Evaluate screening performance",
        context="Systematic literature review",
    )


def test_create_minimal_state():
    state = make_minimal_state()

    assert state.topic == "LLM-assisted screening"
    assert state.status == SLRExecutionStatus.IN_PROGRESS
    assert state.current_step == OrchestrationStep.RESEARCH_QUESTIONS
    assert state.next_step is None


def test_safe_defaults_are_isolated_lists_and_dicts():
    first = make_minimal_state()
    second = make_minimal_state()

    first.completed_steps.append(OrchestrationStep.SEARCH)
    first.retry_counts[OrchestrationStep.SEARCH] = 1
    first.approved_questions.append(
        ResearchQuestion(
            identifier="RQ1",
            question="How is AI used in systematic literature reviews?",
        )
    )

    assert second.completed_steps == []
    assert second.retry_counts == {}
    assert second.approved_questions == []


def test_required_fields_are_validated():
    with pytest.raises(ValidationError):
        SLRState(topic="", objective="", context="")


def test_json_round_trip_preserves_state():
    state = make_minimal_state()
    state.project_id = "project-001"
    state.status = SLRExecutionStatus.WAITING_FOR_HUMAN
    state.next_step = OrchestrationStep.QUERY_CONSTRUCTION

    restored = SLRState.model_validate_json(state.model_dump_json())

    assert restored == state
    assert restored.project_id == "project-001"
    assert restored.status == SLRExecutionStatus.WAITING_FOR_HUMAN


def test_existing_pydantic_result_is_preserved():
    state = make_minimal_state()
    outcome = WorkflowOutcome(
        status="accepted",
        text="RQ1. A sufficiently detailed research question.",
        questions=[
            ResearchQuestion(
                identifier="RQ1",
                question="How is AI used in systematic literature reviews?",
            )
        ],
    )
    query = QueryConstructionResult(
        technologies=["LLM"],
        domain_concepts=["screening"],
        research_tasks=["automation"],
        queries={"test": "(LLM AND screening)"},
    )

    state.research_question_outcome = outcome
    state.query_construction = query

    restored = SLRState.model_validate_json(state.model_dump_json())

    assert isinstance(restored.research_question_outcome, WorkflowOutcome)
    assert isinstance(restored.query_construction, QueryConstructionResult)
    assert restored.query_construction.queries["test"] == "(LLM AND screening)"


def test_supervisor_decision_is_created_and_validated():
    decision = SupervisorDecision(
        decision_type=SupervisorDecisionType.NEXT_STEP,
        current_step=OrchestrationStep.RESEARCH_QUESTIONS,
        next_step=OrchestrationStep.QUERY_CONSTRUCTION,
        reason="Les questions approuvées sont disponibles.",
        preconditions=["approval=approved", "questions=3"],
        retry_count=0,
        revision_count=0,
    )

    assert decision.decision_type == SupervisorDecisionType.NEXT_STEP
    assert decision.next_step == OrchestrationStep.QUERY_CONSTRUCTION
    assert isinstance(decision.created_at, datetime)

    with pytest.raises(ValidationError):
        SupervisorDecision(
            decision_type=SupervisorDecisionType.FAIL,
            reason="",
        )


def test_decisions_and_worker_results_are_kept_in_history():
    state = make_minimal_state()
    state.human_question_approval = HumanApprovalStatus.APPROVED

    decision = SupervisorDecision(
        decision_type=SupervisorDecisionType.NEXT_STEP,
        current_step=OrchestrationStep.RESEARCH_QUESTIONS,
        next_step=OrchestrationStep.QUERY_CONSTRUCTION,
        reason="Human approval completed.",
    )
    result = WorkerExecutionResult(
        step=OrchestrationStep.RESEARCH_QUESTIONS,
        status=WorkerExecutionStatus.SUCCESS,
        attempt=1,
        completed_at=datetime.now(timezone.utc),
    )
    attempt = ExecutionAttempt(
        step=OrchestrationStep.RESEARCH_QUESTIONS,
        attempt=1,
        status=WorkerExecutionStatus.SUCCESS,
        started_at=datetime.now(timezone.utc),
    )

    state.supervisor_decisions.append(decision)
    state.execution_history.append(result)
    state.execution_attempts.append(attempt)

    assert state.supervisor_decisions == [decision]
    assert state.execution_history == [result]
    assert state.execution_attempts == [attempt]
