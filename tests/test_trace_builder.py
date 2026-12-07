from datetime import datetime, timedelta, timezone

from slrresearch.core.orchestration.contracts import (
    HumanReviewRecord,
    OrchestrationError,
    OrchestrationStep,
    RevisionAttempt,
    SupervisorDecision,
    SupervisorDecisionType,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState
from slrresearch.core.orchestration.trace_builder import build_execution_trace
from slrresearch.core.react.contracts import Observation, SearchState, TraceEvent


def test_build_execution_trace_orders_and_preserves_real_records():
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=2)
    t2 = t0 + timedelta(seconds=4)
    t3 = t0 + timedelta(seconds=6)
    t4 = t0 + timedelta(seconds=8)

    state = SLRState(
        project_id="proj-trace",
        topic="Automated SLR",
        objective="Verify traceability",
        context="Empirical study",
        execution_history=[
            WorkerExecutionResult(
                step=OrchestrationStep.RESEARCH_QUESTIONS,
                status=WorkerExecutionStatus.WAITING_FOR_HUMAN,
                message="Questions generated",
                attempt=1,
                metadata={"duration_seconds": 1.25},
                started_at=t0,
                completed_at=t1,
            ),
            WorkerExecutionResult(
                step=OrchestrationStep.SEARCH,
                status=WorkerExecutionStatus.FAILURE,
                message="Timeout",
                error="TimeoutError: OpenAlex timeout",
                attempt=1,
                metadata={"duration_seconds": 2.0},
                started_at=t2,
                completed_at=t3,
            ),
        ],
        supervisor_decisions=[
            SupervisorDecision(
                decision_type=SupervisorDecisionType.WAIT_FOR_HUMAN,
                current_step=OrchestrationStep.RESEARCH_QUESTIONS,
                next_step=OrchestrationStep.WAIT_FOR_HUMAN,
                reason="Human validation required.",
                preconditions=["questions_generated: satisfied"],
                created_at=t1,
            ),
            SupervisorDecision(
                decision_type=SupervisorDecisionType.RETRY,
                current_step=OrchestrationStep.SEARCH,
                next_step=OrchestrationStep.SEARCH,
                reason="Worker error on search; retry is allowed.",
                preconditions=["worker_result: unsatisfied"],
                retry_count=1,
                created_at=t3,
            ),
        ],
        human_review_history=[
            HumanReviewRecord(
                step=OrchestrationStep.RESEARCH_QUESTIONS,
                decision="approved",
                reason="Looks good",
                created_at=t2,
            )
        ],
        revision_history=[
            RevisionAttempt(
                step="writing",
                revision=1,
                target="writing",
                reason="Missing RQ2 synthesis",
                created_at=t4,
            )
        ],
        errors=[
            OrchestrationError(
                step=OrchestrationStep.SEARCH,
                message="OpenAlex timeout",
                error_type="TimeoutError",
                attempt=1,
                created_at=t3,
            )
        ],
        search_state=SearchState(
            objective="Verify traceability",
            queries={"openalex": '("LLM" AND "SLR")'},
            trace=[
                TraceEvent(
                    step=1,
                    action={"action": "search", "tool": "openalex", "limit": 5},
                    observation=Observation(
                        tool="openalex",
                        status="success",
                        count=4,
                        latency_seconds=0.8,
                    ),
                )
            ],
        ),
    )

    events = build_execution_trace(state)

    assert len(events) == 8
    categories = {event.category for event in events}
    assert categories == {"agent", "orchestrator", "human", "error"}

    search_sub_events = [
        event for event in events if event.event_type == "search_react_search"
    ]
    assert len(search_sub_events) == 1
    # Sub-events without wall-clock timestamps must not fabricate one
    assert search_sub_events[0].timestamp is None

    retry_events = [event for event in events if event.is_retry_or_repair]
    assert len(retry_events) == 2
    assert any(event.is_error for event in events)
