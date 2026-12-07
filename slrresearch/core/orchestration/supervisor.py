from copy import deepcopy

from slrresearch.core.orchestration.contracts import (
    SLRExecutionStatus,
    SupervisorDecision,
    SupervisorDecisionType,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState
from slrresearch.core.orchestration.transitions import (
    TransitionEngine,
)


class Supervisor:
    """Deterministic decision coordinator for SLR workers."""

    def __init__(
        self,
        transition_engine: TransitionEngine | None = None,
    ) -> None:
        self.transition_engine = (
            transition_engine
            if transition_engine is not None
            else TransitionEngine()
        )

    def _worker_status_decision(
        self,
        state: SLRState,
        last_result: WorkerExecutionResult,
    ) -> SupervisorDecision | None:
        if last_result.status == WorkerExecutionStatus.SUCCESS:
            return None

        if last_result.status == WorkerExecutionStatus.WAITING_FOR_HUMAN:
            return SupervisorDecision(
                decision_type=SupervisorDecisionType.WAIT_FOR_HUMAN,
                current_step=state.current_step,
                next_step=last_result.step,
                reason="The Worker suspended execution for human intervention.",
                preconditions=["worker_human_review: unsatisfied"],
                retry_count=state.retry_counts.get(last_result.step, 0),
                revision_count=state.revision_count,
                optional_state_updates={
                    "status": SLRExecutionStatus.WAITING_FOR_HUMAN.value,
                },
            )

        if last_result.status == WorkerExecutionStatus.ABSTAINED:
            return SupervisorDecision(
                decision_type=SupervisorDecisionType.FAIL,
                current_step=state.current_step,
                next_step=None,
                reason="The Worker abstained without a recoverable result.",
                preconditions=["worker_result: unsatisfied"],
                retry_count=state.retry_counts.get(last_result.step, 0),
                revision_count=state.revision_count,
                optional_state_updates={
                    "status": SLRExecutionStatus.FAILED.value,
                    "error": last_result.error or "Worker abstained.",
                },
            )

        return None

    def decide(
        self,
        state: SLRState,
        last_result: WorkerExecutionResult | None = None,
    ) -> SupervisorDecision:
        """Return a deterministic decision without executing or mutating state."""

        isolated_state = state.model_copy(deep=True)

        if last_result is not None:
            worker_decision = self._worker_status_decision(
                isolated_state,
                last_result.model_copy(deep=True),
            )
            if worker_decision is not None:
                return worker_decision

            if (
                last_result.status == WorkerExecutionStatus.SUCCESS
                and last_result.step != isolated_state.current_step
            ):
                return SupervisorDecision(
                    decision_type=SupervisorDecisionType.FAIL,
                    current_step=isolated_state.current_step,
                    next_step=None,
                    reason=(
                        "The Worker returned a result for an unexpected step."
                    ),
                    preconditions=["worker_step_matches_current_step: unsatisfied"],
                    retry_count=isolated_state.retry_counts.get(
                        isolated_state.current_step,
                        0,
                    ),
                    revision_count=isolated_state.revision_count,
                    optional_state_updates={
                        "status": SLRExecutionStatus.FAILED.value,
                        "error": (
                            f"Unexpected Worker result step: "
                            f"{last_result.step.value}"
                        ),
                    },
                )

        return self.transition_engine.determine_decision(
            isolated_state,
            last_result.model_copy(deep=True)
            if last_result is not None
            else None,
        )
