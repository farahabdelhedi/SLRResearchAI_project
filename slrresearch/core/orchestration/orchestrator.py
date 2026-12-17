from collections.abc import Callable
from datetime import datetime, timezone
from traceback import format_exc
from typing import Any

from slrresearch.core.adaptive_rag.contracts import EvidenceFacet
from slrresearch.core.orchestration.contracts import (
    ExecutionAttempt,
    HumanApprovalStatus,
    OrchestrationError,
    OrchestrationStep,
    OutputValidationIssue,
    RevisionAttempt,
    SLRExecutionStatus,
    SupervisorDecision,
    SupervisorDecisionType,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState
from slrresearch.core.orchestration.supervisor import Supervisor
from slrresearch.core.orchestration.worker_registry import (
    WorkerNotRegisteredError,
    WorkerRegistry,
)
from slrresearch.core.orchestration.workers.base import BaseWorker, Worker
from slrresearch.core.react.contracts import SearchState
from slrresearch.schemas.download_eligibility import DownloadEligibilityResult
from slrresearch.schemas.quality import QualityReport
from slrresearch.schemas.query_construction import QueryConstructionResult
from slrresearch.schemas.research_question import WorkflowOutcome
from slrresearch.schemas.screening import ScreeningCriteria, ScreeningResult
from slrresearch.schemas.writing_plan import WritingExecutionResult


class Orchestrator:
    """Run registered Workers and let the Supervisor choose every transition."""

    def __init__(
        self,
        supervisor: Supervisor,
        worker_registry: WorkerRegistry,
        max_steps: int = 100,
        on_state_change: Callable[[SLRState], None] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least one.")
        self.supervisor = supervisor
        self.worker_registry = worker_registry
        self.max_steps = max_steps
        self.on_state_change = on_state_change

    def _notify_state_change(self, state: SLRState) -> None:
        if self.on_state_change is not None:
            self.on_state_change(state)

    def run(self, state: SLRState) -> SLRState:
        if state.status in {
            SLRExecutionStatus.COMPLETED,
            SLRExecutionStatus.FAILED,
            SLRExecutionStatus.WAITING_FOR_HUMAN,
        }:
            return state
        return self._drive(state, resume_waiting_result=False)

    def resume(self, state: SLRState) -> SLRState:
        if state.status != SLRExecutionStatus.WAITING_FOR_HUMAN:
            raise ValueError(
                "Only a session waiting for human input can be resumed."
            )
        state.status = SLRExecutionStatus.IN_PROGRESS
        state.next_step = state.current_step
        state.updated_at = datetime.now(timezone.utc)
        self._notify_state_change(state)
        return self._drive(state, resume_waiting_result=True)

    def _drive(
        self,
        state: SLRState,
        resume_waiting_result: bool,
    ) -> SLRState:
        last_result: WorkerExecutionResult | None = None
        latest = state.execution_history[-1] if state.execution_history else None

        if resume_waiting_result:
            last_result = None
        elif latest is not None and latest.step == state.current_step:
            last_result = latest
        else:
            initial_result = self._execute_step(state, state.current_step)
            if initial_result is None:
                return state
            last_result = initial_result

        while True:
            if state.status in {
                SLRExecutionStatus.COMPLETED,
                SLRExecutionStatus.FAILED,
            }:
                return state
            if (
                state.status == SLRExecutionStatus.WAITING_FOR_HUMAN
                and last_result is None
            ):
                return state

            decision = self._decide(state, last_result)
            if decision is None:
                return state
            self._record_decision(state, decision)

            if decision.decision_type == SupervisorDecisionType.WAIT_FOR_HUMAN:
                state.status = SLRExecutionStatus.WAITING_FOR_HUMAN
                state.next_step = OrchestrationStep.WAIT_FOR_HUMAN
                if (
                    state.output_validation_issue is not None
                    and state.output_validation_issue.step
                    == OrchestrationStep.SCREENING_CRITERIA
                ):
                    state.human_criteria_approval = (
                        HumanApprovalStatus.PENDING
                    )
                if (
                    state.output_validation_issue is not None
                    and state.output_validation_issue.step
                    == OrchestrationStep.RESEARCH_QUESTIONS
                ):
                    state.human_question_approval = (
                        HumanApprovalStatus.PENDING
                    )
                state.updated_at = datetime.now(timezone.utc)
                self._notify_state_change(state)
                return state

            if decision.decision_type == SupervisorDecisionType.FINISH:
                if (
                    state.quality_report is None
                    or state.quality_report.verdict != "ACCEPT"
                    or state.writing_result is None
                    or state.writing_result.status != "completed"
                ):
                    self._fail(
                        state,
                        "FINISH requires completed writing and Quality ACCEPT.",
                        step=decision.current_step or state.current_step,
                        error_type="invalid_finish_decision",
                    )
                else:
                    self._finish(state)
                return state

            if decision.decision_type == SupervisorDecisionType.FAIL:
                worker_error = decision.optional_state_updates.get("error")
                message = decision.reason
                if worker_error and worker_error not in decision.reason:
                    message = f"{decision.reason} {worker_error}"
                reason = decision.reason.casefold()
                error_type = "supervisor_failure"
                if "retry limit" in reason or "retry budget" in reason:
                    error_type = "retry_limit_exceeded"
                elif "revision limit" in reason or "revision budget" in reason:
                    error_type = "revision_limit_exceeded"
                self._fail(
                    state,
                    str(message),
                    step=decision.current_step or state.current_step,
                    error_type=error_type,
                )
                return state

            target_step = self._target_step(state, decision)
            if target_step is None:
                return state

            if decision.decision_type == SupervisorDecisionType.NEXT_STEP:
                if decision.current_step is not None:
                    self._mark_completed(state, decision.current_step)
            elif decision.decision_type == SupervisorDecisionType.RETRY:
                self._register_retry(state, decision, target_step)
                if state.status == SLRExecutionStatus.FAILED:
                    return state
            elif decision.decision_type == SupervisorDecisionType.REPAIR:
                if not self._register_revision(state, decision, target_step):
                    return state

            state.current_step = target_step
            state.next_step = target_step
            state.status = SLRExecutionStatus.IN_PROGRESS
            state.updated_at = datetime.now(timezone.utc)
            self._notify_state_change(state)

            last_result = self._execute_step(state, target_step)
            if last_result is None:
                return state

        return state

    def _decide(
        self,
        state: SLRState,
        last_result: WorkerExecutionResult | None,
    ) -> SupervisorDecision | None:
        try:
            decision = self.supervisor.decide(
                state=state,
                last_result=last_result,
            )
            if not isinstance(decision, SupervisorDecision):
                decision = SupervisorDecision.model_validate(decision)
            return decision
        except Exception as error:
            self._fail(
                state,
                f"Supervisor decision failed: {type(error).__name__}: {error}",
                step=state.current_step,
                error_type="supervisor_error",
                metadata={"traceback": format_exc()},
            )
            return None

    def _target_step(
        self,
        state: SLRState,
        decision: SupervisorDecision,
    ) -> OrchestrationStep | None:
        target = decision.next_step
        if decision.decision_type in {
            SupervisorDecisionType.NEXT_STEP,
            SupervisorDecisionType.REPAIR,
        } and any(
            precondition.endswith(": unsatisfied")
            for precondition in decision.preconditions
        ):
            self._fail(
                state,
                "Supervisor decision contains an unsatisfied precondition.",
                step=decision.current_step or state.current_step,
                error_type="unsatisfied_precondition",
            )
            return None
        if target is None:
            self._fail(
                state,
                f"{decision.decision_type.value} decision has no next_step.",
                step=decision.current_step or state.current_step,
                error_type="invalid_supervisor_decision",
            )
            return None
        if target in {
            OrchestrationStep.WAIT_FOR_HUMAN,
            OrchestrationStep.FINISH,
        }:
            self._fail(
                state,
                f"{target.value} is a control step and cannot be dispatched.",
                step=decision.current_step or state.current_step,
                error_type="invalid_supervisor_decision",
            )
            return None
        if decision.decision_type == SupervisorDecisionType.RETRY:
            if target != state.current_step:
                self._fail(
                    state,
                    "A RETRY decision must target the current step.",
                    step=state.current_step,
                    error_type="invalid_supervisor_decision",
                )
                return None
        if decision.decision_type == SupervisorDecisionType.REPAIR:
            if target not in {
                OrchestrationStep.RAG_EXTRACTION,
                OrchestrationStep.WRITING,
            }:
                self._fail(
                    state,
                    "A REPAIR decision must target RAG Extraction or Writing.",
                    step=state.current_step,
                    error_type="invalid_supervisor_decision",
                )
                return None
        return target

    def _register_retry(
        self,
        state: SLRState,
        decision: SupervisorDecision,
        step: OrchestrationStep,
    ) -> None:
        count = state.retry_counts.get(step, 0)
        if count >= state.max_retries:
            self._fail(
                state,
                f"Retry budget exceeded for {step.value}.",
                step=step,
                error_type="retry_limit_exceeded",
            )
            return

        reported_counts = decision.optional_state_updates.get(
            "retry_counts",
            {},
        )
        reported_count = (
            reported_counts.get(step.value)
            if isinstance(reported_counts, dict)
            else None
        )
        state.retry_counts[step] = (
            reported_count
            if isinstance(reported_count, int) and reported_count > count
            else count + 1
        )
        if state.retry_counts[step] > state.max_retries:
            self._fail(
                state,
                f"Retry budget exceeded for {step.value}.",
                step=step,
                error_type="retry_limit_exceeded",
            )

    def _register_revision(
        self,
        state: SLRState,
        decision: SupervisorDecision,
        step: OrchestrationStep,
    ) -> bool:
        if state.revision_count >= state.max_revisions:
            self._fail(
                state,
                "Quality revision budget exceeded.",
                step=decision.current_step or state.current_step,
                error_type="revision_limit_exceeded",
            )
            return False

        target = "rag" if step == OrchestrationStep.RAG_EXTRACTION else "writing"
        state.revision_count += 1
        state.revision_history.append(
            RevisionAttempt(
                step=step.value,
                revision=state.revision_count,
                target=target,
                reason=decision.reason,
            )
        )
        return True

    def _execute_step(
        self,
        state: SLRState,
        step: OrchestrationStep,
    ) -> WorkerExecutionResult | None:
        state.current_step = step
        state.next_step = None
        state.status = SLRExecutionStatus.IN_PROGRESS
        state.updated_at = datetime.now(timezone.utc)
        self._notify_state_change(state)
        if len(state.execution_history) >= self.max_steps:
            self._fail(
                state,
                f"Maximum Worker execution count ({self.max_steps}) exceeded.",
                step=step,
                error_type="max_steps_exceeded",
            )
            return None

        try:
            worker: Worker = self.worker_registry.get(step)
        except (WorkerNotRegisteredError, TypeError) as error:
            self._fail(
                state,
                str(error),
                step=step,
                error_type="worker_not_registered",
            )
            return None

        started_at = datetime.now(timezone.utc)
        try:
            if (
                step == OrchestrationStep.WRITING
                and isinstance(state.extraction_result, dict)
            ):
                from slrresearch.workflows.extraction_workflow import (
                    ExtractionWorkflowResult,
                )

                state.extraction_result = (
                    ExtractionWorkflowResult.model_validate(
                        state.extraction_result
                    )
                )
            if isinstance(worker, BaseWorker):
                raw_result = worker.execute(
                    state,
                    progress_callback=self._notify_state_change,
                )
            else:
                raw_result = worker.execute(state)
            if not isinstance(raw_result, WorkerExecutionResult):
                raw_result = WorkerExecutionResult.model_validate(raw_result)
            if raw_result.step != step:
                raise ValueError(
                    f"Worker for {step.value} returned a result for "
                    f"{raw_result.step.value}."
                )
            expected_attempt = state.retry_counts.get(step, 0) + 1
            result = raw_result.model_copy(
                update={
                    "attempt": expected_attempt,
                    "revision": state.revision_count,
                    "completed_at": (
                        raw_result.completed_at
                        or datetime.now(timezone.utc)
                    ),
                }
            )
        except Exception as error:
            error_type = (
                f"{type(error).__module__}.{type(error).__qualname__}"
            )
            result = WorkerExecutionResult(
                step=step,
                status=WorkerExecutionStatus.FAILURE,
                message=f"{type(error).__name__}: {error}",
                error=f"{error_type}: {error}",
                attempt=state.retry_counts.get(step, 0) + 1,
                revision=state.revision_count,
                metadata={
                    "error_type": error_type,
                    "traceback": format_exc(),
                },
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
            )

        try:
            is_final_rq_validation_failure = (
                result.status == WorkerExecutionStatus.FAILURE
                and result.step == OrchestrationStep.RESEARCH_QUESTIONS
                and result.metadata.get("failure_category")
                == "output_validation"
                and result.attempt > state.max_retries
            )
            if (
                result.status != WorkerExecutionStatus.FAILURE
                or is_final_rq_validation_failure
            ):
                self._update_business_state(state, result)
        except Exception as error:
            error_type = (
                f"{type(error).__module__}.{type(error).__qualname__}"
            )
            result = WorkerExecutionResult(
                step=step,
                status=WorkerExecutionStatus.FAILURE,
                message=f"Invalid Worker result: {type(error).__name__}: {error}",
                error=f"{error_type}: {error}",
                attempt=state.retry_counts.get(step, 0) + 1,
                revision=state.revision_count,
                metadata={
                    "error_type": error_type,
                    "traceback": format_exc(),
                },
                started_at=result.started_at,
                completed_at=datetime.now(timezone.utc),
            )

        self._record_worker_result(state, result)
        state.next_step = None
        state.updated_at = datetime.now(timezone.utc)
        self._notify_state_change(state)
        return result

    def _update_business_state(
        self,
        state: SLRState,
        result: WorkerExecutionResult,
    ) -> None:
        value = result.result
        step = result.step

        if step == OrchestrationStep.RESEARCH_QUESTIONS:
            outcome_value = value.get("outcome") if isinstance(value, dict) else value
            if outcome_value is None:
                raise ValueError("Research Questions Worker returned no outcome.")
            outcome = (
                outcome_value
                if isinstance(outcome_value, WorkflowOutcome)
                else WorkflowOutcome.model_validate(outcome_value)
            )
            state.research_question_outcome = outcome
            state.generated_questions = list(outcome.questions)
            state.validated_questions = (
                list(outcome.questions)
                if outcome.status in {"accepted", "repaired"}
                else []
            )
            state.human_question_approval = HumanApprovalStatus.PENDING

        elif step == OrchestrationStep.QUERY_CONSTRUCTION:
            state.query_construction = (
                value
                if isinstance(value, QueryConstructionResult)
                else QueryConstructionResult.model_validate(value)
            )

        elif step == OrchestrationStep.SCREENING_CRITERIA:
            criteria_value = value.get("criteria") if isinstance(value, dict) else value
            state.screening_criteria = (
                criteria_value
                if isinstance(criteria_value, ScreeningCriteria)
                else ScreeningCriteria.model_validate(criteria_value)
            )
            state.human_criteria_approval = HumanApprovalStatus.PENDING

        elif step == OrchestrationStep.SEARCH:
            state.search_state = (
                value if isinstance(value, SearchState)
                else SearchState.model_validate(value)
            )

        elif step == OrchestrationStep.SCREENING:
            state.screening_result = (
                value if isinstance(value, ScreeningResult)
                else ScreeningResult.model_validate(value)
            )

        elif step == OrchestrationStep.FULL_TEXT_ELIGIBILITY:
            if isinstance(value, ScreeningResult):
                return
            state.download_eligibility = (
                value if isinstance(value, DownloadEligibilityResult)
                else DownloadEligibilityResult.model_validate(value)
            )

        elif step == OrchestrationStep.RAG_EXTRACTION:
            if isinstance(value, DownloadEligibilityResult):
                return
            if not isinstance(value, dict) and not hasattr(
                value,
                "extraction_result",
            ):
                raise ValueError(
                    "RAG Worker result must include an extraction_result."
                )
            facets = self._read_value(value, "facets_by_question", {})
            parsed_facets = {
                question_id: [
                    facet if isinstance(facet, EvidenceFacet)
                    else EvidenceFacet.model_validate(facet)
                    for facet in question_facets
                ]
                for question_id, question_facets in facets.items()
            }
            extraction = self._read_value(value, "extraction_result")
            question_results = self._read_value(extraction, "results", [])
            if question_results is None:
                raise ValueError("RAG extraction returned no question results.")
            retrieved_chunks = [
                retrieved
                for question_result in question_results
                for retrieved in self._read_value(
                    question_result,
                    "retrieved_chunks",
                    [],
                )
            ]
            state.extraction_result = value
            state.facets_by_question = parsed_facets
            state.retrieved_chunks = retrieved_chunks

        elif step == OrchestrationStep.WRITING:
            if not isinstance(value, dict):
                raise ValueError("Writing Worker result must be a mapping.")
            workflow_result = value.get("writing_workflow_result")
            execution = self._read_value(workflow_result, "execution_result")
            if execution is None:
                raise ValueError(
                    "Writing Worker result has no execution_result."
                )
            writing_result = (
                execution if isinstance(execution, WritingExecutionResult)
                else WritingExecutionResult.model_validate(execution)
            )
            evidence_catalog = list(value.get("evidence_catalog", []))
            state.writing_result = writing_result
            state.evidence_catalog = evidence_catalog

        elif step == OrchestrationStep.QUALITY:
            state.quality_report = (
                value if isinstance(value, QualityReport)
                else QualityReport.model_validate(value)
            )

    @staticmethod
    def _read_value(value: Any, key: str, default: Any = None) -> Any:
        if isinstance(value, dict):
            return value.get(key, default)
        return getattr(value, key, default)

    def _record_worker_result(
        self,
        state: SLRState,
        result: WorkerExecutionResult,
    ) -> None:
        state.execution_history.append(result)
        state.execution_attempts.append(
            ExecutionAttempt(
                step=result.step,
                attempt=result.attempt,
                status=result.status,
                started_at=result.started_at,
                completed_at=result.completed_at,
                error=result.error,
            )
        )

        if result.status == WorkerExecutionStatus.FAILURE:
            if result.step not in state.failed_steps:
                state.failed_steps.append(result.step)
            issue_data = result.metadata.get("output_validation_issue")
            if isinstance(issue_data, dict):
                state.output_validation_issue = (
                    OutputValidationIssue.model_validate(issue_data)
                )
            elif (
                state.output_validation_issue is not None
                and state.output_validation_issue.step == result.step
            ):
                state.output_validation_issue = None
            error = OrchestrationError(
                step=result.step,
                message=result.error or result.message or "Worker failed.",
                error_type=result.metadata.get(
                    "error_type",
                    "worker_error",
                ),
                attempt=result.attempt,
            )
            state.error = error
            state.errors.append(error)
        elif result.status == WorkerExecutionStatus.SUCCESS:
            if (
                state.output_validation_issue is not None
                and state.output_validation_issue.step == result.step
            ):
                state.output_validation_issue = None
            self._mark_completed(state, result.step)
            if result.step in state.failed_steps:
                state.failed_steps.remove(result.step)
            if state.error is not None and state.error.step == result.step:
                state.error = None
        elif result.status == WorkerExecutionStatus.WAITING_FOR_HUMAN:
            if (
                state.output_validation_issue is not None
                and state.output_validation_issue.step == result.step
            ):
                state.output_validation_issue = None
            if result.step in state.failed_steps:
                state.failed_steps.remove(result.step)
            if state.error is not None and state.error.step == result.step:
                state.error = None
            state.status = SLRExecutionStatus.WAITING_FOR_HUMAN
            state.next_step = OrchestrationStep.WAIT_FOR_HUMAN

    @staticmethod
    def _mark_completed(
        state: SLRState,
        step: OrchestrationStep,
    ) -> None:
        if step not in state.completed_steps:
            state.completed_steps.append(step)

    def _record_decision(
        self,
        state: SLRState,
        decision: SupervisorDecision,
    ) -> None:
        state.supervisor_decisions.append(decision.model_copy(deep=True))
        state.updated_at = datetime.now(timezone.utc)
        self._notify_state_change(state)

    def _finish(self, state: SLRState) -> None:
        self._mark_completed(state, OrchestrationStep.QUALITY)
        state.status = SLRExecutionStatus.COMPLETED
        state.current_step = OrchestrationStep.FINISH
        state.next_step = OrchestrationStep.FINISH
        state.final_result = (
            state.quality_report.model_dump(mode="json")
            if state.quality_report is not None
            else None
        )
        state.updated_at = datetime.now(timezone.utc)
        self._notify_state_change(state)

    def _fail(
        self,
        state: SLRState,
        message: str,
        step: OrchestrationStep,
        error_type: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if (
            state.error is None
            or state.error.step != step
            or state.error.message != message
            or state.error.error_type != error_type
        ):
            error = OrchestrationError(
                step=step,
                message=message or "Orchestration failed.",
                error_type=error_type,
                attempt=state.retry_counts.get(step, 0) + 1,
            )
            state.error = error
            state.errors.append(error)
        if step not in state.failed_steps:
            state.failed_steps.append(step)
        state.status = SLRExecutionStatus.FAILED
        state.current_step = step
        state.next_step = None
        if metadata:
            state.final_result = {"failure_metadata": metadata}
        state.updated_at = datetime.now(timezone.utc)
        self._notify_state_change(state)
