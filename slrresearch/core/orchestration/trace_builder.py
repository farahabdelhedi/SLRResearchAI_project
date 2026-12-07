from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from slrresearch.core.orchestration.contracts import (
    OrchestrationStep,
    SupervisorDecisionType,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState


STEP_WORKER_NAMES: dict[OrchestrationStep, str] = {
    OrchestrationStep.RESEARCH_QUESTIONS: "ResearchQuestionsWorker",
    OrchestrationStep.QUERY_CONSTRUCTION: "QueryConstructionWorker",
    OrchestrationStep.SCREENING_CRITERIA: "CriteriaGenerationWorker",
    OrchestrationStep.SEARCH: "SearchWorker",
    OrchestrationStep.SCREENING: "ScreeningWorker",
    OrchestrationStep.FULL_TEXT_ELIGIBILITY: "FullTextEligibilityWorker",
    OrchestrationStep.RAG_EXTRACTION: "RAGExtractionWorker",
    OrchestrationStep.WRITING: "WritingWorker",
    OrchestrationStep.QUALITY: "QualityWorker",
}


class TraceTimelineEvent(BaseModel):
    """Événement chronologique réel extrait de SLRState sans données inventées."""

    id: str
    category: Literal["orchestrator", "agent", "human", "error"]
    event_type: str
    step: str | None = None
    actor: str
    title: str
    summary: str = ""
    timestamp: datetime | None = None
    duration_seconds: float | None = None
    attempt: int | None = None
    revision: int | None = None
    is_error: bool = False
    is_retry_or_repair: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


def _read_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def build_execution_trace(state: SLRState) -> list[TraceTimelineEvent]:
    """Construit la timeline chronologique à partir des traces réelles de SLRState."""

    sortable_events: list[tuple[float, int, TraceTimelineEvent]] = []
    sequence = 0

    def add_event(
        sort_dt: datetime | None,
        event: TraceTimelineEvent,
    ) -> None:
        nonlocal sequence
        sequence += 1
        sort_ts = sort_dt.timestamp() if sort_dt is not None else 0.0
        sortable_events.append((sort_ts, sequence, event))

    last_step_timestamp: dict[str, datetime] = {}

    for index, result in enumerate(state.execution_history):
        step_value = result.step.value
        worker_name = STEP_WORKER_NAMES.get(result.step, step_value)
        duration = result.metadata.get("duration_seconds")
        if not isinstance(duration, (int, float)) and result.completed_at is not None:
            duration = (result.completed_at - result.started_at).total_seconds()

        event_dt = result.completed_at or result.started_at
        last_step_timestamp[step_value] = event_dt
        is_error = result.status == WorkerExecutionStatus.FAILURE
        is_retry_or_repair = result.attempt > 1 or result.revision > 0

        add_event(
            event_dt,
            TraceTimelineEvent(
                id=f"worker-{index}-{step_value}",
                category="agent",
                event_type=f"worker_{result.status.value}",
                step=step_value,
                actor=worker_name,
                title=f"{worker_name} ({result.status.value})",
                summary=result.error or result.message or "",
                timestamp=event_dt,
                duration_seconds=float(duration) if isinstance(duration, (int, float)) else None,
                attempt=result.attempt,
                revision=result.revision,
                is_error=is_error,
                is_retry_or_repair=is_retry_or_repair,
                details={
                    "status": result.status.value,
                    "message": result.message,
                    "error": result.error,
                    "metadata": result.metadata,
                    "started_at": result.started_at.isoformat(),
                    "completed_at": (
                        result.completed_at.isoformat()
                        if result.completed_at is not None
                        else None
                    ),
                },
            ),
        )

    for index, decision in enumerate(state.supervisor_decisions):
        step_value = decision.current_step.value if decision.current_step else None
        next_value = decision.next_step.value if decision.next_step else None
        is_error = decision.decision_type == SupervisorDecisionType.FAIL
        is_retry_or_repair = decision.decision_type in {
            SupervisorDecisionType.RETRY,
            SupervisorDecisionType.REPAIR,
        }
        target_label = f" → {next_value}" if next_value else ""

        add_event(
            decision.created_at,
            TraceTimelineEvent(
                id=f"decision-{index}-{decision.decision_type.value}",
                category="orchestrator",
                event_type=f"supervisor_{decision.decision_type.value}",
                step=step_value,
                actor="Supervisor",
                title=f"Supervisor: {decision.decision_type.value}{target_label}",
                summary=decision.reason,
                timestamp=decision.created_at,
                attempt=decision.retry_count + 1 if decision.retry_count else None,
                revision=decision.revision_count if decision.revision_count else None,
                is_error=is_error,
                is_retry_or_repair=is_retry_or_repair,
                details={
                    "decision_type": decision.decision_type.value,
                    "current_step": step_value,
                    "next_step": next_value,
                    "reason": decision.reason,
                    "preconditions": decision.preconditions,
                    "retry_count": decision.retry_count,
                    "revision_count": decision.revision_count,
                    "optional_state_updates": decision.optional_state_updates,
                },
            ),
        )

    for index, revision in enumerate(state.revision_history):
        add_event(
            revision.created_at,
            TraceTimelineEvent(
                id=f"revision-{index}-{revision.step}",
                category="orchestrator",
                event_type="revision_scheduled",
                step=revision.step,
                actor="Orchestrator",
                title=f"Revision #{revision.revision} → {revision.target or revision.step}",
                summary=revision.reason,
                timestamp=revision.created_at,
                revision=revision.revision,
                is_retry_or_repair=True,
                details=revision.model_dump(mode="json"),
            ),
        )

    for index, review in enumerate(state.human_review_history):
        subject = f" ({review.subject_id})" if review.subject_id else ""
        add_event(
            review.created_at,
            TraceTimelineEvent(
                id=f"human-{index}-{review.step.value}",
                category="human",
                event_type=f"human_{review.decision}",
                step=review.step.value,
                actor="Researcher",
                title=f"Human decision: {review.decision}{subject}",
                summary=review.reason or f"Decision recorded for {review.step.value}.",
                timestamp=review.created_at,
                is_error=review.decision == "rejected",
                details=review.model_dump(mode="json"),
            ),
        )

    for index, error in enumerate(state.errors):
        add_event(
            error.created_at,
            TraceTimelineEvent(
                id=f"error-{index}-{error.step.value}",
                category="error",
                event_type=error.error_type,
                step=error.step.value,
                actor="Orchestrator",
                title=f"Error on {error.step.value} ({error.error_type})",
                summary=error.message,
                timestamp=error.created_at,
                attempt=error.attempt,
                is_error=True,
                details=error.model_dump(mode="json"),
            ),
        )

    # Sub-agent internal traces (anchored to the worker timestamp for chronological placement;
    # timestamp field stays None because these sub-events do not carry wall-clock timestamps).
    if state.search_state is not None and state.search_state.trace:
        anchor = last_step_timestamp.get(OrchestrationStep.SEARCH.value, state.updated_at)
        for index, trace_item in enumerate(state.search_state.trace):
            action = trace_item.action
            obs = trace_item.observation
            action_name = action.get("action", "action")
            tool = action.get("tool") or obs.tool
            add_event(
                anchor,
                TraceTimelineEvent(
                    id=f"search-trace-{index}",
                    category="agent",
                    event_type=f"search_react_{action_name}",
                    step=OrchestrationStep.SEARCH.value,
                    actor="SearchExecutionAgent",
                    title=f"ReAct Step {trace_item.step}: {action_name}" + (f" [{tool}]" if tool else ""),
                    summary=(
                        f"Status: {obs.status}, papers: {obs.count}"
                        + (f" — {obs.error}" if obs.error else "")
                    ),
                    timestamp=None,
                    duration_seconds=obs.latency_seconds or None,
                    is_error=obs.status not in {"success", "empty"},
                    details={
                        "step": trace_item.step,
                        "action": action,
                        "observation": {
                            "tool": obs.tool,
                            "status": obs.status,
                            "count": obs.count,
                            "latency_seconds": obs.latency_seconds,
                            "error": obs.error,
                        },
                    },
                ),
            )

    if state.extraction_result is not None:
        anchor = last_step_timestamp.get(OrchestrationStep.RAG_EXTRACTION.value, state.updated_at)
        inner_extraction = _read_attr_or_key(state.extraction_result, "extraction_result")
        question_results = _read_attr_or_key(inner_extraction, "results", []) or []
        for q_index, q_res in enumerate(question_results):
            q_id = _read_attr_or_key(q_res, "question_id", f"Q{q_index + 1}")
            trace_list = _read_attr_or_key(q_res, "trace", []) or []
            for t_index, trace_item in enumerate(trace_list):
                action_name = _read_attr_or_key(trace_item, "action", "retrieve")
                tool = _read_attr_or_key(trace_item, "tool")
                iteration = _read_attr_or_key(trace_item, "iteration")
                found = _read_attr_or_key(trace_item, "found", 0)
                reason = _read_attr_or_key(trace_item, "reason", "")
                query = _read_attr_or_key(trace_item, "query", "")
                covered = _read_attr_or_key(trace_item, "covered_facets", [])
                missing = _read_attr_or_key(trace_item, "missing_facets", [])
                add_event(
                    anchor,
                    TraceTimelineEvent(
                        id=f"rag-trace-{q_index}-{t_index}",
                        category="agent",
                        event_type=f"adaptive_rag_{action_name}",
                        step=OrchestrationStep.RAG_EXTRACTION.value,
                        actor="ExtractionAgent",
                        title=f"Adaptive RAG ({q_id} · iter {iteration}): {action_name}"
                        + (f" [{tool}]" if tool else ""),
                        summary=reason or f"Found {found} chunk(s).",
                        timestamp=None,
                        details={
                            "question_id": q_id,
                            "iteration": iteration,
                            "action": action_name,
                            "tool": tool,
                            "query": query,
                            "found": found,
                            "covered_facets": covered,
                            "missing_facets": missing,
                            "reason": reason,
                        },
                    ),
                )

    if state.writing_result is not None and state.writing_result.trace:
        anchor = last_step_timestamp.get(OrchestrationStep.WRITING.value, state.updated_at)
        for index, trace_item in enumerate(state.writing_result.trace):
            add_event(
                anchor,
                TraceTimelineEvent(
                    id=f"writing-trace-{index}",
                    category="agent",
                    event_type=f"writing_{trace_item.decision}",
                    step=OrchestrationStep.WRITING.value,
                    actor="WritingAgent",
                    title=f"Writing {trace_item.step_id}: {trace_item.decision}",
                    summary=trace_item.reason,
                    timestamp=None,
                    attempt=trace_item.attempt,
                    is_retry_or_repair=trace_item.decision in {"retry", "replan"},
                    details=trace_item.model_dump(mode="json"),
                ),
            )

    if state.quality_report is not None and state.quality_report.history:
        anchor = last_step_timestamp.get(OrchestrationStep.QUALITY.value, state.updated_at)
        for index, eval_item in enumerate(state.quality_report.history):
            add_event(
                anchor,
                TraceTimelineEvent(
                    id=f"quality-eval-{index}",
                    category="agent",
                    event_type=f"quality_{eval_item.verdict.lower()}",
                    step=OrchestrationStep.QUALITY.value,
                    actor="QualityAgent",
                    title=f"Quality eval #{eval_item.iteration}: {eval_item.verdict} (score {eval_item.quality_score:.2f})",
                    summary=eval_item.feedback,
                    timestamp=None,
                    is_retry_or_repair=eval_item.verdict == "REVISE",
                    details=eval_item.model_dump(mode="json"),
                ),
            )

    sortable_events.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in sortable_events]
