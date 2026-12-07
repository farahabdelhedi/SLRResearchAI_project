from typing import Iterable

from slrresearch.core.orchestration.contracts import (
    HumanApprovalStatus,
    OrchestrationStep,
    SLRExecutionStatus,
    SupervisorDecision,
    SupervisorDecisionType,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState


def _precondition(name: str, satisfied: bool) -> str:
    return f"{name}: satisfied" if satisfied else f"{name}: unsatisfied"


def _retry_count(state: SLRState, step: OrchestrationStep) -> int:
    return state.retry_counts.get(step, 0)


def _make_decision(
    state: SLRState,
    decision_type: SupervisorDecisionType,
    next_step: OrchestrationStep | None,
    reason: str,
    preconditions: Iterable[str],
    retry_count: int | None = None,
    optional_state_updates: dict | None = None,
) -> SupervisorDecision:
    if retry_count is None:
        retry_count = _retry_count(state, state.current_step)

    return SupervisorDecision(
        decision_type=decision_type,
        current_step=state.current_step,
        next_step=next_step,
        reason=reason,
        preconditions=list(preconditions),
        retry_count=retry_count,
        revision_count=state.revision_count,
        optional_state_updates=optional_state_updates or {},
    )


def _worker_error_decision(
    state: SLRState,
    worker_result: WorkerExecutionResult,
) -> SupervisorDecision | None:
    if worker_result.status != WorkerExecutionStatus.FAILURE:
        return None

    retry_count = max(
        _retry_count(state, worker_result.step),
        worker_result.attempt - 1,
    )
    if retry_count < state.max_retries:
        return _make_decision(
            state,
            SupervisorDecisionType.RETRY,
            worker_result.step,
            f"Worker error on {worker_result.step.value}; retry is allowed.",
            [_precondition("worker_result", False)],
            retry_count=retry_count,
            optional_state_updates={
                "retry_counts": {
                    worker_result.step.value: retry_count + 1,
                },
            },
        )

    if (
        worker_result.step in {
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.SCREENING_CRITERIA,
        }
        and worker_result.metadata.get("failure_category")
        == "output_validation"
    ):
        return _make_decision(
            state,
            SupervisorDecisionType.WAIT_FOR_HUMAN,
            OrchestrationStep.WAIT_FOR_HUMAN,
            (
                "The output remains invalid after Worker retries; "
                "researcher input is required."
            ),
            [_precondition("worker_output_valid", False)],
            retry_count=retry_count,
            optional_state_updates={
                "status": SLRExecutionStatus.WAITING_FOR_HUMAN.value,
            },
        )

    return _make_decision(
        state,
        SupervisorDecisionType.FAIL,
        None,
        "Worker retry limit exceeded.",
        [_precondition("worker_result", False)],
        retry_count=retry_count,
        optional_state_updates={
            "status": SLRExecutionStatus.FAILED.value,
            "error": worker_result.error or "Worker execution failed.",
        },
    )


def _has_approved_questions(state: SLRState) -> bool:
    return (
        state.human_question_approval == HumanApprovalStatus.APPROVED
        and bool(state.approved_questions)
    )


def _search_has_papers(state: SLRState) -> bool:
    return state.search_state is not None and bool(state.search_state.papers)


def _screening_has_papers(state: SLRState) -> bool:
    if state.screening_result is None:
        return False
    if state.screening_result.human_review_queue:
        return False
    return bool(state.screening_result.selected_papers)


def _download_has_included_papers(state: SLRState) -> bool:
    return (
        state.download_eligibility is not None
        and bool(state.download_eligibility.included_papers)
        and not state.download_eligibility.human_review_queue
    )


def _extraction_evidence_is_complete(state: SLRState) -> bool:
    approved_ids = {
        question.identifier for question in state.approved_questions
    }
    if not approved_ids:
        return False

    if state.evidence_catalog:
        covered_ids = {
            evidence["question_id"]
            for evidence in state.evidence_catalog
            if isinstance(evidence, dict) and evidence.get("question_id")
        }
        return approved_ids.issubset(covered_ids)

    if state.extraction_result is None:
        return False

    if isinstance(state.extraction_result, dict):
        extraction = state.extraction_result.get("extraction_result")
        results = extraction.get("results", []) if isinstance(extraction, dict) else []
    else:
        extraction = getattr(state.extraction_result, "extraction_result", None)
        results = getattr(extraction, "results", []) if extraction is not None else []

    covered_ids = set()
    for result in results:
        if isinstance(result, dict):
            question_id = result.get("question_id")
            chunks = result.get("retrieved_chunks", [])
        else:
            question_id = getattr(result, "question_id", None)
            chunks = getattr(result, "retrieved_chunks", [])
        if question_id and chunks:
            covered_ids.add(question_id)

    return approved_ids.issubset(covered_ids)


def _writing_is_complete(state: SLRState) -> bool:
    if state.writing_result is None:
        return False
    return state.writing_result.status == "completed"


def determine_next_decision(
    state: SLRState,
    worker_result: WorkerExecutionResult | None = None,
) -> SupervisorDecision:
    """Return the deterministic next Supervisor decision without executing any worker."""

    if state.status == SLRExecutionStatus.FAILED:
        return _make_decision(
            state,
            SupervisorDecisionType.FAIL,
            None,
            "Execution is already failed.",
            [_precondition("execution_status", False)],
        )

    if worker_result is not None:
        error_decision = _worker_error_decision(state, worker_result)
        if error_decision is not None:
            return error_decision

    if state.error is not None:
        return _make_decision(
            state,
            SupervisorDecisionType.FAIL,
            None,
            f"An orchestration error is recorded: {state.error.message}",
            [_precondition("no_recorded_error", False)],
        )

    if state.status == SLRExecutionStatus.WAITING_FOR_HUMAN:
        return _make_decision(
            state,
            SupervisorDecisionType.WAIT_FOR_HUMAN,
            OrchestrationStep.WAIT_FOR_HUMAN,
            "The execution is waiting for human intervention.",
            [_precondition("human_intervention", False)],
        )

    step = state.current_step

    if step == OrchestrationStep.RESEARCH_QUESTIONS:
        if state.human_question_approval == HumanApprovalStatus.REJECTED:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Research Questions were rejected by the human reviewer.",
                [_precondition("question_approval", False)],
            )

        if state.human_question_approval == HumanApprovalStatus.PENDING:
            if (
                state.research_question_outcome is not None
                and (
                    state.validated_questions
                    or state.generated_questions
                )
            ):
                return _make_decision(
                    state,
                    SupervisorDecisionType.WAIT_FOR_HUMAN,
                    OrchestrationStep.WAIT_FOR_HUMAN,
                    "Research Questions require human approval.",
                    [_precondition("questions_generated", True),
                     _precondition("question_approval", False)],
                    optional_state_updates={
                        "status": SLRExecutionStatus.WAITING_FOR_HUMAN.value,
                    },
                )
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "No three validated Research Questions are available.",
                [_precondition("questions_generated", False)],
            )

        if _has_approved_questions(state):
            return _make_decision(
                state,
                SupervisorDecisionType.NEXT_STEP,
                OrchestrationStep.QUERY_CONSTRUCTION,
                "Approved Research Questions are available.",
                [_precondition("questions_approved", True)],
            )
        return _make_decision(
            state,
            SupervisorDecisionType.FAIL,
            None,
            "Human approval is approved but the approved questions are missing.",
            [_precondition("questions_approved", False)],
        )

    if step == OrchestrationStep.WAIT_FOR_HUMAN:
        if state.human_question_approval == HumanApprovalStatus.APPROVED:
            if _has_approved_questions(state):
                return _make_decision(
                    state,
                    SupervisorDecisionType.NEXT_STEP,
                    OrchestrationStep.QUERY_CONSTRUCTION,
                    "Human approval completed; Query Construction can start.",
                    [_precondition("question_approval", True),
                     _precondition("questions_approved", True)],
                    optional_state_updates={
                        "status": SLRExecutionStatus.IN_PROGRESS.value,
                    },
                )
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Approval was recorded but approved questions are missing.",
                [_precondition("questions_approved", False)],
            )
        if state.human_question_approval == HumanApprovalStatus.REJECTED:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Human reviewer rejected the Research Questions.",
                [_precondition("question_approval", False)],
            )
        return _make_decision(
            state,
            SupervisorDecisionType.WAIT_FOR_HUMAN,
            OrchestrationStep.WAIT_FOR_HUMAN,
            "Human approval is still pending.",
            [_precondition("question_approval", False)],
        )

    if step == OrchestrationStep.QUERY_CONSTRUCTION:
        questions_ready = _has_approved_questions(state)
        queries_ready = (
            state.query_construction is not None
            and bool(state.query_construction.queries)
            and all(bool(query.strip()) for query in state.query_construction.queries.values())
        )
        if not questions_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Query Construction requires approved questions.",
                [_precondition("questions_approved", False)],
            )
        if not queries_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.RETRY,
                OrchestrationStep.QUERY_CONSTRUCTION,
                "No usable Boolean queries are available.",
                [_precondition("questions_approved", True),
                 _precondition("usable_queries", False)],
            )
        return _make_decision(
            state,
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.SCREENING_CRITERIA,
            "Approved questions and usable queries are available.",
            [_precondition("questions_approved", True),
             _precondition("usable_queries", True)],
        )

    if step == OrchestrationStep.SCREENING_CRITERIA:
        questions_ready = _has_approved_questions(state)
        objective_ready = bool(state.objective.strip())
        criteria_ready = (
            state.screening_criteria is not None
            and (
                state.human_criteria_approval is None
                or state.human_criteria_approval == HumanApprovalStatus.APPROVED
            )
        )
        if not questions_ready or not objective_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Screening criteria require approved questions and an objective.",
                [_precondition("questions_approved", questions_ready),
                 _precondition("objective", objective_ready)],
            )
        if state.human_criteria_approval == HumanApprovalStatus.PENDING:
            return _make_decision(
                state,
                SupervisorDecisionType.WAIT_FOR_HUMAN,
                OrchestrationStep.WAIT_FOR_HUMAN,
                "Screening criteria require human approval.",
                [_precondition("screening_criteria", criteria_ready),
                 _precondition("criteria_approval", False)],
                optional_state_updates={
                    "status": SLRExecutionStatus.WAITING_FOR_HUMAN.value,
                },
            )
        if state.human_criteria_approval == HumanApprovalStatus.REJECTED:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Screening criteria were rejected.",
                [_precondition("criteria_approval", False)],
            )
        if not criteria_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "No screening criteria are available.",
                [_precondition("screening_criteria", False)],
            )
        return _make_decision(
            state,
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.SEARCH,
            "Approved screening criteria are available.",
            [_precondition("questions_approved", True),
             _precondition("objective", True),
             _precondition("screening_criteria", True)],
        )

    if step == OrchestrationStep.SEARCH:
        queries_ready = (
            state.query_construction is not None
            and bool(state.query_construction.queries)
            and all(bool(query.strip()) for query in state.query_construction.queries.values())
        )
        if not queries_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Search cannot start because no usable queries are available.",
                [_precondition("usable_queries", False)],
            )
        if not _search_has_papers(state):
            if _retry_count(state, step) < state.max_retries:
                return _make_decision(
                    state,
                    SupervisorDecisionType.RETRY,
                    OrchestrationStep.SEARCH,
                    "Search produced no articles; a bounded retry is possible.",
                    [_precondition("usable_queries", True),
                     _precondition("search_papers", False)],
                )
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Search retry limit exceeded with no articles.",
                [_precondition("usable_queries", True),
                 _precondition("search_papers", False)],
            )
        return _make_decision(
            state,
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.SCREENING,
            "Search returned articles for screening.",
            [_precondition("usable_queries", True),
             _precondition("search_papers", True)],
        )

    if step == OrchestrationStep.SCREENING:
        search_ready = _search_has_papers(state)
        screening_ready = _screening_has_papers(state)
        if not search_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Screening requires search results.",
                [_precondition("search_papers", False)],
            )
        if state.screening_result is not None and state.screening_result.human_review_queue:
            return _make_decision(
                state,
                SupervisorDecisionType.WAIT_FOR_HUMAN,
                OrchestrationStep.WAIT_FOR_HUMAN,
                "Title/abstract screening decisions require human review.",
                [_precondition("search_papers", True),
                 _precondition("screening_human_review", False)],
                optional_state_updates={
                    "status": SLRExecutionStatus.WAITING_FOR_HUMAN.value,
                },
            )
        if not screening_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "No papers were selected by title/abstract screening.",
                [_precondition("search_papers", True),
                 _precondition("selected_papers", False)],
            )
        return _make_decision(
            state,
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.FULL_TEXT_ELIGIBILITY,
            "Screening completed and selected papers are available.",
            [_precondition("search_papers", True),
             _precondition("selected_papers", True)],
        )

    if step == OrchestrationStep.FULL_TEXT_ELIGIBILITY:
        screening_ready = _screening_has_papers(state)
        download_ready = _download_has_included_papers(state)
        if not screening_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Full-text eligibility requires screened articles.",
                [_precondition("selected_papers", False)],
            )
        if state.download_eligibility is not None and state.download_eligibility.human_review_queue:
            return _make_decision(
                state,
                SupervisorDecisionType.WAIT_FOR_HUMAN,
                OrchestrationStep.WAIT_FOR_HUMAN,
                "Full-text eligibility decisions require human intervention.",
                [_precondition("selected_papers", True),
                 _precondition("download_human_review", False)],
                optional_state_updates={
                    "status": SLRExecutionStatus.WAITING_FOR_HUMAN.value,
                },
            )
        if not download_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "No included full-text articles are available.",
                [_precondition("selected_papers", True),
                 _precondition("included_papers", False)],
            )
        return _make_decision(
            state,
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.RAG_EXTRACTION,
            "Eligible full-text articles are available.",
            [_precondition("selected_papers", True),
             _precondition("included_papers", True)],
        )

    if step == OrchestrationStep.RAG_EXTRACTION:
        included_ready = _download_has_included_papers(state)
        evidence_ready = _extraction_evidence_is_complete(state)
        if not included_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "RAG Extraction requires eligible articles.",
                [_precondition("included_papers", False)],
            )
        if not evidence_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.RETRY,
                OrchestrationStep.RAG_EXTRACTION,
                "Evidence is missing for one or more approved Research Questions.",
                [_precondition("included_papers", True),
                 _precondition("evidence_for_all_questions", False)],
            )
        return _make_decision(
            state,
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.WRITING,
            "Evidence is available for every approved Research Question.",
            [_precondition("included_papers", True),
             _precondition("evidence_for_all_questions", True)],
        )

    if step == OrchestrationStep.WRITING:
        evidence_ready = _extraction_evidence_is_complete(state)
        writing_ready = _writing_is_complete(state)
        if not evidence_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Writing requires evidence for every approved Research Question.",
                [_precondition("evidence_for_all_questions", False)],
            )
        if not writing_ready:
            return _make_decision(
                state,
                SupervisorDecisionType.RETRY,
                OrchestrationStep.WRITING,
                "The Writing execution did not complete successfully.",
                [_precondition("evidence_for_all_questions", True),
                 _precondition("writing_completed", False)],
            )
        return _make_decision(
            state,
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.QUALITY,
            "Writing completed and is ready for Quality evaluation.",
            [_precondition("evidence_for_all_questions", True),
             _precondition("writing_completed", True)],
        )

    if step == OrchestrationStep.QUALITY:
        if state.quality_report is None:
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "No Quality report is available.",
                [_precondition("writing_completed", _writing_is_complete(state)),
                 _precondition("quality_report", False)],
            )
        if not _writing_is_complete(state):
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "Quality cannot evaluate an incomplete Writing result.",
                [_precondition("writing_completed", False)],
            )

        report = state.quality_report
        if report.verdict == "ACCEPT":
            if state.revision_count > state.max_revisions:
                return _make_decision(
                    state,
                    SupervisorDecisionType.FAIL,
                    None,
                    "Revision limit exceeded despite an ACCEPT verdict.",
                    [_precondition("revision_limit", False)],
                )
            return _make_decision(
                state,
                SupervisorDecisionType.FINISH,
                OrchestrationStep.FINISH,
                "Quality accepted the final report.",
                [_precondition("writing_completed", True),
                 _precondition("quality_accept", True),
                 _precondition("revision_limit", True)],
                optional_state_updates={
                    "status": SLRExecutionStatus.COMPLETED.value,
                },
            )

        if report.verdict == "REVISE":
            if state.revision_count >= state.max_revisions:
                return _make_decision(
                    state,
                    SupervisorDecisionType.FAIL,
                    None,
                    "Quality revision limit exceeded.",
                    [_precondition("quality_revise", True),
                     _precondition("revision_limit", False)],
                )
            if report.repair_target == "rag":
                return _make_decision(
                    state,
                    SupervisorDecisionType.REPAIR,
                    OrchestrationStep.RAG_EXTRACTION,
                    "Quality requires a RAG evidence repair.",
                    [_precondition("quality_revise", True),
                     _precondition("repair_target_rag", True),
                     _precondition("revision_limit", True)],
                )
            if report.repair_target == "writing":
                return _make_decision(
                    state,
                    SupervisorDecisionType.REPAIR,
                    OrchestrationStep.WRITING,
                    "Quality requires a Writing repair.",
                    [_precondition("quality_revise", True),
                     _precondition("repair_target_writing", True),
                     _precondition("revision_limit", True)],
                )
            return _make_decision(
                state,
                SupervisorDecisionType.FAIL,
                None,
                "REVISE verdict has no valid repair target.",
                [_precondition("quality_revise", True),
                 _precondition("valid_repair_target", False)],
            )

        if report.verdict == "ESCALATE":
            return _make_decision(
                state,
                SupervisorDecisionType.WAIT_FOR_HUMAN,
                OrchestrationStep.WAIT_FOR_HUMAN,
                "Quality requested escalation for human intervention.",
                [_precondition("quality_escalate", True)],
                optional_state_updates={
                    "status": SLRExecutionStatus.WAITING_FOR_HUMAN.value,
                },
            )

        return _make_decision(
            state,
            SupervisorDecisionType.FAIL,
            None,
            "Quality returned an unsupported verdict.",
            [_precondition("quality_verdict", False)],
        )

    return _make_decision(
        state,
        SupervisorDecisionType.FAIL,
        None,
        f"No deterministic transition is defined for {step.value}.",
        [_precondition("supported_current_step", False)],
    )


class TransitionEngine:
    """Deterministic, non-executing transition engine."""

    def determine_decision(
        self,
        state: SLRState,
        worker_result: WorkerExecutionResult | None = None,
    ) -> SupervisorDecision:
        return determine_next_decision(state, worker_result)


evaluate_transition = determine_next_decision
