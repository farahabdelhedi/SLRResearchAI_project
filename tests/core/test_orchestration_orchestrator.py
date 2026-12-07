from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from slrresearch.core.orchestration.contracts import (
    HumanApprovalStatus,
    OrchestrationStep,
    SLRExecutionStatus,
    SupervisorDecision,
    SupervisorDecisionType,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.orchestrator import Orchestrator
from slrresearch.core.orchestration.state import SLRState
from slrresearch.core.orchestration.supervisor import Supervisor
from slrresearch.core.orchestration.worker_registry import WorkerRegistry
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
    ScreeningCriteria,
    ScreeningResult,
)
from slrresearch.schemas.writing_plan import (
    WritingExecutionResult,
    WritingPlanCandidate,
    WritingPlanMetrics,
    WritingPlanStep,
)


def make_state(step=OrchestrationStep.RESEARCH_QUESTIONS) -> SLRState:
    return SLRState(
        topic="AI-assisted screening",
        objective="Measure screening quality",
        context="Systematic review",
        project_id="PROJECT_01",
        current_step=step,
    )


def make_questions():
    return [
        ResearchQuestion(
            identifier="RQ1",
            question="How does AI improve literature screening?",
        )
    ]


def make_outcome():
    questions = make_questions()
    return WorkflowOutcome(
        status="accepted",
        text="RQ1. How does AI improve literature screening?",
        questions=questions,
    )


def make_query_result():
    return QueryConstructionResult(
        technologies=["AI"],
        domain_concepts=["screening"],
        research_tasks=["evaluate"],
        queries={"openalex": "(AI AND screening)"},
    )


def make_search_state():
    return SearchState(
        objective="Measure screening quality",
        queries={"openalex": "(AI AND screening)"},
        papers=[
            PaperRecord(
                id="P1",
                title="AI screening",
                abstract="An empirical study",
                source="openalex",
            )
        ],
    )


def make_writing_result():
    return WritingExecutionResult(
        status="completed",
        plan=WritingPlanCandidate(
            objective="Measure screening quality",
            steps=[
                WritingPlanStep(
                    id="S1",
                    question_ids=["RQ1"],
                    objective="Synthesize evidence",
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


def make_quality_report(verdict="ACCEPT", repair_target=None):
    return QualityReport(
        project_id="PROJECT_01",
        objective="Measure screening quality",
        writing_status="completed",
        verdict=verdict,
        quality_score=0.9,
        rq_coverage=1.0,
        feedback="Report checked.",
        repair_target=repair_target,
    )


class ScriptedSupervisor:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.calls = []

    def decide(self, state, last_result=None):
        self.calls.append((state.current_step, last_result))
        if not self.decisions:
            raise AssertionError("Unexpected Supervisor decision request.")
        return self.decisions.pop(0)


class SequenceWorker:
    def __init__(self, step, results):
        self.step = step
        self.results = list(results)
        self.calls = []

    def execute(self, state):
        self.calls.append(state.session_id)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def result(step, status, value=None, error=None, attempt=1):
    return WorkerExecutionResult(
        step=step,
        status=status,
        result=value,
        error=error,
        message=error or status.value,
        attempt=attempt,
        started_at=datetime.now(timezone.utc),
        completed_at=datetime.now(timezone.utc),
    )


def decision(decision_type, current, next_step, reason="test decision", updates=None):
    return SupervisorDecision(
        decision_type=decision_type,
        current_step=current,
        next_step=next_step,
        reason=reason,
        optional_state_updates=updates or {},
    )


def make_registry(*workers):
    registry = WorkerRegistry()
    for worker in workers:
        registry.register(worker)
    return registry


def test_simplified_nominal_flow_records_results_and_decisions():
    state = make_state()
    rq_value = make_outcome()
    query_value = make_query_result()
    search_value = make_search_state()
    rq_worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [result(
            OrchestrationStep.RESEARCH_QUESTIONS,
            WorkerExecutionStatus.SUCCESS,
            rq_value,
        )],
    )
    query_worker = SequenceWorker(
        OrchestrationStep.QUERY_CONSTRUCTION,
        [result(
            OrchestrationStep.QUERY_CONSTRUCTION,
            WorkerExecutionStatus.SUCCESS,
            query_value,
        )],
    )
    search_worker = SequenceWorker(
        OrchestrationStep.SEARCH,
        [result(
            OrchestrationStep.SEARCH,
            WorkerExecutionStatus.SUCCESS,
            search_value,
        )],
    )
    scripted_supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.QUERY_CONSTRUCTION,
        ),
        decision(
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.QUERY_CONSTRUCTION,
            OrchestrationStep.SEARCH,
        ),
        decision(
            SupervisorDecisionType.WAIT_FOR_HUMAN,
            OrchestrationStep.SEARCH,
            OrchestrationStep.WAIT_FOR_HUMAN,
        ),
    ])
    orchestrator = Orchestrator(
        scripted_supervisor,
        make_registry(rq_worker, query_worker, search_worker),
    )

    finished = orchestrator.run(state)

    assert finished.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert finished.research_question_outcome == rq_value
    assert finished.query_construction == query_value
    assert finished.search_state == search_value
    assert len(finished.execution_history) == 3
    assert len(finished.supervisor_decisions) == 3
    assert [call[1].step for call in scripted_supervisor.calls] == [
        OrchestrationStep.RESEARCH_QUESTIONS,
        OrchestrationStep.QUERY_CONSTRUCTION,
        OrchestrationStep.SEARCH,
    ]


def test_resume_after_human_approval_preserves_state_and_continues():
    state = make_state()
    questions = make_questions()
    accepted = WorkflowOutcome(
        status="accepted",
        text="RQ1. How does AI improve literature screening?",
        questions=questions,
    )
    rq_worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [result(
            OrchestrationStep.RESEARCH_QUESTIONS,
            WorkerExecutionStatus.WAITING_FOR_HUMAN,
            {
                "outcome": accepted,
                "review": {"status": "pending", "questions": questions},
            },
        )],
    )
    query_value = make_query_result()
    query_worker = SequenceWorker(
        OrchestrationStep.QUERY_CONSTRUCTION,
        [result(
            OrchestrationStep.QUERY_CONSTRUCTION,
            WorkerExecutionStatus.SUCCESS,
            query_value,
        )],
    )
    criteria = {
        "inclusion_criteria": ["empirical research"],
        "exclusion_criteria": ["editorials"],
        "inclusion_terms": ["empirical"],
        "exclusion_terms": ["editorial"],
    }
    criteria_worker = SequenceWorker(
        OrchestrationStep.SCREENING_CRITERIA,
        [result(
            OrchestrationStep.SCREENING_CRITERIA,
            WorkerExecutionStatus.WAITING_FOR_HUMAN,
            {"criteria": criteria, "review": {"status": "pending"}},
        )],
    )
    registry = make_registry(rq_worker, query_worker, criteria_worker)
    orchestrator = Orchestrator(Supervisor(), registry)

    paused = orchestrator.run(state)
    assert paused.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert paused.human_question_approval == HumanApprovalStatus.PENDING
    assert len(paused.execution_history) == 1

    paused.approved_questions = questions
    paused.human_question_approval = HumanApprovalStatus.APPROVED
    resumed = orchestrator.resume(paused)

    assert resumed.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert resumed.query_construction == query_value
    assert resumed.screening_criteria.inclusion_criteria == [
        "empirical research"
    ]
    assert resumed.human_criteria_approval == HumanApprovalStatus.PENDING
    assert len(resumed.execution_history) == 3
    assert rq_worker.calls == [state.session_id]
    assert query_worker.calls == [state.session_id]
    assert criteria_worker.calls == [state.session_id]


def test_worker_result_is_passed_to_supervisor():
    value = make_outcome()
    worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [result(
            OrchestrationStep.RESEARCH_QUESTIONS,
            WorkerExecutionStatus.SUCCESS,
            value,
        )],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.WAIT_FOR_HUMAN,
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.WAIT_FOR_HUMAN,
        )
    ])
    state = Orchestrator(
        supervisor,
        make_registry(worker),
    ).run(make_state())

    assert supervisor.calls[0][1].result == value
    assert state.supervisor_decisions[0].decision_type == (
        SupervisorDecisionType.WAIT_FOR_HUMAN
    )


def test_retry_runs_only_target_worker_and_tracks_attempts():
    state = make_state()
    state.max_retries = 2
    worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [
            result(
                OrchestrationStep.RESEARCH_QUESTIONS,
                WorkerExecutionStatus.FAILURE,
                error="temporary failure",
            ),
            result(
                OrchestrationStep.RESEARCH_QUESTIONS,
                WorkerExecutionStatus.SUCCESS,
                make_outcome(),
            ),
        ],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.RETRY,
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.RESEARCH_QUESTIONS,
        ),
        decision(
            SupervisorDecisionType.WAIT_FOR_HUMAN,
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.WAIT_FOR_HUMAN,
        ),
    ])

    completed = Orchestrator(
        supervisor,
        make_registry(worker),
    ).run(state)

    assert completed.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert completed.retry_counts[OrchestrationStep.RESEARCH_QUESTIONS] == 1
    assert [attempt.attempt for attempt in completed.execution_attempts] == [1, 2]
    assert len(completed.errors) == 1
    assert completed.error is None


def test_retry_success_waiting_for_approval_clears_active_error_and_resumes():
    state = make_state()
    state.max_retries = 2
    questions = make_questions()
    outcome = make_outcome()
    query_value = make_query_result()
    rq_worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [
            result(
                OrchestrationStep.RESEARCH_QUESTIONS,
                WorkerExecutionStatus.FAILURE,
                error="temporary Ollama CUDA failure",
            ),
            result(
                OrchestrationStep.RESEARCH_QUESTIONS,
                WorkerExecutionStatus.WAITING_FOR_HUMAN,
                outcome,
            ),
        ],
    )
    query_worker = SequenceWorker(
        OrchestrationStep.QUERY_CONSTRUCTION,
        [result(
            OrchestrationStep.QUERY_CONSTRUCTION,
            WorkerExecutionStatus.SUCCESS,
            query_value,
        )],
    )
    criteria_worker = SequenceWorker(
        OrchestrationStep.SCREENING_CRITERIA,
        [result(
            OrchestrationStep.SCREENING_CRITERIA,
            WorkerExecutionStatus.WAITING_FOR_HUMAN,
            {
                "criteria": ScreeningCriteria(
                    inclusion_criteria=["empirical research"],
                    exclusion_criteria=["not relevant"],
                )
            },
        )],
    )
    orchestrator = Orchestrator(
        Supervisor(),
        make_registry(rq_worker, query_worker, criteria_worker),
    )

    waiting_for_questions = orchestrator.run(state)
    assert waiting_for_questions.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert waiting_for_questions.error is None
    assert waiting_for_questions.errors[0].message == (
        "temporary Ollama CUDA failure"
    )
    assert OrchestrationStep.RESEARCH_QUESTIONS not in (
        waiting_for_questions.failed_steps
    )

    waiting_for_questions.approved_questions = questions
    waiting_for_questions.human_question_approval = (
        HumanApprovalStatus.APPROVED
    )
    waiting_for_criteria = orchestrator.resume(waiting_for_questions)

    assert waiting_for_criteria.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert waiting_for_criteria.current_step == (
        OrchestrationStep.SCREENING_CRITERIA
    )
    assert waiting_for_criteria.query_construction == query_value
    assert waiting_for_criteria.error is None
    assert len(waiting_for_criteria.errors) == 1
    assert [attempt.status for attempt in waiting_for_criteria.execution_history] == [
        WorkerExecutionStatus.FAILURE,
        WorkerExecutionStatus.WAITING_FOR_HUMAN,
        WorkerExecutionStatus.SUCCESS,
        WorkerExecutionStatus.WAITING_FOR_HUMAN,
    ]


def test_exhausted_criteria_output_validation_pauses_for_human_recovery():
    state = make_state(OrchestrationStep.SCREENING_CRITERIA)
    state.max_retries = 1
    state.approved_questions = make_questions()
    state.human_question_approval = HumanApprovalStatus.APPROVED
    issue = {
        "step": OrchestrationStep.SCREENING_CRITERIA.value,
        "schema_name": "ScreeningCriteria",
        "message": "The generated criteria output is invalid.",
        "raw_output_preview": "not valid json",
        "repair_attempts": 1,
    }
    worker = SequenceWorker(
        OrchestrationStep.SCREENING_CRITERIA,
        [
            result(
                OrchestrationStep.SCREENING_CRITERIA,
                WorkerExecutionStatus.FAILURE,
                error="invalid structured output",
            ).model_copy(update={
                "metadata": {
                    "failure_category": "output_validation",
                    "output_validation_issue": issue,
                }
            }),
            result(
                OrchestrationStep.SCREENING_CRITERIA,
                WorkerExecutionStatus.FAILURE,
                error="invalid structured output",
            ).model_copy(update={
                "metadata": {
                    "failure_category": "output_validation",
                    "output_validation_issue": issue,
                }
            }),
        ],
    )

    waiting = Orchestrator(
        Supervisor(),
        make_registry(worker),
    ).run(state)

    assert waiting.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert waiting.current_step == OrchestrationStep.SCREENING_CRITERIA
    assert waiting.next_step == OrchestrationStep.WAIT_FOR_HUMAN
    assert waiting.human_criteria_approval == HumanApprovalStatus.PENDING
    assert waiting.output_validation_issue.schema_name == "ScreeningCriteria"
    assert waiting.error is not None
    assert len(waiting.errors) == 2
    assert waiting.supervisor_decisions[-1].decision_type == (
        SupervisorDecisionType.WAIT_FOR_HUMAN
    )


def test_invalid_research_questions_retry_before_human_fallback():
    state = make_state()
    state.max_retries = 2
    invalid_outcome = WorkflowOutcome(
        status="human_required",
        text="Only one invalid question line.",
        questions=[],
        error="Three questions are required.",
        repair_attempts=1,
    )
    issue = {
        "step": OrchestrationStep.RESEARCH_QUESTIONS.value,
        "schema_name": "ResearchQuestionFormat",
        "message": invalid_outcome.error,
        "raw_output_preview": invalid_outcome.text,
        "repair_attempts": invalid_outcome.repair_attempts,
    }
    worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [
            result(
                OrchestrationStep.RESEARCH_QUESTIONS,
                WorkerExecutionStatus.FAILURE,
                value=invalid_outcome,
                error=invalid_outcome.error,
            ).model_copy(update={
                "metadata": {
                    "failure_category": "output_validation",
                    "output_validation_issue": issue,
                }
            })
            for _ in range(state.max_retries + 1)
        ],
    )

    waiting = Orchestrator(
        Supervisor(),
        make_registry(worker),
    ).run(state)

    assert len(worker.calls) == state.max_retries + 1
    assert waiting.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert waiting.research_question_outcome.status == "human_required"
    assert waiting.human_question_approval == HumanApprovalStatus.PENDING
    assert (
        waiting.output_validation_issue.schema_name
        == "ResearchQuestionFormat"
    )
    assert waiting.supervisor_decisions[-1].decision_type == (
        SupervisorDecisionType.WAIT_FOR_HUMAN
    )


def test_retry_budget_and_max_steps_are_enforced():
    state = make_state()
    state.max_retries = 1
    worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [
            result(
                OrchestrationStep.RESEARCH_QUESTIONS,
                WorkerExecutionStatus.FAILURE,
                error="failure one",
            ),
            result(
                OrchestrationStep.RESEARCH_QUESTIONS,
                WorkerExecutionStatus.FAILURE,
                error="failure two",
            ),
        ],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.RETRY,
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.RESEARCH_QUESTIONS,
        ),
        decision(
            SupervisorDecisionType.RETRY,
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.RESEARCH_QUESTIONS,
        ),
    ])

    failed = Orchestrator(supervisor, make_registry(worker)).run(state)
    assert failed.status == SLRExecutionStatus.FAILED
    assert failed.error.error_type == "retry_limit_exceeded"
    assert len(failed.execution_history) == 2

    state = make_state()
    worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [result(
            OrchestrationStep.RESEARCH_QUESTIONS,
            WorkerExecutionStatus.SUCCESS,
            make_outcome(),
        )],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.QUERY_CONSTRUCTION,
        )
    ])
    limited = Orchestrator(
        supervisor,
        make_registry(worker),
        max_steps=1,
    ).run(state)
    assert limited.status == SLRExecutionStatus.FAILED
    assert limited.error.error_type == "max_steps_exceeded"


def test_real_supervisor_retry_limit_failure_is_preserved():
    state = make_state(OrchestrationStep.SEARCH)
    state.max_retries = 1
    state.query_construction = make_query_result()
    worker = SequenceWorker(
        OrchestrationStep.SEARCH,
        [
            RuntimeError("provider unavailable"),
            RuntimeError("provider unavailable again"),
        ],
    )

    failed = Orchestrator(
        Supervisor(),
        make_registry(worker),
    ).run(state)

    assert failed.status == SLRExecutionStatus.FAILED
    assert failed.error.error_type == "retry_limit_exceeded"
    assert "retry limit exceeded" in failed.error.message.casefold()
    assert len(failed.execution_history) == 2


def test_revision_budget_and_unsatisfied_dispatch_precondition_are_enforced():
    state = make_state(OrchestrationStep.QUALITY)
    state.max_revisions = 1
    quality_worker = SequenceWorker(
        OrchestrationStep.QUALITY,
        [result(
            OrchestrationStep.QUALITY,
            WorkerExecutionStatus.SUCCESS,
            make_quality_report("REVISE", "rag"),
        )],
    )
    rag_worker = SequenceWorker(
        OrchestrationStep.RAG_EXTRACTION,
        [result(
            OrchestrationStep.RAG_EXTRACTION,
            WorkerExecutionStatus.SUCCESS,
            SimpleNamespace(
                extraction_result=SimpleNamespace(results=[]),
                facets_by_question={},
            ),
        )],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.REPAIR,
            OrchestrationStep.QUALITY,
            OrchestrationStep.RAG_EXTRACTION,
        ),
        decision(
            SupervisorDecisionType.REPAIR,
            OrchestrationStep.QUALITY,
            OrchestrationStep.RAG_EXTRACTION,
        ),
    ])
    state.revision_count = 1
    failed = Orchestrator(
        supervisor,
        make_registry(quality_worker, rag_worker),
    ).run(state)
    assert failed.status == SLRExecutionStatus.FAILED
    assert failed.error.error_type == "revision_limit_exceeded"
    assert rag_worker.calls == []

    state = make_state()
    worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [result(
            OrchestrationStep.RESEARCH_QUESTIONS,
            WorkerExecutionStatus.SUCCESS,
            make_outcome(),
        )],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.QUERY_CONSTRUCTION,
            updates={},
        ).model_copy(update={
            "preconditions": ["approved_questions: unsatisfied"],
        }),
    ])
    rejected = Orchestrator(
        supervisor,
        make_registry(worker),
    ).run(state)
    assert rejected.status == SLRExecutionStatus.FAILED
    assert rejected.error.error_type == "unsatisfied_precondition"


@pytest.mark.parametrize(
    ("target", "worker_step"),
    [
        ("rag", OrchestrationStep.RAG_EXTRACTION),
        ("writing", OrchestrationStep.WRITING),
    ],
)
def test_repair_dispatch_is_bounded_and_traced(target, worker_step):
    state = make_state(OrchestrationStep.QUALITY)
    state.max_revisions = 1
    quality_worker = SequenceWorker(
        OrchestrationStep.QUALITY,
        [result(
            OrchestrationStep.QUALITY,
            WorkerExecutionStatus.SUCCESS,
            make_quality_report("REVISE", target),
        )],
    )
    if worker_step == OrchestrationStep.RAG_EXTRACTION:
        artifact = SimpleNamespace(
            extraction_result=SimpleNamespace(results=[]),
            facets_by_question={},
        )
    else:
        artifact = {
            "writing_workflow_result": SimpleNamespace(
                execution_result=make_writing_result(),
            ),
            "evidence_catalog": [{"id": "E1", "question_id": "RQ1"}],
        }
    repair_worker = SequenceWorker(
        worker_step,
        [result(worker_step, WorkerExecutionStatus.SUCCESS, artifact)],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.REPAIR,
            OrchestrationStep.QUALITY,
            worker_step,
            reason=f"Repair {target}",
        ),
        decision(
            SupervisorDecisionType.WAIT_FOR_HUMAN,
            worker_step,
            OrchestrationStep.WAIT_FOR_HUMAN,
        ),
    ])

    repaired = Orchestrator(
        supervisor,
        make_registry(quality_worker, repair_worker),
    ).run(state)

    assert repaired.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert repaired.revision_count == 1
    assert repaired.revision_history[0].target == target
    assert repair_worker.calls == [state.session_id]


def test_actual_quality_accept_finishes_and_escalate_waits():
    class QualityResultWorker:
        step = OrchestrationStep.QUALITY

        def __init__(self, report):
            self.report = report

        def execute(self, state):
            return result(
                self.step,
                WorkerExecutionStatus.SUCCESS,
                self.report,
            )

    def quality_state(report):
        state = make_state(OrchestrationStep.QUALITY)
        state.approved_questions = make_questions()
        state.human_question_approval = HumanApprovalStatus.APPROVED
        state.writing_result = make_writing_result()
        state.evidence_catalog = [{"id": "E1", "question_id": "RQ1"}]
        state.download_eligibility = DownloadEligibilityResult(
            included_papers=[
                PaperRecord(
                    id="P1",
                    title="Study",
                    source="openalex",
                )
            ]
        )
        return state

    accepted = Orchestrator(
        Supervisor(),
        make_registry(QualityResultWorker(make_quality_report("ACCEPT"))),
    ).run(quality_state(make_quality_report("ACCEPT")))
    assert accepted.status == SLRExecutionStatus.COMPLETED
    assert accepted.current_step == OrchestrationStep.FINISH
    assert accepted.final_result["verdict"] == "ACCEPT"

    escalated = Orchestrator(
        Supervisor(),
        make_registry(QualityResultWorker(make_quality_report("ESCALATE"))),
    ).run(quality_state(make_quality_report("ESCALATE")))
    assert escalated.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert escalated.next_step == OrchestrationStep.WAIT_FOR_HUMAN


def test_finish_without_quality_accept_is_rejected():
    state = make_state(OrchestrationStep.RESEARCH_QUESTIONS)
    worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [result(
            OrchestrationStep.RESEARCH_QUESTIONS,
            WorkerExecutionStatus.SUCCESS,
            make_outcome(),
        )],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.FINISH,
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.FINISH,
        )
    ])

    failed = Orchestrator(
        supervisor,
        make_registry(worker),
    ).run(state)

    assert failed.status == SLRExecutionStatus.FAILED
    assert failed.error.error_type == "invalid_finish_decision"


@pytest.mark.parametrize(
    ("step", "pending_value", "existing_field"),
    [
        (
            OrchestrationStep.FULL_TEXT_ELIGIBILITY,
            ScreeningResult(
                deduplication=DeduplicationResult(
                    unique_papers=[],
                    total_input=0,
                    total_unique=0,
                ),
                human_review_queue=["P1"],
            ),
            "screening_result",
        ),
        (
            OrchestrationStep.RAG_EXTRACTION,
            DownloadEligibilityResult(
                human_review_queue=["P1"],
            ),
            "download_eligibility",
        ),
    ],
)
def test_human_wait_worker_results_do_not_corrupt_prior_step_fields(
    step,
    pending_value,
    existing_field,
):
    state = make_state(step)
    setattr(state, existing_field, pending_value)
    worker = SequenceWorker(
        step,
        [result(step, WorkerExecutionStatus.WAITING_FOR_HUMAN, pending_value)],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.WAIT_FOR_HUMAN,
            step,
            OrchestrationStep.WAIT_FOR_HUMAN,
        )
    ])

    waiting = Orchestrator(
        supervisor,
        make_registry(worker),
    ).run(state)

    assert waiting.status == SLRExecutionStatus.WAITING_FOR_HUMAN
    assert getattr(waiting, existing_field) is pending_value
    assert waiting.execution_history[0].status == (
        WorkerExecutionStatus.WAITING_FOR_HUMAN
    )


def test_missing_worker_and_unexpected_worker_results_fail_explicitly():
    missing = Orchestrator(Supervisor(), WorkerRegistry()).run(make_state())
    assert missing.status == SLRExecutionStatus.FAILED
    assert missing.error.error_type == "worker_not_registered"

    class InvalidWorker:
        step = OrchestrationStep.RESEARCH_QUESTIONS

        def execute(self, state):
            return {"status": "not-a-worker-status"}

    invalid = Orchestrator(
        ScriptedSupervisor([
            decision(
                SupervisorDecisionType.FAIL,
                OrchestrationStep.RESEARCH_QUESTIONS,
                None,
                reason="invalid worker result",
            )
        ]),
        make_registry(InvalidWorker()),
    ).run(make_state())
    assert invalid.status == SLRExecutionStatus.FAILED
    assert invalid.execution_history[0].status == WorkerExecutionStatus.FAILURE
    assert invalid.execution_history[0].metadata["error_type"].endswith(
        "ValidationError"
    )


def test_missing_worker_on_supervisor_selected_step_fails():
    worker = SequenceWorker(
        OrchestrationStep.RESEARCH_QUESTIONS,
        [result(
            OrchestrationStep.RESEARCH_QUESTIONS,
            WorkerExecutionStatus.SUCCESS,
            make_outcome(),
        )],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.NEXT_STEP,
            OrchestrationStep.RESEARCH_QUESTIONS,
            OrchestrationStep.QUERY_CONSTRUCTION,
        )
    ])

    failed = Orchestrator(
        supervisor,
        make_registry(worker),
    ).run(make_state())

    assert failed.status == SLRExecutionStatus.FAILED
    assert failed.error.error_type == "worker_not_registered"
    assert failed.current_step == OrchestrationStep.QUERY_CONSTRUCTION


def test_unexpected_worker_exception_is_recorded_without_losing_prior_results():
    state = make_state(OrchestrationStep.SEARCH)
    state.query_construction = make_query_result()
    previous_search = make_search_state()
    state.search_state = previous_search
    worker = SequenceWorker(
        OrchestrationStep.SEARCH,
        [RuntimeError("remote search failed")],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.FAIL,
            OrchestrationStep.SEARCH,
            None,
            reason="worker failure",
        )
    ])

    failed = Orchestrator(
        supervisor,
        make_registry(worker),
    ).run(state)

    assert failed.status == SLRExecutionStatus.FAILED
    assert failed.search_state == previous_search
    assert "remote search failed" in failed.errors[0].message
    assert failed.execution_history[0].metadata["traceback"]


def test_previous_results_are_not_overwritten_by_failed_retry():
    state = make_state(OrchestrationStep.SEARCH)
    state.query_construction = make_query_result()
    previous_search = make_search_state()
    state.search_state = previous_search
    worker = SequenceWorker(
        OrchestrationStep.SEARCH,
        [result(
            OrchestrationStep.SEARCH,
            WorkerExecutionStatus.FAILURE,
            error="retry failed",
        )],
    )
    supervisor = ScriptedSupervisor([
        decision(
            SupervisorDecisionType.FAIL,
            OrchestrationStep.SEARCH,
            None,
            reason="non-recoverable",
        )
    ])

    failed = Orchestrator(
        supervisor,
        make_registry(worker),
    ).run(state)

    assert failed.search_state == previous_search


def test_state_serializes_after_multiple_steps_and_sessions_are_isolated():
    def run_session():
        state = make_state()
        rq_worker = SequenceWorker(
            OrchestrationStep.RESEARCH_QUESTIONS,
            [result(
                OrchestrationStep.RESEARCH_QUESTIONS,
                WorkerExecutionStatus.SUCCESS,
                make_outcome(),
            )],
        )
        query_worker = SequenceWorker(
            OrchestrationStep.QUERY_CONSTRUCTION,
            [result(
                OrchestrationStep.QUERY_CONSTRUCTION,
                WorkerExecutionStatus.SUCCESS,
                make_query_result(),
            )],
        )
        supervisor = ScriptedSupervisor([
            decision(
                SupervisorDecisionType.NEXT_STEP,
                OrchestrationStep.RESEARCH_QUESTIONS,
                OrchestrationStep.QUERY_CONSTRUCTION,
            ),
            decision(
                SupervisorDecisionType.WAIT_FOR_HUMAN,
                OrchestrationStep.QUERY_CONSTRUCTION,
                OrchestrationStep.WAIT_FOR_HUMAN,
            ),
        ])
        return Orchestrator(
            supervisor,
            make_registry(rq_worker, query_worker),
        ).run(state)

    first = run_session()
    second = run_session()

    assert first.session_id != second.session_id
    assert first.execution_history is not second.execution_history
    assert first.query_construction == second.query_construction
    restored = SLRState.model_validate_json(first.model_dump_json())
    assert restored.session_id == first.session_id
    assert len(restored.execution_history) == 2
    assert restored.query_construction.queries == {
        "openalex": "(AI AND screening)"
    }


def test_resume_rejects_non_waiting_state():
    with pytest.raises(ValueError, match="waiting for human"):
        Orchestrator(Supervisor(), WorkerRegistry()).resume(make_state())
