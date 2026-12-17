from types import SimpleNamespace

import pytest

from slrresearch.core.adaptive_rag.contracts import EvidenceFacet
from slrresearch.core.orchestration.contracts import (
    HumanApprovalStatus,
    OrchestrationStep,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState
from slrresearch.core.orchestration.worker_registry import (
    WorkerNotRegisteredError,
    WorkerRegistry,
    build_worker_registry,
)
from slrresearch.core.orchestration.workers import (
    BaseWorker,
    CriteriaGenerationWorker,
    FullTextEligibilityWorker,
    QueryConstructionWorker,
    QualityWorker,
    RAGExtractionWorker,
    ResearchQuestionsWorker,
    ScreeningWorker,
    SearchWorker,
    WritingWorker,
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
    ScreeningCriteria,
    ScreeningResult,
)
from slrresearch.schemas.writing_plan import (
    WritingExecutionResult,
    WritingPlanCandidate,
    WritingPlanMetrics,
    WritingPlanStep,
)
from slrresearch.services.structured_output import (
    StructuredOutputValidationError,
    invoke_structured_output,
)


def question() -> ResearchQuestion:
    return ResearchQuestion(
        identifier="RQ1",
        question="How does AI improve literature screening?",
    )


def outcome() -> WorkflowOutcome:
    questions = [question()]
    return WorkflowOutcome(
        status="accepted",
        text="RQ1. How does AI improve literature screening?",
        questions=questions,
    )


def make_state(step: OrchestrationStep) -> SLRState:
    return SLRState(
        topic="AI-assisted screening",
        objective="Measure screening quality",
        context="Software engineering",
        project_id="PROJECT_01",
        current_step=step,
    )


def paper() -> PaperRecord:
    return PaperRecord(
        id="P1",
        title="AI screening",
        abstract="An empirical study",
        source="openalex",
    )


def approve_questions(state: SLRState) -> None:
    state.approved_questions = [question()]
    state.human_question_approval = HumanApprovalStatus.APPROVED


class FakeWorker(BaseWorker):
    step = OrchestrationStep.SEARCH

    def __init__(self, value=None, error=None):
        self.value = value
        self.error = error

    def _execute(self, state):
        if self.error:
            raise self.error
        return WorkerExecutionStatus.SUCCESS, self.value, "done", {"test": True}


class FakeResearchAgent:
    def __init__(self, result=None):
        self.result = result or outcome()
        self.calls = []

    def run(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class FakeResearchWorkflow:
    def __init__(self):
        self.calls = []

    def start_review(self, value):
        self.calls.append(value)
        return SimpleNamespace(
            original_questions=value.questions,
            questions=value.questions,
            status="pending",
            rejection_reason=None,
        )

    def approve(self, review):
        raise AssertionError("Worker must not approve questions.")


class FakeCriteriaAgent:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class FakeCriteriaWorkflow:
    def __init__(self):
        self.calls = []

    def start_review(self, criteria):
        self.calls.append(criteria)
        return SimpleNamespace(
            criteria=criteria,
            status="pending",
            rejection_reason=None,
        )


class FakeQueryWorkflow:
    def __init__(self, result):
        self.result = result
        self.questions = None

    def run(self, questions):
        self.questions = questions
        return self.result


class FakeSearchAgent:
    def __init__(self, result):
        self.result = result
        self.kwargs = None

    def run(self, **kwargs):
        self.kwargs = kwargs
        return self.result


class FakeScreeningAgent:
    def __init__(self, result):
        self.result = result
        self.kwargs = None

    def run(self, **kwargs):
        self.kwargs = kwargs
        return self.result


class FakeDownloadAgent:
    def __init__(self, result):
        self.result = result
        self.kwargs = None

    def run(self, **kwargs):
        self.kwargs = kwargs
        return self.result


class FakeRAGWorkflow:
    def __init__(self, result):
        self.result = result
        self.kwargs = None

    def run(self, **kwargs):
        self.kwargs = kwargs
        return self.result


class FakeWritingWorkflow:
    def __init__(self, result, catalog=None, facets=None):
        self.result = result
        self.catalog = catalog or [{"question_id": "RQ1", "id": "E1"}]
        self.facets = facets or {"RQ1": {"applications"}}
        self.kwargs = None
        self.required_question_ids = None

    def run(self, **kwargs):
        self.kwargs = kwargs
        return self.result

    def _build_evidence_catalog(self, extraction_result, required_question_ids):
        self.required_question_ids = required_question_ids
        return self.catalog

    def _build_available_facets(self, extraction_result, required_question_ids):
        self.required_question_ids = required_question_ids
        return self.facets


class FakeQualityAgent:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def evaluate(self, **kwargs):
        self.calls.append(kwargs)
        return self.result

    def run_quality_loop(self, **kwargs):
        raise AssertionError("Quality Worker should not own repair loops.")


def make_query_result():
    return QueryConstructionResult(
        technologies=["AI"],
        domain_concepts=["screening"],
        research_tasks=["evaluate"],
        queries={"openalex": "(AI AND screening)"},
    )


def make_criteria():
    return ScreeningCriteria(
        inclusion_criteria=["empirical research"],
        exclusion_criteria=["editorials"],
        inclusion_terms=["empirical"],
        exclusion_terms=["editorial"],
    )


def make_screening_result(review_queue=None):
    selected = [] if review_queue else [paper()]
    return ScreeningResult(
        deduplication=DeduplicationResult(
            unique_papers=[paper()],
            total_input=1,
            total_unique=1,
        ),
        human_review_queue=review_queue or [],
        selected_papers=selected,
    )


def make_writing_result():
    return SimpleNamespace(
        project_id="PROJECT_01",
        execution_result=WritingExecutionResult(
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
        ),
        evidence_count=1,
        source_paper_ids=["P1"],
    )


def make_quality_report():
    return QualityReport(
        project_id="PROJECT_01",
        objective="Measure screening quality",
        writing_status="completed",
        verdict="ACCEPT",
        quality_score=0.9,
        rq_coverage=1.0,
        feedback="Report is grounded.",
    )


def test_base_worker_contract_result_and_json_serialization():
    state = make_state(OrchestrationStep.SEARCH)
    state.retry_counts[OrchestrationStep.SEARCH] = 2
    state.revision_count = 1
    result = FakeWorker(value={"answer": 42}).execute(state)

    assert result.step == OrchestrationStep.SEARCH
    assert result.status == WorkerExecutionStatus.SUCCESS
    assert result.result == {"answer": 42}
    assert result.message == "done"
    assert result.attempt == 3
    assert result.revision == 1
    assert result.metadata["test"] is True
    assert result.completed_at is not None
    restored = type(result).model_validate_json(result.model_dump_json())
    assert restored == result


def test_worker_exceptions_are_structured_with_context():
    result = FakeWorker(error=RuntimeError("dependency failed")).execute(
        make_state(OrchestrationStep.SEARCH)
    )

    assert result.status == WorkerExecutionStatus.FAILURE
    assert "RuntimeError: dependency failed" in result.error
    assert result.metadata["error_type"].endswith("RuntimeError")
    assert "dependency failed" in result.metadata["traceback"]


def test_worker_preserves_structured_output_validation_context():
    error = StructuredOutputValidationError(
        raw_output="not json",
        schema_name="ScreeningCriteria",
        validation_error="Invalid JSON",
        repair_attempts=1,
    )

    result = FakeWorker(error=error).execute(
        make_state(OrchestrationStep.SEARCH)
    )

    assert result.status == WorkerExecutionStatus.FAILURE
    assert result.metadata["failure_category"] == "output_validation"
    issue = result.metadata["output_validation_issue"]
    assert issue["schema_name"] == "ScreeningCriteria"
    assert issue["raw_output_preview"] == "not json"
    assert issue["repair_attempts"] == 1


def test_common_output_repair_runs_only_on_final_worker_attempt():
    class SequenceModel:
        def __init__(self):
            self.responses = iter([
                "Not JSON",
                "Still not JSON",
                """
                {
                  "inclusion_criteria": ["Studies analyze systematic reviews."],
                  "exclusion_criteria": ["Studies are unrelated to the objective."]
                }
                """,
            ])
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            return SimpleNamespace(content=next(self.responses))

    class StructuredOutputWorker(BaseWorker):
        step = OrchestrationStep.SCREENING_CRITERIA

        def __init__(self, model):
            self.model = model

        def _execute(self, state):
            criteria = invoke_structured_output(
                model=self.model,
                messages="Generate criteria.",
                output_schema=ScreeningCriteria,
            )
            return (
                WorkerExecutionStatus.SUCCESS,
                criteria,
                "Criteria generated.",
                {},
            )

    state = make_state(OrchestrationStep.SCREENING_CRITERIA)
    state.max_retries = 2
    model = SequenceModel()
    worker = StructuredOutputWorker(model)

    first_attempt = worker.execute(state)
    assert first_attempt.status == WorkerExecutionStatus.FAILURE
    assert first_attempt.metadata["output_validation_issue"][
        "repair_attempts"
    ] == 0
    assert model.calls == 1

    state.retry_counts[OrchestrationStep.SCREENING_CRITERIA] = 2
    final_attempt = worker.execute(state)

    assert final_attempt.status == WorkerExecutionStatus.SUCCESS
    assert final_attempt.result.inclusion_criteria == [
        "Studies analyze systematic reviews."
    ]
    assert model.calls == 3


def test_registry_registration_lookup_duplicates_and_missing_workers():
    worker = FakeWorker()
    registry = build_worker_registry([worker])

    assert registry.has_worker(OrchestrationStep.SEARCH)
    assert registry.get(OrchestrationStep.SEARCH) is worker
    with pytest.raises(ValueError, match="already registered"):
        registry.register(FakeWorker())
    with pytest.raises(WorkerNotRegisteredError, match="No Worker"):
        registry.get(OrchestrationStep.WRITING)
    with pytest.raises(ValueError, match="control step"):
        registry.register(
            type(
                "FinishWorker",
                (),
                {
                    "step": OrchestrationStep.FINISH,
                    "execute": lambda self, state: None,
                },
            )()
        )


def test_registry_instances_are_independent():
    first = WorkerRegistry()
    second = WorkerRegistry()
    first.register(FakeWorker())

    assert first.has_worker(OrchestrationStep.SEARCH)
    assert not second.has_worker(OrchestrationStep.SEARCH)


def test_research_questions_worker_starts_review_without_approval():
    state = make_state(OrchestrationStep.RESEARCH_QUESTIONS)
    agent = FakeResearchAgent()
    workflow = FakeResearchWorkflow()

    result = ResearchQuestionsWorker(agent, workflow).execute(state)

    assert agent.calls == [{
        "topic": state.topic,
        "objective": state.objective,
        "context": state.context,
    }]
    assert workflow.calls == [agent.result]
    assert result.status == WorkerExecutionStatus.WAITING_FOR_HUMAN
    assert result.result["review"]["status"] == "pending"
    assert state.human_question_approval == HumanApprovalStatus.PENDING


def test_research_questions_worker_returns_invalid_output_for_retry():
    invalid = WorkflowOutcome(
        status="human_required",
        text="Questions need review",
        questions=[],
        error="Could not auto-repair",
        repair_attempts=1,
    )
    workflow = FakeResearchWorkflow()
    result = ResearchQuestionsWorker(
        FakeResearchAgent(invalid),
        workflow,
    ).execute(make_state(OrchestrationStep.RESEARCH_QUESTIONS))

    assert result.status == WorkerExecutionStatus.FAILURE
    assert result.result is invalid
    assert result.metadata["failure_category"] == "output_validation"
    assert workflow.calls == []


def test_query_worker_requires_and_passes_approved_questions():
    state = make_state(OrchestrationStep.QUERY_CONSTRUCTION)
    approve_questions(state)
    query = make_query_result()
    workflow = FakeQueryWorkflow(query)

    result = QueryConstructionWorker(workflow).execute(state)

    assert result.result is query
    assert workflow.questions == state.approved_questions
    assert result.status == WorkerExecutionStatus.SUCCESS
    restored = type(result).model_validate_json(result.model_dump_json())
    assert restored.result == query.model_dump(mode="json")
    assert restored.step == result.step
    assert restored.message == result.message

    pending = make_state(OrchestrationStep.QUERY_CONSTRUCTION)
    blocked = QueryConstructionWorker(workflow).execute(pending)
    assert blocked.status == WorkerExecutionStatus.FAILURE


def test_criteria_worker_generates_pending_review_only():
    state = make_state(OrchestrationStep.SCREENING_CRITERIA)
    approve_questions(state)
    agent = FakeCriteriaAgent(make_criteria())
    workflow = FakeCriteriaWorkflow()

    result = CriteriaGenerationWorker(agent, workflow).execute(state)

    assert agent.calls == [{
        "objective": state.objective,
        "approved_questions": state.approved_questions,
    }]
    assert workflow.calls == [agent.result]
    assert result.status == WorkerExecutionStatus.WAITING_FOR_HUMAN
    assert result.result["review"]["status"] == "pending"
    assert result.metadata["human_approval"] == "pending"


def test_search_worker_passes_query_objective_and_params():
    state = make_state(OrchestrationStep.SEARCH)
    state.query_construction = make_query_result()
    search = SearchState(
        objective=state.objective,
        queries=state.query_construction.queries,
        papers=[paper()],
    )
    agent = FakeSearchAgent(search)

    result = SearchWorker(agent, max_steps=7, target_papers=14).execute(state)

    assert agent.kwargs == {
        "objective": state.objective,
        "query_result": state.query_construction,
        "max_steps": 7,
        "target_papers": 14,
    }
    assert result.result is search


def test_screening_worker_stops_at_human_review_queue():
    state = make_state(OrchestrationStep.SCREENING)
    state.search_state = SearchState(
        objective=state.objective,
        queries={"q": "query"},
        papers=[paper()],
    )
    state.screening_criteria = make_criteria()
    state.human_criteria_approval = HumanApprovalStatus.APPROVED
    result_value = make_screening_result(["P1"])
    agent = FakeScreeningAgent(result_value)

    result = ScreeningWorker(agent).execute(state)

    assert agent.kwargs["papers"] is state.search_state
    assert result.status == WorkerExecutionStatus.WAITING_FOR_HUMAN
    assert result.result is result_value


def test_full_text_worker_respects_pending_screening_and_download_review():
    state = make_state(OrchestrationStep.FULL_TEXT_ELIGIBILITY)
    state.screening_result = make_screening_result(["P1"])
    agent = FakeDownloadAgent(None)

    pending_screening = FullTextEligibilityWorker(agent).execute(state)
    assert pending_screening.status == WorkerExecutionStatus.WAITING_FOR_HUMAN
    assert agent.kwargs is None

    state.screening_result = make_screening_result()
    state.screening_criteria = make_criteria()
    state.human_criteria_approval = HumanApprovalStatus.APPROVED
    download = DownloadEligibilityResult(
        papers=[],
        included_papers=[],
        human_review_queue=["P1"],
    )
    agent.result = download
    pending_download = FullTextEligibilityWorker(agent).execute(state)
    assert pending_download.status == WorkerExecutionStatus.WAITING_FOR_HUMAN
    assert pending_download.result is download


def test_full_text_worker_passes_approved_criteria():
    state = make_state(OrchestrationStep.FULL_TEXT_ELIGIBILITY)
    state.screening_result = make_screening_result()
    state.screening_criteria = make_criteria()
    state.human_criteria_approval = HumanApprovalStatus.APPROVED
    download = DownloadEligibilityResult(
        included_papers=[paper()],
    )
    agent = FakeDownloadAgent(download)

    result = FullTextEligibilityWorker(agent).execute(state)

    assert agent.kwargs["papers"] is state.screening_result
    assert (
        agent.kwargs["inclusion_criteria"]
        == state.screening_criteria.inclusion_criteria
    )
    assert (
        agent.kwargs["exclusion_criteria"]
        == state.screening_criteria.exclusion_criteria
    )
    assert agent.kwargs["previous_result"] is None
    assert callable(agent.kwargs["progress_callback"])
    assert result.result is download
    assert result.status == WorkerExecutionStatus.SUCCESS


def test_full_text_worker_persists_partial_progress_through_callback():
    state = make_state(OrchestrationStep.FULL_TEXT_ELIGIBILITY)
    state.screening_result = make_screening_result()
    state.screening_criteria = make_criteria()
    state.human_criteria_approval = HumanApprovalStatus.APPROVED
    partial_result = DownloadEligibilityResult(
        total_papers=1,
        current_paper_id="P1",
    )

    class ProgressAgent:
        def run(self, **kwargs):
            kwargs["progress_callback"](partial_result)
            return DownloadEligibilityResult(included_papers=[paper()])

    persisted = []
    result = FullTextEligibilityWorker(ProgressAgent()).execute(
        state,
        progress_callback=persisted.append,
    )

    assert state.download_eligibility is partial_result
    assert persisted == [state]
    assert result.status == WorkerExecutionStatus.SUCCESS


def test_rag_worker_injects_workflow_and_preserves_full_result():
    state = make_state(OrchestrationStep.RAG_EXTRACTION)
    approve_questions(state)
    state.download_eligibility = DownloadEligibilityResult(
        included_papers=[paper()],
    )
    rag_result = SimpleNamespace(
        project_id="PROJECT_01",
        processed_papers=["P1"],
        total_chunks=2,
        facets_by_question={"RQ1": [EvidenceFacet(
            id="applications",
            label="Applications",
            keywords=["application"],
            query_hint="applications",
        )]},
        extraction_result=SimpleNamespace(
            results=[SimpleNamespace(
                question_id="RQ1",
                retrieved_chunks=[
                    SimpleNamespace(
                        chunk=SimpleNamespace(
                            paper_id="P1", chunk_id="C1", page=2,
                            text="Evidence",
                        ),
                        provenance=[{"retriever": "semantic"}],
                    )
                ],
            )]
        ),
    )
    workflow = FakeRAGWorkflow(rag_result)

    result = RAGExtractionWorker(workflow).execute(state)

    assert workflow.kwargs["download_result"] is state.download_eligibility
    assert workflow.kwargs["questions"] == state.approved_questions
    assert result.result is rag_result
    assert result.metadata["total_chunks"] == 2
    assert result.result.extraction_result.results[0].retrieved_chunks[0].chunk.chunk_id == "C1"


def test_rag_worker_does_not_run_if_human_review_is_pending():
    state = make_state(OrchestrationStep.RAG_EXTRACTION)
    state.download_eligibility = DownloadEligibilityResult(
        included_papers=[paper()],
        human_review_queue=["P1"],
    )
    workflow = FakeRAGWorkflow(None)

    result = RAGExtractionWorker(workflow).execute(state)

    assert result.status == WorkerExecutionStatus.WAITING_FOR_HUMAN
    assert workflow.kwargs is None


def test_writing_worker_passes_all_inputs_and_preserves_evidence():
    state = make_state(OrchestrationStep.WRITING)
    approve_questions(state)
    state.extraction_result = object()
    value = make_writing_result()
    workflow = FakeWritingWorkflow(value)

    result = WritingWorker(
        workflow,
        max_retries=2,
        max_revisions=3,
        max_actions=11,
    ).execute(state)

    assert workflow.kwargs == {
        "extraction_result": state.extraction_result,
        "questions": state.approved_questions,
        "objective": state.objective,
        "max_retries": 2,
        "max_revisions": 3,
        "max_actions": 11,
    }
    assert result.result["writing_workflow_result"] is value
    assert result.result["evidence_catalog"] == [
        {"question_id": "RQ1", "id": "E1"}
    ]
    assert workflow.required_question_ids == {"RQ1"}


def test_quality_worker_uses_evaluate_not_repair_loop():
    state = make_state(OrchestrationStep.QUALITY)
    approve_questions(state)
    state.writing_result = make_writing_result().execution_result
    state.evidence_catalog = [{"question_id": "RQ1", "id": "E1"}]
    state.facets_by_question = {
        "RQ1": [
            EvidenceFacet(
                id="applications",
                label="Applications",
                keywords=["application"],
                query_hint="applications",
            )
        ]
    }
    report = make_quality_report()
    agent = FakeQualityAgent(report)

    result = QualityWorker(agent).execute(state)

    assert len(agent.calls) == 1
    assert agent.calls[0]["report"] is state.writing_result
    assert agent.calls[0]["evidence_catalog"] == state.evidence_catalog
    assert agent.calls[0]["questions"] == state.approved_questions
    assert agent.calls[0]["available_facets_by_question"] == {
        "RQ1": {"applications"}
    }
    assert result.result is report


def test_workers_do_not_share_mutable_result_state_between_sessions():
    first_state = make_state(OrchestrationStep.SEARCH)
    second_state = make_state(OrchestrationStep.SEARCH)
    first_state.query_construction = make_query_result()
    second_state.query_construction = make_query_result()
    first_search = SearchState(
        objective=first_state.objective,
        queries=first_state.query_construction.queries,
        papers=[paper()],
    )
    second_search = SearchState(
        objective=second_state.objective,
        queries=second_state.query_construction.queries,
        papers=[],
    )

    first = SearchWorker(FakeSearchAgent(first_search)).execute(first_state)
    second = SearchWorker(FakeSearchAgent(second_search)).execute(second_state)

    assert first.result.papers
    assert not second.result.papers
    assert first.result is not second.result
