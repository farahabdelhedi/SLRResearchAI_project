from datetime import datetime, timezone

from slrresearch.core.orchestration.contracts import (
    HumanApprovalStatus,
    OrchestrationStep,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState
from slrresearch.core.orchestration.workers.base import (
    BaseWorker,
    notify_worker_progress,
)
from slrresearch.schemas.download_eligibility import (
    DownloadEligibilityResult,
)


class ResearchQuestionsWorker(BaseWorker):
    step = OrchestrationStep.RESEARCH_QUESTIONS

    def __init__(self, agent, workflow):
        self.agent = agent
        self.workflow = workflow

    def _execute(self, state: SLRState):
        outcome = self.agent.run(
            topic=state.topic,
            objective=state.objective,
            context=state.context,
        )
        if outcome.status in {"accepted", "repaired"}:
            review = self.workflow.start_review(outcome)
            result = {
                "outcome": outcome,
                "review": {
                    "original_questions": review.original_questions,
                    "questions": review.questions,
                    "status": review.status,
                    "rejection_reason": review.rejection_reason,
                },
            }
            return (
                WorkerExecutionStatus.WAITING_FOR_HUMAN,
                result,
                "Questions generated and validated; human approval is pending.",
                {"human_approval": HumanApprovalStatus.PENDING.value},
            )
        return (
            WorkerExecutionStatus.FAILURE,
            outcome,
            outcome.error or "Automatic question validation failed.",
            {
                "error_type": "output_validation",
                "failure_category": "output_validation",
                "output_validation_issue": {
                    "step": self.step.value,
                    "schema_name": "ResearchQuestionFormat",
                    "message": (
                        outcome.error
                        or "The Research Questions did not pass validation."
                    ),
                    "raw_output_preview": outcome.text[:4000],
                    "repair_attempts": outcome.repair_attempts,
                },
            },
        )


class QueryConstructionWorker(BaseWorker):
    step = OrchestrationStep.QUERY_CONSTRUCTION

    def __init__(self, workflow):
        self.workflow = workflow

    def _execute(self, state: SLRState):
        if (
            state.human_question_approval != HumanApprovalStatus.APPROVED
            or not state.approved_questions
        ):
            raise ValueError(
                "Query Construction requires human-approved questions."
            )
        result = self.workflow.run(state.approved_questions)
        return (
            WorkerExecutionStatus.SUCCESS,
            result,
            "Boolean queries were constructed.",
            {"query_count": len(result.queries)},
        )


class CriteriaGenerationWorker(BaseWorker):
    step = OrchestrationStep.SCREENING_CRITERIA

    def __init__(self, agent, workflow):
        self.agent = agent
        self.workflow = workflow

    def _execute(self, state: SLRState):
        if (
            state.human_question_approval != HumanApprovalStatus.APPROVED
            or not state.approved_questions
        ):
            raise ValueError(
                "Criteria generation requires human-approved questions."
            )
        criteria = self.agent.generate(
            objective=state.objective,
            approved_questions=state.approved_questions,
        )
        review = self.workflow.start_review(criteria)
        return (
            WorkerExecutionStatus.WAITING_FOR_HUMAN,
            {
                "criteria": criteria,
                "review": {
                    "criteria": review.criteria,
                    "status": review.status,
                    "rejection_reason": review.rejection_reason,
                },
            },
            "Screening criteria generated; human approval is pending.",
            {"human_approval": HumanApprovalStatus.PENDING.value},
        )


class SearchWorker(BaseWorker):
    step = OrchestrationStep.SEARCH

    def __init__(
        self,
        agent,
        max_steps: int = 5,
        target_papers: int = 10,
    ):
        self.agent = agent
        self.max_steps = max_steps
        self.target_papers = target_papers

    def _execute(self, state: SLRState):
        if state.query_construction is None:
            raise ValueError("Search requires Query Construction results.")
        result = self.agent.run(
            objective=state.objective,
            query_result=state.query_construction,
            max_steps=self.max_steps,
            target_papers=self.target_papers,
        )
        return (
            WorkerExecutionStatus.SUCCESS,
            result,
            "Bibliographic search completed.",
            {
                "paper_count": len(result.papers),
                "trace_count": len(result.trace),
            },
        )


class ScreeningWorker(BaseWorker):
    step = OrchestrationStep.SCREENING

    def __init__(self, agent):
        self.agent = agent

    def _execute(self, state: SLRState):
        if state.search_state is None:
            raise ValueError("Screening requires SearchState.")
        if (
            state.human_criteria_approval != HumanApprovalStatus.APPROVED
            or state.screening_criteria is None
        ):
            raise ValueError(
                "Screening requires human-approved screening criteria."
            )
        result = self.agent.run(
            papers=state.search_state,
            criteria=state.screening_criteria,
        )
        status = (
            WorkerExecutionStatus.WAITING_FOR_HUMAN
            if result.human_review_queue
            else WorkerExecutionStatus.SUCCESS
        )
        return (
            status,
            result,
            (
                "Screening decisions require human review."
                if result.human_review_queue
                else "Screening completed."
            ),
            {
                "selected_count": len(result.selected_papers),
                "human_review_count": len(result.human_review_queue),
            },
        )


class FullTextEligibilityWorker(BaseWorker):
    step = OrchestrationStep.FULL_TEXT_ELIGIBILITY

    def __init__(self, agent):
        self.agent = agent

    def _execute(self, state: SLRState):
        if state.screening_result is None:
            raise ValueError("Full-text eligibility requires screening results.")
        if state.screening_result.human_review_queue:
            return (
                WorkerExecutionStatus.WAITING_FOR_HUMAN,
                state.screening_result,
                "Title/abstract screening still has pending human decisions.",
                {
                    "human_review_count": len(
                        state.screening_result.human_review_queue
                    ),
                },
            )
        if (
            state.human_criteria_approval != HumanApprovalStatus.APPROVED
            or state.screening_criteria is None
        ):
            raise ValueError(
                "Full-text eligibility requires approved criteria."
            )

        def publish_progress(
            partial_result: DownloadEligibilityResult,
        ) -> None:
            state.download_eligibility = partial_result
            state.updated_at = datetime.now(timezone.utc)
            notify_worker_progress(state)

        result = self.agent.run(
            papers=state.screening_result,
            inclusion_criteria=state.screening_criteria.inclusion_criteria,
            exclusion_criteria=state.screening_criteria.exclusion_criteria,
            previous_result=state.download_eligibility,
            progress_callback=publish_progress,
        )
        status = (
            WorkerExecutionStatus.WAITING_FOR_HUMAN
            if result.human_review_queue
            else WorkerExecutionStatus.SUCCESS
        )
        return (
            status,
            result,
            (
                "Full-text eligibility decisions require human review."
                if result.human_review_queue
                else "Full-text eligibility evaluation completed."
            ),
            {
                "included_count": len(result.included_papers),
                "excluded_count": len(result.excluded_papers),
                "human_review_count": len(result.human_review_queue),
            },
        )


class RAGExtractionWorker(BaseWorker):
    step = OrchestrationStep.RAG_EXTRACTION

    def __init__(self, workflow):
        self.workflow = workflow

    def _execute(self, state: SLRState):
        if not state.project_id or not state.project_id.strip():
            raise ValueError("RAG Extraction requires a project_id.")
        if state.download_eligibility is None:
            raise ValueError("RAG Extraction requires full-text eligibility.")
        if state.download_eligibility.human_review_queue:
            return (
                WorkerExecutionStatus.WAITING_FOR_HUMAN,
                state.download_eligibility,
                "Full-text eligibility still has pending human decisions.",
                {
                    "human_review_count": len(
                        state.download_eligibility.human_review_queue
                    ),
                },
            )
        if not state.download_eligibility.included_papers:
            raise ValueError("RAG Extraction requires included full-text papers.")
        if (
            state.human_question_approval != HumanApprovalStatus.APPROVED
            or not state.approved_questions
        ):
            raise ValueError(
                "RAG Extraction requires human-approved questions."
            )
        workflow_project_id = getattr(self.workflow, "project_id", None)
        if (
            workflow_project_id is not None
            and workflow_project_id != state.project_id
        ):
            raise ValueError(
                "The injected ExtractionWorkflow belongs to a different project."
            )
        result = self.workflow.run(
            download_result=state.download_eligibility,
            questions=state.approved_questions,
        )
        return (
            WorkerExecutionStatus.SUCCESS,
            result,
            "RAG extraction completed with source provenance.",
            {
                "processed_papers": len(result.processed_papers),
                "total_chunks": result.total_chunks,
                "question_results": len(result.extraction_result.results),
            },
        )


class WritingWorker(BaseWorker):
    step = OrchestrationStep.WRITING

    def __init__(
        self,
        workflow,
        max_retries: int = 1,
        max_revisions: int = 1,
        max_actions: int = 10,
    ):
        self.workflow = workflow
        self.max_retries = max_retries
        self.max_revisions = max_revisions
        self.max_actions = max_actions

    def _execute(self, state: SLRState):
        if state.extraction_result is None:
            raise ValueError("Writing requires an extraction result.")
        if (
            state.human_question_approval != HumanApprovalStatus.APPROVED
            or not state.approved_questions
        ):
            raise ValueError("Writing requires human-approved questions.")
        result = self.workflow.run(
            extraction_result=state.extraction_result,
            questions=state.approved_questions,
            objective=state.objective,
            max_retries=self.max_retries,
            max_revisions=self.max_revisions,
            max_actions=self.max_actions,
        )
        execution = result.execution_result
        required_question_ids = {
            question.identifier for question in state.approved_questions
        }
        evidence_catalog = self.workflow._build_evidence_catalog(
            extraction_result=state.extraction_result,
            required_question_ids=required_question_ids,
        )
        available_facets = self.workflow._build_available_facets(
            extraction_result=state.extraction_result,
            required_question_ids=required_question_ids,
        )
        return (
            WorkerExecutionStatus.SUCCESS,
            {
                "writing_workflow_result": result,
                "evidence_catalog": evidence_catalog,
                "available_facets_by_question": available_facets,
            },
            "Writing workflow completed." if execution.status == "completed" else (
                f"Writing workflow returned status {execution.status}."
            ),
            {
                "writing_status": execution.status,
                "evidence_count": result.evidence_count,
                "source_paper_count": len(result.source_paper_ids),
            },
        )


class QualityWorker(BaseWorker):
    """Runs one quality evaluation; the Supervisor routes any requested repair."""

    step = OrchestrationStep.QUALITY

    def __init__(self, agent):
        self.agent = agent

    def _execute(self, state: SLRState):
        if state.writing_result is None:
            raise ValueError("Quality requires a completed Writing result.")
        if not state.evidence_catalog:
            raise ValueError("Quality requires the evidence catalog.")
        if not state.approved_questions:
            raise ValueError("Quality requires approved Research Questions.")
        facets = {
            question_id: {facet.id for facet in question_facets}
            for question_id, question_facets
            in state.facets_by_question.items()
        }
        result = self.agent.evaluate(
            report=state.writing_result,
            evidence_catalog=state.evidence_catalog,
            questions=state.approved_questions,
            objective=state.objective,
            project_id=state.project_id,
            available_facets_by_question=facets,
        )
        return (
            WorkerExecutionStatus.SUCCESS,
            result,
            f"Quality evaluation completed with verdict {result.verdict}.",
            {
                "verdict": result.verdict,
                "quality_score": result.quality_score,
                "repair_target": result.repair_target,
            },
        )
