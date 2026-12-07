from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from slrresearch.core.adaptive_rag.contracts import EvidenceFacet
from slrresearch.core.react.contracts import SearchState
from slrresearch.schemas.download_eligibility import DownloadEligibilityResult
from slrresearch.schemas.quality import QualityReport
from slrresearch.schemas.query_construction import QueryConstructionResult
from slrresearch.schemas.research_question import (
    ResearchQuestion,
    WorkflowOutcome,
)
from slrresearch.schemas.screening import ScreeningCriteria, ScreeningResult
from slrresearch.schemas.writing_plan import WritingExecutionResult

from slrresearch.core.orchestration.contracts import (
    ExecutionAttempt,
    HumanApprovalStatus,
    HumanReviewRecord,
    OrchestrationError,
    OrchestrationStep,
    OutputValidationIssue,
    RevisionAttempt,
    SLRExecutionStatus,
    SupervisorDecision,
    WorkerExecutionResult,
)


class SLRState(BaseModel):
    session_id: str = Field(
        default_factory=lambda: str(uuid4())
    )
    project_id: str | None = None

    topic: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    context: str = ""

    status: SLRExecutionStatus = SLRExecutionStatus.IN_PROGRESS
    current_step: OrchestrationStep = OrchestrationStep.RESEARCH_QUESTIONS
    next_step: OrchestrationStep | None = None

    research_question_outcome: WorkflowOutcome | None = None
    generated_questions: list[ResearchQuestion] = Field(default_factory=list)
    validated_questions: list[ResearchQuestion] = Field(default_factory=list)
    modified_questions: list[ResearchQuestion] = Field(default_factory=list)
    approved_questions: list[ResearchQuestion] = Field(default_factory=list)
    human_question_approval: HumanApprovalStatus = HumanApprovalStatus.PENDING
    question_rejection_reason: str | None = None

    screening_criteria: ScreeningCriteria | None = None
    human_criteria_approval: HumanApprovalStatus | None = None

    query_construction: QueryConstructionResult | None = None
    search_state: SearchState | None = None
    screening_result: ScreeningResult | None = None
    download_eligibility: DownloadEligibilityResult | None = None

    # Temporary neutral container: importing ExtractionWorkflowResult currently
    # initializes the optional Qdrant dependency. It can be replaced by that
    # existing Pydantic type in the phase that connects the RAG worker.
    extraction_result: Any | None = None
    evidence_catalog: list[dict[str, Any]] = Field(default_factory=list)
    facets_by_question: dict[str, list[EvidenceFacet]] = Field(
        default_factory=dict
    )
    retrieved_chunks: list[Any] = Field(default_factory=list)

    writing_result: WritingExecutionResult | None = None
    quality_report: QualityReport | None = None

    completed_steps: list[OrchestrationStep] = Field(default_factory=list)
    failed_steps: list[OrchestrationStep] = Field(default_factory=list)
    execution_history: list[WorkerExecutionResult] = Field(
        default_factory=list
    )
    supervisor_decisions: list[SupervisorDecision] = Field(
        default_factory=list
    )
    execution_attempts: list[ExecutionAttempt] = Field(
        default_factory=list
    )
    human_review_history: list[HumanReviewRecord] = Field(
        default_factory=list
    )
    revision_history: list[RevisionAttempt] = Field(
        default_factory=list
    )

    retry_counts: dict[OrchestrationStep, int] = Field(default_factory=dict)
    revision_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=3, ge=0)
    max_revisions: int = Field(default=2, ge=0)

    error: OrchestrationError | None = None
    errors: list[OrchestrationError] = Field(default_factory=list)
    output_validation_issue: OutputValidationIssue | None = None
    final_result: dict[str, Any] | None = None

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @model_validator(mode="after")
    def preserve_consistent_status(self):
        if self.status == SLRExecutionStatus.COMPLETED:
            self.current_step = OrchestrationStep.FINISH
            self.next_step = OrchestrationStep.FINISH
        elif self.status == SLRExecutionStatus.FAILED:
            self.next_step = None
        return self
