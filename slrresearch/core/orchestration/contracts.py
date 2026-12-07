from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class OrchestrationStep(str, Enum):
    RESEARCH_QUESTIONS = "research_questions"
    WAIT_FOR_HUMAN = "wait_for_human"
    QUERY_CONSTRUCTION = "query_construction"
    SCREENING_CRITERIA = "screening_criteria"
    SEARCH = "search"
    SCREENING = "screening"
    FULL_TEXT_ELIGIBILITY = "full_text_eligibility"
    RAG_EXTRACTION = "rag_extraction"
    WRITING = "writing"
    QUALITY = "quality"
    FINISH = "finish"


class SLRExecutionStatus(str, Enum):
    IN_PROGRESS = "in_progress"
    WAITING_FOR_HUMAN = "waiting_for_human"
    COMPLETED = "completed"
    FAILED = "failed"


class SupervisorDecisionType(str, Enum):
    NEXT_STEP = "next_step"
    WAIT_FOR_HUMAN = "wait_for_human"
    RETRY = "retry"
    REPAIR = "repair"
    FINISH = "finish"
    FAIL = "fail"


class HumanApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class WorkerExecutionStatus(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    WAITING_FOR_HUMAN = "waiting_for_human"
    ABSTAINED = "abstained"


class SupervisorDecision(BaseModel):
    decision_type: SupervisorDecisionType
    current_step: OrchestrationStep | None = None
    next_step: OrchestrationStep | None = None
    reason: str = Field(min_length=1)
    preconditions: list[str] = Field(default_factory=list)
    retry_count: int = Field(default=0, ge=0)
    revision_count: int = Field(default=0, ge=0)
    optional_state_updates: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @field_validator("preconditions")
    @classmethod
    def preconditions_must_not_be_blank(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("Une précondition ne peut pas être vide.")
        return list(values)


class WorkerExecutionResult(BaseModel):
    step: OrchestrationStep
    status: WorkerExecutionStatus
    result: Any | None = None
    message: str = ""
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    attempt: int = Field(default=1, ge=1)
    revision: int = Field(default=0, ge=0)
    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    completed_at: datetime | None = None

    @field_validator("error")
    @classmethod
    def error_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Une erreur ne peut pas être vide.")
        return value


class ExecutionAttempt(BaseModel):
    step: OrchestrationStep
    attempt: int = Field(ge=1)
    status: WorkerExecutionStatus
    started_at: datetime
    completed_at: datetime | None = None
    error: str | None = None


class RevisionAttempt(BaseModel):
    step: Literal["rag_extraction", "writing", "quality"]
    revision: int = Field(ge=1)
    target: Literal["rag", "writing", "quality"] | None = None
    reason: str = Field(min_length=1)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class OrchestrationError(BaseModel):
    step: OrchestrationStep
    message: str = Field(min_length=1)
    error_type: str = Field(default="worker_error")
    attempt: int = Field(default=1, ge=1)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class OutputValidationIssue(BaseModel):
    step: OrchestrationStep
    schema_name: str = Field(min_length=1)
    message: str = Field(min_length=1)
    raw_output_preview: str = ""
    repair_attempts: int = Field(default=0, ge=0)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class HumanReviewRecord(BaseModel):
    step: OrchestrationStep
    decision: Literal[
        "approved",
        "rejected",
        "include",
        "exclude",
        "corrected",
    ]
    subject_id: str | None = None
    reason: str = ""
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
