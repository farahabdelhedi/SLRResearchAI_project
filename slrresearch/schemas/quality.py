from typing import Literal

from pydantic import BaseModel, Field, field_validator

from slrresearch.schemas.writing_plan import WritingExecutionResult


QualityVerdict = Literal["ACCEPT", "REVISE", "ESCALATE"]
RepairTarget = Literal["rag", "writing"]
SupportStatus = Literal["supported", "unsupported"]


class Claim(BaseModel):
    """A report statement linked to its writing step and evidence IDs."""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    rq_id: str | None = None
    step_id: str = Field(min_length=1)

    @field_validator("id", "text", "step_id")
    @classmethod
    def required_text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Le champ ne doit pas être vide.")
        return value

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_must_be_nonempty_strings(
        cls,
        value: list[str],
    ) -> list[str]:
        if any(not evidence_id.strip() for evidence_id in value):
            raise ValueError("Les IDs de preuves ne doivent pas être vides.")
        return list(dict.fromkeys(value))

    @field_validator("rq_id")
    @classmethod
    def rq_id_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("rq_id ne doit pas être vide.")
        return value


class QualityFinding(BaseModel):
    """An explainable quality issue or a positive grounding result."""

    claim_id: str | None = None
    rq_id: str | None = None
    finding_type: Literal[
        "claim_grounding",
        "unknown_evidence",
        "missing_evidence",
        "unsupported_claim",
        "rq_coverage",
        "facet_coverage",
        "execution",
        "writing_quality",
    ]
    support_status: SupportStatus
    evidence_ids: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1)
    recommendation: str = ""
    repair_target: RepairTarget | None = None

    @field_validator("claim_id", "rq_id")
    @classmethod
    def optional_ids_must_not_be_blank(
        cls,
        value: str | None,
    ) -> str | None:
        if value is not None and not value.strip():
            raise ValueError(
                "Les identifiants de finding ne doivent pas être vides."
            )
        return value

    @field_validator("evidence_ids")
    @classmethod
    def finding_evidence_ids_must_be_valid(
        cls,
        value: list[str],
    ) -> list[str]:
        if any(not evidence_id.strip() for evidence_id in value):
            raise ValueError("Les IDs de preuves ne doivent pas être vides.")
        return list(dict.fromkeys(value))

    @field_validator("explanation")
    @classmethod
    def explanation_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("L'explication ne doit pas être vide.")
        return value


class QualityJudgeDecision(BaseModel):
    """Validated structured response returned by the quality judge."""

    verdict: QualityVerdict
    quality_score: float = Field(ge=0.0, le=1.0)
    feedback: str = Field(min_length=1)
    findings: list[QualityFinding] = Field(default_factory=list)
    recommendation: str = ""

    @field_validator("feedback")
    @classmethod
    def feedback_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Le feedback ne doit pas être vide.")
        return value


class QualityEvidenceReference(BaseModel):
    """Source passage and metadata needed to trace a claim to retrieval."""

    evidence_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    text: str = ""
    provenance: list[dict[str, str | int]] = Field(default_factory=list)

    @field_validator("evidence_id", "paper_id", "chunk_id")
    @classmethod
    def source_ids_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Les identifiants source ne doivent pas être vides.")
        return value


class QualityEvaluationRecord(BaseModel):
    """One immutable evaluation in the bounded quality loop."""

    iteration: int = Field(ge=1)
    verdict: QualityVerdict
    quality_score: float = Field(ge=0.0, le=1.0)
    rq_coverage: float = Field(ge=0.0, le=1.0)
    findings: list[QualityFinding] = Field(default_factory=list)
    feedback: str = Field(min_length=1)
    recommendation: str = ""
    repair_target: RepairTarget | None = None


class QualityReport(BaseModel):
    """Final quality decision plus the evidence and iteration trail."""

    project_id: str | None = None
    objective: str = ""
    writing_status: Literal[
        "completed",
        "abstained",
        "budget_exhausted",
    ]
    verdict: QualityVerdict
    quality_score: float = Field(ge=0.0, le=1.0)
    rq_coverage: float = Field(ge=0.0, le=1.0)
    covered_rq_ids: list[str] = Field(default_factory=list)
    missing_rq_ids: list[str] = Field(default_factory=list)
    facet_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    claims: list[Claim] = Field(default_factory=list)
    findings: list[QualityFinding] = Field(default_factory=list)
    feedback: str = Field(min_length=1)
    recommendation: str = ""
    repair_target: RepairTarget | None = None
    evidence_traceability: list[QualityEvidenceReference] = Field(
        default_factory=list
    )
    revisions: int = Field(default=0, ge=0)
    history: list[QualityEvaluationRecord] = Field(default_factory=list)


class QualityRepairResult(BaseModel):
    """Handoff result from a RAG or writing repair callback."""

    writing_result: WritingExecutionResult
    evidence_catalog: list[dict]
