from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from slrresearch.core.adaptive_rag.contracts import RetrievalProvenance


ValidationStatus = Literal[
    "valid",
    "partial",
    "insufficient_evidence",
    "invalid",
]


class WritingSource(BaseModel):
    """Référence structurée vers la source d'une affirmation."""

    paper_id: str = Field(min_length=1)
    chunk_id: str = ""
    article_title: str = ""
    section: str = ""
    page: int = Field(ge=1)

    @field_validator("paper_id")
    @classmethod
    def validate_paper_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("paper_id ne doit pas être vide.")
        return cleaned


class WritingChunk(BaseModel):
    """
    Représentation unifiée d'un passage extrait avec sa preuve
    et sa provenance pour la rédaction scientifique.
    """

    chunk_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    research_question_id: str = ""
    article_title: str = ""
    section: str = ""
    page: int = Field(ge=1)
    text: str = Field(min_length=1)
    extracted_content: str = ""
    evidence: str = ""
    provenance: list[RetrievalProvenance] = Field(default_factory=list)
    relevance_score: float = Field(default=0.0, ge=0.0)

    @field_validator("chunk_id", "paper_id", "text")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Ce champ ne doit pas être vide.")
        return cleaned


class WritingFinding(BaseModel):
    """Information scientifique identifiée appuyée par une preuve et une source."""

    statement: str = Field(min_length=1)
    theme: str = ""
    evidence: str = Field(min_length=1)
    source: WritingSource

    @field_validator("statement", "evidence")
    @classmethod
    def validate_text_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Les champs statement et evidence sont obligatoires.")
        return cleaned


class WritingLLMOutput(BaseModel):
    """Sortie structurée attendue du LLM lors de la synthèse."""

    synthetic_answer: str = Field(min_length=1)
    insufficient_information: bool = False
    similarities: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    findings: list[WritingFinding] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("synthetic_answer")
    @classmethod
    def validate_synthetic_answer(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("synthetic_answer ne doit pas être vide.")
        return cleaned


class WritingValidationResult(BaseModel):
    """Résultat du contrôle de fiabilité effectué par le WritingValidator."""

    is_valid: bool
    status: ValidationStatus
    confidence: float = Field(ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)
    verified_findings_count: int = Field(default=0, ge=0)
    total_findings_count: int = Field(default=0, ge=0)


class WritingResult(BaseModel):
    """Résultat final produit par le WritingAgent pour une Research Question."""

    question_id: str = Field(min_length=1)
    research_question: str = Field(min_length=1)
    synthetic_answer: str = Field(min_length=1)
    findings: list[WritingFinding] = Field(default_factory=list)
    similarities: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    referenced_papers: list[str] = Field(default_factory=list)
    retrieved_chunks: list[WritingChunk] = Field(default_factory=list)
    insufficient_information: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    validation_status: ValidationStatus
    validation_issues: list[str] = Field(default_factory=list)


class WritingWorkflowResult(BaseModel):
    """Résultat consolidé de rédaction pour l'ensemble des questions SLR."""

    project_id: str = ""
    results: list[WritingResult] = Field(default_factory=list)
    report_markdown: str = ""
    overall_validation_status: ValidationStatus = "valid"
    ready_for_quality_check: bool = True
