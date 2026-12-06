from typing import Literal

from pydantic import BaseModel, Field, field_validator


class WritingSource(BaseModel):
    paper_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    chunk_id: str | None = None
    article_title: str | None = None

    @field_validator("paper_id")
    @classmethod
    def paper_id_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("paper_id ne doit pas être vide.")
        return value


class WritingFinding(BaseModel):
    statement: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    source: WritingSource

    @field_validator("statement", "evidence")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Le texte ne doit pas être vide.")
        return value


class WritingResult(BaseModel):
    question_id: str = Field(min_length=1)
    research_question: str = Field(min_length=1)
    synthetic_answer: str = ""
    findings: list[WritingFinding] = Field(default_factory=list)
    validation_status: Literal[
        "valid", "needs_review", "invalid"
    ] = "needs_review"
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)


class WritingWorkflowResult(BaseModel):
    project_id: str = Field(min_length=1)
    results: list[WritingResult] = Field(default_factory=list)
    report_markdown: str = ""
    overall_validation_status: Literal[
        "valid", "needs_review", "invalid"
    ] = "needs_review"
    ready_for_quality_check: bool = False
