
from typing import Literal

from pydantic import BaseModel, Field

from slrresearch.core.react.contracts import PaperRecord


# =========================
# 1. resultat apres du recherche et telechargement du PDF
# =========================

class PDFRetrievalResult(BaseModel):
    """Résultat de la recherche et du téléchargement du PDF."""

    paper_id: str

    status: Literal[
        "found",
        "not_found",
        "download_error",
        "invalid_pdf",
    ]

    pdf_url: str = ""
    local_path: str | None = None
    error: str | None = None


# =========================
# 2. PDF TEXT EXTRACTION
# =========================

class PDFPageText(BaseModel):
    page_number: int
    text: str = ""
    extraction_method: Literal["direct", "ocr", "mixed"]
    success: bool = True


class PDFTextExtractionResult(BaseModel):
    """Extraction utilisable si au moins une page contient du texte."""

    paper_id: str
    full_text: str = ""
    pages: list[PDFPageText] = Field(default_factory=list)

    extraction_method: Literal[
        "direct",
        "ocr",
        "mixed",
    ]

    ocr_pages: list[int] = Field(default_factory=list)

    success: bool
    error: str | None = None


# =========================
# 3. FULL-TEXT ELIGIBILITY
# =========================

class CriterionAssessment(BaseModel):
    """Évaluation d'un critère avec sa preuve."""

    criterion: str

    status: Literal[
        "satisfied",
        "not_satisfied",
        "uncertain",
    ]

    evidence: str = ""
    page_number: int | None = None
    explanation: str = ""


class FullTextEligibilityDecision(BaseModel):
    """Décision d'éligibilité basée sur le texte intégral."""

    paper_id: str

    decision: Literal[
        "include",
        "exclude",
        "uncertain",
    ]

    confidence: float = Field(ge=0, le=1)

    criterion_assessments: list[CriterionAssessment] = (
        Field(default_factory=list)
    )

    reasons: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)

    needs_human_review: bool = False


# =========================
# 4. DOWNLOAD ELIGIBILITY RESULT
# =========================

class PaperDownloadEligibilityResult(BaseModel):
    """Résultat complet du traitement d'un article."""

    paper_id: str
    retrieval: PDFRetrievalResult

    extraction: PDFTextExtractionResult | None = None

    eligibility: FullTextEligibilityDecision | None = None

    status: Literal[
        "completed",
        "download_failed",
        "extraction_failed",
        "human_review_required",
    ]
    error: str | None = None


class DownloadEligibilityResult(BaseModel):
    """Résultat global du DownloadEligibilityAgent."""

    papers: list[PaperDownloadEligibilityResult] = (
        Field(default_factory=list)
    )

    included_papers: list[PaperRecord] = Field(default_factory=list)

    excluded_papers: list[str] = Field(default_factory=list)

    human_review_queue: list[str] = Field(default_factory=list)
    total_papers: int = Field(default=0, ge=0)
    current_paper_id: str | None = None
    evaluated_inclusion_criteria: list[str] = Field(default_factory=list)
    evaluated_exclusion_criteria: list[str] = Field(default_factory=list)
