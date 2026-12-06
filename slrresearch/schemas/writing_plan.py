
from typing import Literal

from pydantic import BaseModel, Field


# ============================================================
# 1. Planning models
# ============================================================

class WritingPlanStep(BaseModel):
    """
    Une étape du plan global de rédaction.

    Chaque étape peut concerner une ou plusieurs questions
    de recherche et utiliser des chunks autorisés.
    """

    id: str
    question_ids: list[str] = Field(min_length=1)
    objective: str

    # IDs des chunks fournis par l'Extraction Agent.
    evidence_ids: list[str] = Field(default_factory=list)

    # Facettes disponibles au niveau des questions,
    # et non attribuées artificiellement aux chunks.
    required_facets: list[str] = Field(default_factory=list)

    depends_on: list[str] = Field(default_factory=list)

    mode: Literal[
        "synthesis",
        "comparison",
        "limitations",
        "transversal"
    ] = "synthesis"


class WritingPlanCandidate(BaseModel):
    """
    Un plan candidat proposé par le Planner.

    Le ToT génère plusieurs candidats qui seront validés
    et évalués avant de sélectionner le meilleur.
    """

    strategy: Literal["tot"] = "tot"
    objective: str
    steps: list[WritingPlanStep] = Field(min_length=1)

    reasoning_summary: list[str] = Field(default_factory=list)
    explored_alternatives: list[str] = Field(default_factory=list)

    llm_calls: int = Field(default=0, ge=0)


class WritingPlanMetrics(BaseModel):
    """
    Résultats de la validation et de l'évaluation d'un plan.
    """

    valid: bool

    question_coverage: float = Field(ge=0.0, le=1.0)
    evidence_coverage: float = Field(ge=0.0, le=1.0)
    facet_coverage: float = Field(ge=0.0, le=1.0)
    dependency_consistency: float = Field(ge=0.0, le=1.0)

    errors: list[str] = Field(default_factory=list)


# ============================================================
# 2. Execution models
# ============================================================

class WritingStepResult(BaseModel):
    """
    Résultat de l'exécution d'une étape du plan.
    """

    step_id: str

    status: Literal[
        "success",
        "insufficient_evidence",
        "blocked"
    ]

    content: str = ""

    # IDs des chunks effectivement cités.
    citations: list[str] = Field(default_factory=list)

    covered_facets: list[str] = Field(default_factory=list)
    missing_facets: list[str] = Field(default_factory=list)

    explanation: str = ""


class WritingExecutionEvent(BaseModel):
    """
    Trace de la décision prise après observation d'une étape.
    """

    step_id: str
    attempt: int = Field(default=1, ge=1)

    decision: Literal[
        "continue",
        "retry",
        "replan",
        "finish",
        "abstain"
    ]

    reason: str
    missing_facets: list[str] = Field(default_factory=list)


class WritingExecutionResult(BaseModel):
    """
    Résultat global de l'exécution du plan de rédaction.
    """

    status: Literal[
        "completed",
        "abstained",
        "budget_exhausted"
    ]

    plan: WritingPlanCandidate
    plan_metrics: WritingPlanMetrics

    sections: list[WritingStepResult] = Field(default_factory=list)
    trace: list[WritingExecutionEvent] = Field(default_factory=list)

    revisions: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
