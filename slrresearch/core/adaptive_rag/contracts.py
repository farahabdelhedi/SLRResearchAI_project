from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from slrresearch.schemas.evidence_extraction import Chunk


class EvidenceFacet(BaseModel):
    """Aspect attendu dans les passages, utilisé pour mesurer la couverture."""

    id: str
    label: str
    keywords: list[str] = Field(min_length=1)
    query_hint: str


class RetrievalAction(BaseModel):
    """Décision explicite et validée prise par l'agent."""

    action: Literal["retrieve", "finish", "abstain"]
    tool: Literal["lexical", "semantic"] | None = None
    query: str = ""
    reason: str

    @model_validator(mode="after")
    def coherent_action(self):
        if self.action == "retrieve":
            if self.tool is None or not self.query.strip():
                raise ValueError(
                    "Une action retrieve exige un outil et une requête."
                )
        elif self.tool is not None or self.query.strip():
            raise ValueError(
                "Une action terminale exige tool=None et query vide."
            )

        return self


class RetrievalProvenance(BaseModel):
    """Origine d'un chunk lors d'une opération de retrieval."""

    retriever: Literal["lexical", "semantic"]
    query: str
    iteration: int = Field(ge=1)


class RetrievedChunk(BaseModel):
    """Chunk récupéré avec toutes ses provenances."""

    chunk: Chunk
    provenance: list[RetrievalProvenance] = Field(default_factory=list)


class AgentTraceEvent(BaseModel):
    """Trace d'une itération de l'agent."""

    iteration: int = Field(ge=1)
    action: str
    tool: str | None = None
    query: str = ""
    found: int = Field(ge=0)
    covered_facets: list[str] = Field(default_factory=list)
    missing_facets: list[str] = Field(default_factory=list)
    reason: str


class AdaptiveRAGState(BaseModel):
    """État conservé pendant l'exécution de l'agent RAG adaptatif."""

    question: str
    facets: list[EvidenceFacet]

    max_iterations: int = Field(default=2, ge=1, le=5)
    iteration: int = 0
    retrieval_calls: int = 0

    # Chunks uniques récupérés.
    selected_chunks: list[Chunk] = Field(default_factory=list)

    # Chunks accompagnés de leur provenance.
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)

    covered_facets: list[str] = Field(default_factory=list)
    missing_facets: list[str] = Field(default_factory=list)

    trace: list[AgentTraceEvent] = Field(default_factory=list)

    status: Literal[
        "running",
        "completed",
        "abstained",
        "budget_exhausted",
    ] = "running"


class ExtractionResult(BaseModel):
    """Résultat de l'Extraction Agent pour une question."""

    question_id: str
    question: str

    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list
    )

    covered_facets: list[str] = Field(
        default_factory=list
    )

    missing_facets: list[str] = Field(
        default_factory=list
    )

    status: Literal[
        "completed",
        "abstained",
        "budget_exhausted",
    ]

    trace: list[AgentTraceEvent] = Field(
        default_factory=list
    )

class ExtractionAgentResult(BaseModel):
    """Résultat global de l'Extraction Agent pour plusieurs questions."""

    results: list[ExtractionResult] = Field(default_factory=list)