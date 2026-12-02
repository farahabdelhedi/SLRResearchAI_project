
from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """Passage de texte extrait d'un article scientifique."""

    paper_id: str
    chunk_id: str
    page: int = Field(ge=1)
    text: str = Field(min_length=1)


class ProposedEvidence(BaseModel):
    """Preuve proposée par le LLM à partir d'un passage récupéré."""

    answer: str
    supporting_quote: str
    paper_id: str
    chunk_id: str
    page: int = Field(ge=1)


class VerifiedEvidence(ProposedEvidence):
    """Preuve après vérification de sa citation et de sa provenance."""

    status: Literal["verified", "human_review", "rejected"]
    verification_reason: str
