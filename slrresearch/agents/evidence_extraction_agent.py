
from pydantic import BaseModel, Field

from slrresearch.prompts.evidence_extraction_prompts import (
    build_evidence_extraction_prompt,
)

from slrresearch.schemas.evidence_extraction import (
    Chunk,
    ProposedEvidence,
)

from slrresearch.core.adaptive_rag.contracts import (
    EvidenceFacet,
)

from slrresearch.services.structured_output import invoke_structured_output


class _EvidenceCandidate(BaseModel):
    chunk_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    supporting_quote: str = Field(min_length=1)


class _EvidenceCandidateBatch(BaseModel):
    evidences: list[_EvidenceCandidate]


class EvidenceExtractionAgent:
    """
    Agent responsable de l'extraction des preuves scientifiques
    à partir des chunks récupérés par l'Adaptive RAG.
    """

    def __init__(self, model, provider: str = "demo"):
        self.model = model
        self.provider = provider

    def extract(
        self,
        chunks: list[Chunk],
        facets: list[EvidenceFacet],
    ) -> list[ProposedEvidence]:
        """
        Extrait et valide les preuves proposées par le LLM.

        La provenance est récupérée depuis les chunks originaux,
        et non depuis les informations générées par le LLM.
        """

        if not chunks:
            raise ValueError(
                "Aucun chunk disponible pour l'extraction."
            )

        if not facets:
            raise ValueError(
                "Aucune facette disponible pour l'extraction."
            )

        prompt = build_evidence_extraction_prompt(
            chunks=chunks,
            facets=facets,
        )

        data = invoke_structured_output(
            model=self.model,
            messages=prompt,
            output_schema=_EvidenceCandidateBatch,
            provider=self.provider,
        )
        raw_evidences = data.evidences

        # Associer chaque identifiant à son chunk original.
        chunks_by_id = {
            chunk.chunk_id: chunk
            for chunk in chunks
        }

        proposed_evidences = []
        seen = set()

        for item in raw_evidences:
            chunk_id = item.chunk_id
            answer = item.answer
            quote = item.supporting_quote

            answer = answer.strip()
            quote = quote.strip()

            if not answer or not quote:
                continue

            # Vérifier que le chunk existe réellement.
            source_chunk = chunks_by_id.get(chunk_id)

            if source_chunk is None:
                continue

            # Vérifier la présence exacte de la citation.
            if quote not in source_chunk.text:
                continue

            # Éviter les preuves dupliquées.
            evidence_key = (
                chunk_id,
                answer.casefold(),
                quote,
            )

            if evidence_key in seen:
                continue

            seen.add(evidence_key)

            # La provenance vient du chunk original.
            evidence = ProposedEvidence(
                answer=answer,
                supporting_quote=quote,
                paper_id=source_chunk.paper_id,
                chunk_id=source_chunk.chunk_id,
                page=source_chunk.page,
            )

            proposed_evidences.append(evidence)

        return proposed_evidences
