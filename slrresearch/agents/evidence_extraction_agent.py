
import json
import re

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

from slrresearch.services.llm_service import invoke_model


class EvidenceExtractionAgent:
    """
    Agent responsable de l'extraction des preuves scientifiques
    à partir des chunks récupérés par l'Adaptive RAG.
    """

    def __init__(self, model, provider: str = "demo"):
        self.model = model
        self.provider = provider

    @staticmethod
    def _extract_json(content: str) -> dict:
        """Extrait un objet JSON depuis la réponse du LLM."""

        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            content.strip(),
            flags=re.IGNORECASE,
        )

        cleaned = re.sub(
            r"\s*```$",
            "",
            cleaned,
        )

        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start < 0 or end < start:
            raise ValueError(
                "Aucun objet JSON trouvé dans la réponse du LLM."
            )

        try:
            return json.loads(cleaned[start:end + 1])

        except json.JSONDecodeError as error:
            raise ValueError(
                "Le LLM a retourné un JSON invalide."
            ) from error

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

        response = invoke_model(
            model=self.model,
            messages=prompt,
            provider=self.provider,
        )

        data = self._extract_json(response.content)

        if not isinstance(data, dict):
            raise ValueError(
                "Le résultat doit être un objet JSON."
            )

        raw_evidences = data.get("evidences")

        if not isinstance(raw_evidences, list):
            raise ValueError(
                "Le champ 'evidences' doit être une liste."
            )

        # Associer chaque identifiant à son chunk original.
        chunks_by_id = {
            chunk.chunk_id: chunk
            for chunk in chunks
        }

        proposed_evidences = []
        seen = set()

        for item in raw_evidences:

            if not isinstance(item, dict):
                continue

            chunk_id = item.get("chunk_id")
            answer = item.get("answer")
            quote = item.get("supporting_quote")

            if not all([
                isinstance(chunk_id, str),
                isinstance(answer, str),
                isinstance(quote, str),
            ]):
                continue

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
