from __future__ import annotations

from slrresearch.core.adaptive_rag.contracts import (
    AdaptiveRAGState,
    RetrievalAction,
    RetrievalProvenance,
    RetrievedChunk,
    AgentTraceEvent,
)
from slrresearch.schemas.evidence_extraction import Chunk


def _chunk_key(chunk: Chunk) -> tuple[str, str]:
    """Identité stable d'un chunk."""
    return chunk.paper_id, chunk.chunk_id


def _find_covered_facets(
    facets,
    chunks: list[Chunk],
) -> list[str]:
    """Identifie les facettes présentes dans les chunks récupérés."""

    corpus = " ".join(
        chunk.text.casefold() for chunk in chunks
    )

    covered = []

    for facet in facets:
        keywords = [
            keyword.casefold().strip()
            for keyword in facet.keywords
        ]

        if any(
            keyword and keyword in corpus
            for keyword in keywords
        ):
            covered.append(facet.id)

    return covered


def initialize_adaptive_state(
    state: AdaptiveRAGState,
) -> AdaptiveRAGState:
    """Initialise les facettes avant la première décision du LLM."""

    covered = _find_covered_facets(
        state.facets,
        state.selected_chunks,
    )

    state.covered_facets = covered

    state.missing_facets = [
        facet.id
        for facet in state.facets
        if facet.id not in covered
    ]

    if not state.missing_facets:
        state.status = "completed"

    return state


def update_state_after_retrieval(
    state: AdaptiveRAGState,
    action: RetrievalAction,
    retrieved_chunks: list[Chunk],
) -> AdaptiveRAGState:
    """Met à jour les chunks, leurs provenances et les facettes."""

    if action.action != "retrieve":
        raise ValueError(
            "La mise à jour attend une action retrieve."
        )

    if action.tool is None:
        raise ValueError("Le retriever est obligatoire.")

    current_iteration = state.iteration + 1

    # Index des chunks déjà présents.
    retrieved_by_key = {
        _chunk_key(item.chunk): item
        for item in state.retrieved_chunks
    }

    selected_by_key = {
        _chunk_key(chunk): chunk
        for chunk in state.selected_chunks
    }

    for chunk in retrieved_chunks:

        key = _chunk_key(chunk)

        # Ajouter le chunk uniquement s'il n'existe pas déjà.
        if key not in selected_by_key:
            state.selected_chunks.append(chunk)
            selected_by_key[key] = chunk

        # Créer sa provenance.
        provenance = RetrievalProvenance(
            retriever=action.tool,
            query=action.query,
            iteration=current_iteration,
        )

        if key not in retrieved_by_key:
            retrieved_item = RetrievedChunk(
                chunk=chunk,
                provenance=[provenance],
            )

            state.retrieved_chunks.append(retrieved_item)
            retrieved_by_key[key] = retrieved_item

        else:
            # Conserver les différentes provenances d'un même chunk.
            existing = retrieved_by_key[key]

            provenance_exists = any(
                item.retriever == provenance.retriever
                and item.query == provenance.query
                and item.iteration == provenance.iteration
                for item in existing.provenance
            )

            if not provenance_exists:
                existing.provenance.append(provenance)

    # Mise à jour des facettes.
    covered = _find_covered_facets(
        state.facets,
        state.selected_chunks,
    )

    missing = [
        facet.id
        for facet in state.facets
        if facet.id not in covered
    ]

    state.covered_facets = covered
    state.missing_facets = missing

    state.iteration = current_iteration
    state.retrieval_calls += 1

    if not missing:
        state.status = "completed"

    elif state.iteration >= state.max_iterations:
        state.status = "budget_exhausted"

    else:
        state.status = "running"

    # Enregistrement de la trace.
    state.trace.append(
        AgentTraceEvent(
            iteration=current_iteration,
            action=action.action,
            tool=action.tool,
            query=action.query,
            found=len(retrieved_chunks),
            covered_facets=covered,
            missing_facets=missing,
            reason=action.reason,
        )
    )

    return state