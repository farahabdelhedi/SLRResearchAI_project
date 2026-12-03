
from __future__ import annotations

from slrresearch.core.adaptive_rag.contracts import (
    AdaptiveRAGState,
    RetrievalAction,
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
    """Observe les résultats et met à jour l'état Adaptive RAG."""

    if action.action != "retrieve":
        raise ValueError(
            "La mise à jour attend une action retrieve."
        )

    known_keys = {
        _chunk_key(chunk)
        for chunk in state.selected_chunks
    }

    new_chunks = [
        chunk
        for chunk in retrieved_chunks
        if _chunk_key(chunk) not in known_keys
    ]

    state.selected_chunks.extend(new_chunks)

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

    state.iteration += 1
    state.retrieval_calls += 1

    if not missing:
        state.status = "completed"

    elif state.iteration >= state.max_iterations:
        state.status = "budget_exhausted"

    else:
        state.status = "running"

    state.trace.append(
        AgentTraceEvent(
            iteration=state.iteration,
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
