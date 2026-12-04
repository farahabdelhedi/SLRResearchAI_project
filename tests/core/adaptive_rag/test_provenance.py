from slrresearch.core.adaptive_rag.contracts import (
    AdaptiveRAGState,
    EvidenceFacet,
    RetrievalAction,
)

from slrresearch.core.adaptive_rag.runtime import (
    update_state_after_retrieval,
)

from slrresearch.schemas.evidence_extraction import Chunk


def test_chunk_keeps_multiple_retrieval_provenances():

    chunk = Chunk(
        paper_id="paper_1",
        chunk_id="paper_1_p1_c1",
        page=1,
        text="Artificial intelligence is used in healthcare.",
    )

    state = AdaptiveRAGState(
        question="What are the applications of AI?",
        facets=[
            EvidenceFacet(
                id="F1",
                label="Healthcare applications",
                keywords=["healthcare"],
                query_hint="AI applications in healthcare",
            )
        ],
        max_iterations=3,
    )

    semantic_action = RetrievalAction(
        action="retrieve",
        tool="semantic",
        query="AI healthcare applications",
        reason="Semantic search is useful for this facet.",
    )

    update_state_after_retrieval(
        state=state,
        action=semantic_action,
        retrieved_chunks=[chunk],
    )

    lexical_action = RetrievalAction(
        action="retrieve",
        tool="lexical",
        query="artificial intelligence healthcare",
        reason="Lexical search provides another relevant result.",
    )

    update_state_after_retrieval(
        state=state,
        action=lexical_action,
        retrieved_chunks=[chunk],
    )

    # Le chunk ne doit exister qu'une seule fois.
    assert len(state.selected_chunks) == 1

    # Il conserve ses deux provenances.
    assert len(state.retrieved_chunks) == 1

    provenance = state.retrieved_chunks[0].provenance

    assert len(provenance) == 2

    assert provenance[0].retriever == "semantic"
    assert provenance[0].query == "AI healthcare applications"
    assert provenance[0].iteration == 1

    assert provenance[1].retriever == "lexical"
    assert provenance[1].query == "artificial intelligence healthcare"
    assert provenance[1].iteration == 2