
import pytest
from pydantic import ValidationError

from slrresearch.schemas.evidence_extraction import (
    Chunk,
    ProposedEvidence,
    VerifiedEvidence,
)

from slrresearch.core.adaptive_rag.contracts import (
    EvidenceFacet,
    RetrievalAction,
    AdaptiveRAGState,
)


def test_chunk_creation():
    chunk = Chunk(
        paper_id="paper_1",
        chunk_id="paper_1_p1_c1",
        page=1,
        text="Machine learning is used in healthcare.",
    )

    assert chunk.paper_id == "paper_1"
    assert chunk.page == 1


def test_chunk_rejects_invalid_page():
    with pytest.raises(ValidationError):
        Chunk(
            paper_id="paper_1",
            chunk_id="chunk_1",
            page=0,
            text="Some text",
        )


def test_proposed_evidence_creation():
    evidence = ProposedEvidence(
        answer="Machine learning is used for diagnosis.",
        supporting_quote="Machine learning supports diagnosis.",
        paper_id="paper_1",
        chunk_id="chunk_1",
        page=2,
    )

    assert evidence.chunk_id == "chunk_1"


def test_verified_evidence_creation():
    evidence = VerifiedEvidence(
        answer="Machine learning supports diagnosis.",
        supporting_quote="Machine learning supports diagnosis.",
        paper_id="paper_1",
        chunk_id="chunk_1",
        page=2,
        status="verified",
        verification_reason="Exact quote and provenance match.",
    )

    assert evidence.status == "verified"


def test_retrieval_action_valid():
    action = RetrievalAction(
        action="retrieve",
        tool="lexical",
        query="machine learning healthcare",
        reason="The first retrieval did not cover all facets.",
    )

    assert action.action == "retrieve"


def test_retrieval_action_rejects_missing_tool():
    with pytest.raises(ValidationError):
        RetrievalAction(
            action="retrieve",
            query="machine learning",
            reason="Need more evidence.",
        )


def test_retrieval_action_rejects_tool_for_finish():
    with pytest.raises(ValidationError):
        RetrievalAction(
            action="finish",
            tool="lexical",
            reason="The search is complete.",
        )


def test_adaptive_rag_state_creation():
    facet = EvidenceFacet(
        id="F1",
        label="Applications",
        keywords=["application", "use case"],
        query_hint="Applications of machine learning",
    )

    chunk = Chunk(
        paper_id="paper_1",
        chunk_id="chunk_1",
        page=1,
        text="Machine learning is used in healthcare.",
    )

    state = AdaptiveRAGState(
        question="What are the applications of machine learning?",
        facets=[facet],
        selected_chunks=[chunk],
    )

    assert state.status == "running"
    assert len(state.selected_chunks) == 1
    assert state.selected_chunks[0].chunk_id == "chunk_1"
