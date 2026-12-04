
import pytest

from slrresearch.core.adaptive_rag.contracts import (
     RetrievalAction,
    EvidenceFacet,
    AdaptiveRAGState,
)


def test_valid_retrieve_action():
    action = RetrievalAction(
        action="retrieve",
        tool="lexical",
        query="deep learning technologies",
        reason="Première recherche",
    )

    assert action.action == "retrieve"
    assert action.tool == "lexical"


def test_retrieve_requires_tool():
    with pytest.raises(ValueError):
        RetrievalAction(
            action="retrieve",
            query="deep learning",
            reason="Recherche",
        )


def test_retrieve_requires_query():
    with pytest.raises(ValueError):
        RetrievalAction(
            action="retrieve",
            tool="semantic",
            query=" ",
            reason="Recherche",
        )


def test_finish_does_not_require_tool():
    action = RetrievalAction(
        action="finish",
        reason="Toutes les facettes sont couvertes",
    )

    assert action.action == "finish"
    assert action.tool is None


def test_extraction_state_initialization():
    facet = EvidenceFacet(
        id="RQ1_technologies",
        question_id="RQ1",
        label="Technologies",
        keywords=["CNN", "SVM"],
        query_hint="deep learning algorithms",
    )

    state = AdaptiveRAGState(
        question="Quelles technologies sont utilisées ?",
        facets=[facet],
        missing_facets=[facet.id],
    )

    assert state.question == "Quelles technologies sont utilisées ?"
    assert len(state.facets) == 1
    assert state.missing_facets == [facet.id]
    assert state.status == "running"
    assert state.iteration == 0