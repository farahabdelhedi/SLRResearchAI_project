
import pytest

from slrresearch.schemas.extraction import (
    ExtractionAction,
    ExtractionFacet,
    ExtractionState,
)


def test_valid_retrieve_action():
    action = ExtractionAction(
        action="retrieve",
        tool="lexical",
        query="deep learning technologies",
        reason="Première recherche",
    )

    assert action.action == "retrieve"
    assert action.tool == "lexical"


def test_retrieve_requires_tool():
    with pytest.raises(ValueError):
        ExtractionAction(
            action="retrieve",
            query="deep learning",
            reason="Recherche",
        )


def test_retrieve_requires_query():
    with pytest.raises(ValueError):
        ExtractionAction(
            action="retrieve",
            tool="semantic",
            query=" ",
            reason="Recherche",
        )


def test_finish_does_not_require_tool():
    action = ExtractionAction(
        action="finish",
        reason="Toutes les facettes sont couvertes",
    )

    assert action.action == "finish"
    assert action.tool is None


def test_extraction_state_initialization():
    facet = ExtractionFacet(
        id="RQ1_technologies",
        question_id="RQ1",
        label="Technologies",
        keywords=["CNN", "SVM"],
        query_hint="deep learning algorithms",
    )

    state = ExtractionState(
        research_questions=[
            "Quelles technologies sont utilisées ?"
        ],
        facets=[facet],
        missing_facets=[facet.id],
    )

    assert state.status == "running"
    assert state.iteration == 0
    assert state.missing_facets == [
        "RQ1_technologies"
    ]
