import pytest

from slrresearch.agents import extraction_agent as extraction_module

from slrresearch.agents.extraction_agent import ExtractionAgent

from slrresearch.core.adaptive_rag.contracts import (
    EvidenceFacet,
)

from slrresearch.schemas.evidence_extraction import Chunk
from slrresearch.schemas.research_question import ResearchQuestion


def test_extraction_agent_uses_facets_of_each_question(monkeypatch):

    # Simuler le décideur LLM.
    monkeypatch.setattr(
        extraction_module,
        "build_llm_decider",
        lambda model: lambda *args: None,
    )

    # Simuler les outils de retrieval.
    monkeypatch.setattr(
        extraction_module,
        "build_retrieval_tools",
        lambda **kwargs: {},
    )

    captured_states = []

    # Simuler l'exécution Adaptive RAG.
    def fake_run_adaptive_rag(
        state,
        tools,
        decision_policy,
    ):
        captured_states.append(state)
        state.status = "completed"
        return state

    monkeypatch.setattr(
        extraction_module,
        "run_adaptive_rag",
        fake_run_adaptive_rag,
    )

    agent = ExtractionAgent(
        model=None,
        semantic_retriever=None,
    )

    chunks = [
        Chunk(
            paper_id="paper_1",
            chunk_id="chunk_1",
            page=1,
            text="Artificial intelligence in education.",
        )
    ]

    questions = [
        ResearchQuestion(
            identifier="RQ1",
            question="How is AI used in education?",
        ),
        ResearchQuestion(
            identifier="RQ2",
            question="What are the challenges of AI?",
        ),
    ]

    facets_by_question = {
        "RQ1": [
            EvidenceFacet(
                id="F1",
                label="AI applications",
                keywords=["artificial intelligence"],
                query_hint="AI applications in education",
            ),
        ],
        "RQ2": [
            EvidenceFacet(
                id="F2",
                label="AI challenges",
                keywords=["challenges"],
                query_hint="challenges of AI",
            ),
        ],
    }

    result = agent.run(
        chunks=chunks,
        questions=questions,
        facets_by_question=facets_by_question,
    )

    assert len(result.results) == 2

    assert result.results[0].question_id == "RQ1"
    assert result.results[1].question_id == "RQ2"

    assert [facet.id for facet in captured_states[0].facets] == ["F1"]
    assert [facet.id for facet in captured_states[1].facets] == ["F2"]


def test_extraction_agent_rejects_question_without_facets(monkeypatch):

    monkeypatch.setattr(
        extraction_module,
        "build_llm_decider",
        lambda model: lambda *args: None,
    )

    agent = ExtractionAgent(
        model=None,
        semantic_retriever=None,
    )

    chunks = [
        Chunk(
            paper_id="paper_1",
            chunk_id="chunk_1",
            page=1,
            text="Artificial intelligence.",
        )
    ]

    questions = [
        ResearchQuestion(
            identifier="RQ1",
            question="How is AI used in education?",
        )
    ]

    with pytest.raises(
        ValueError,
        match="Aucune facette définie pour RQ1",
    ):
        agent.run(
            chunks=chunks,
            questions=questions,
            facets_by_question={},
        )