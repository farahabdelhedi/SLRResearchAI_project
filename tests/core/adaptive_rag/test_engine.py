
import pytest

from slrresearch.core.adaptive_rag.contracts import (
    AdaptiveRAGState,
    EvidenceFacet,
)
from slrresearch.core.adaptive_rag.engine import run_adaptive_rag
from slrresearch.core.adaptive_rag.policies import ScriptedPolicy
from slrresearch.schemas.evidence_extraction import Chunk


def make_facet(facet_id: str, keyword: str) -> EvidenceFacet:
    return EvidenceFacet(
        id=facet_id,
        label=f"Facet {facet_id}",
        keywords=[keyword],
        query_hint=f"Information about {keyword}",
    )


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        paper_id="paper_1",
        chunk_id=chunk_id,
        page=1,
        text=text,
    )


def make_state(
    facets: list[EvidenceFacet],
    max_iterations: int = 3,
) -> AdaptiveRAGState:
    return AdaptiveRAGState(
        question="What are the applications of AI?",
        facets=facets,
        max_iterations=max_iterations,
    )


def make_decision(tool: str, query: str) -> dict:
    return {
        "action": "retrieve",
        "tool": tool,
        "query": query,
        "reason": f"Retrieve using {tool}.",
    }


def test_engine_can_choose_semantic_first():
    """The LLM can select semantic during the first iteration."""

    state = make_state([
        make_facet("F1", "healthcare"),
    ])

    semantic_chunk = make_chunk(
        "chunk_1",
        "Artificial intelligence is used in healthcare.",
    )

    calls = []

    def semantic_tool(query):
        calls.append(query)
        return [semantic_chunk]

    def lexical_tool(query):
        pytest.fail("Lexical tool should not be called.")

    tools = {
        "lexical": lexical_tool,
        "semantic": semantic_tool,
    }

    policy = ScriptedPolicy([
        make_decision("semantic", "AI applications in healthcare"),
    ])

    result = run_adaptive_rag(state, tools, policy)

    assert result.status == "completed"
    assert result.retrieval_calls == 1
    assert calls == ["AI applications in healthcare"]
    assert result.trace[0].tool == "semantic"


def test_engine_can_choose_lexical_first():
    """The LLM can select lexical during the first iteration."""

    state = make_state([
        make_facet("F1", "education"),
    ])

    lexical_chunk = make_chunk(
        "chunk_2",
        "Artificial intelligence is used in education.",
    )

    calls = []

    def lexical_tool(query):
        calls.append(query)
        return [lexical_chunk]

    def semantic_tool(query):
        pytest.fail("Semantic tool should not be called.")

    tools = {
        "lexical": lexical_tool,
        "semantic": semantic_tool,
    }

    policy = ScriptedPolicy([
        make_decision("lexical", "AI applications in education"),
    ])

    result = run_adaptive_rag(state, tools, policy)

    assert result.status == "completed"
    assert result.retrieval_calls == 1
    assert calls == ["AI applications in education"]
    assert result.trace[0].tool == "lexical"


def test_engine_can_switch_tools_between_iterations():
    """The LLM can change its retrieval strategy."""

    state = make_state([
        make_facet("F1", "healthcare"),
        make_facet("F2", "education"),
    ])

    semantic_chunk = make_chunk(
        "chunk_1",
        "AI applications in healthcare.",
    )

    lexical_chunk = make_chunk(
        "chunk_2",
        "AI applications in education.",
    )

    calls = []

    def semantic_tool(query):
        calls.append(("semantic", query))
        return [semantic_chunk]

    def lexical_tool(query):
        calls.append(("lexical", query))
        return [lexical_chunk]

    tools = {
        "lexical": lexical_tool,
        "semantic": semantic_tool,
    }

    policy = ScriptedPolicy([
        make_decision("semantic", "AI healthcare"),
        make_decision("lexical", "AI education"),
    ])

    result = run_adaptive_rag(state, tools, policy)

    assert result.status == "completed"
    assert result.retrieval_calls == 2
    assert result.iteration == 2

    assert calls == [
        ("semantic", "AI healthcare"),
        ("lexical", "AI education"),
    ]

    assert [event.tool for event in result.trace] == [
        "semantic",
        "lexical",
    ]

    assert result.covered_facets == ["F1", "F2"]


def test_engine_stops_when_iteration_budget_is_exhausted():
    """The engine respects max_iterations."""

    state = make_state([
        make_facet("F1", "healthcare"),
        make_facet("F2", "education"),
    ], max_iterations=2)

    irrelevant_chunk = make_chunk(
        "chunk_3",
        "This chunk contains unrelated information.",
    )

    calls = []

    def semantic_tool(query):
        calls.append(query)
        return [irrelevant_chunk]

    tools = {
        "lexical": lambda query: [],
        "semantic": semantic_tool,
    }

    policy = ScriptedPolicy([
        make_decision("semantic", "healthcare"),
        make_decision("semantic", "education"),
    ])

    result = run_adaptive_rag(state, tools, policy)

    assert result.status == "budget_exhausted"
    assert result.iteration == 2
    assert result.retrieval_calls == 2
    assert len(calls) == 2




def test_engine_forces_retrieval_when_llm_first_chooses_finish():
    state = make_state([make_facet("F1", "healthcare")])

    chunk = make_chunk(
        "chunk_1",
        "AI applications in healthcare.",
    )

    tools = {
        "lexical": lambda query: [chunk],
        "semantic": lambda query: [],
    }

    policy = ScriptedPolicy([
        {
            "action": "finish",
            "reason": "Premature finish.",
        },
        make_decision("lexical", "AI healthcare"),
    ])

    result = run_adaptive_rag(state, tools, policy)

    assert result.status == "completed"
    assert result.retrieval_calls == 1
    assert policy.calls == 2
    assert result.trace[0].action == "retrieve"


def test_engine_forces_retrieval_when_llm_first_chooses_abstain():
    state = make_state([make_facet("F1", "healthcare")])

    chunk = make_chunk(
        "chunk_1",
        "AI applications in healthcare.",
    )

    tools = {
        "lexical": lambda query: [chunk],
        "semantic": lambda query: [],
    }

    policy = ScriptedPolicy([
        {
            "action": "abstain",
            "reason": "Premature abstention.",
        },
        make_decision("lexical", "AI healthcare"),
    ])

    result = run_adaptive_rag(state, tools, policy)

    assert result.status == "completed"
    assert result.retrieval_calls == 1
    assert policy.calls == 2
    assert result.trace[0].action == "retrieve"


def test_engine_finishes_after_at_least_one_retrieval():
    state = make_state([make_facet("F1", "healthcare")])

    tools = {
        "lexical": lambda query: [
            make_chunk("chunk_1", "Unrelated information.")
        ],
        "semantic": lambda query: [],
    }

    policy = ScriptedPolicy([
        make_decision("lexical", "healthcare"),
        {
            "action": "finish",
            "reason": "Retrieval process completed.",
        },
    ])

    result = run_adaptive_rag(state, tools, policy)

    assert result.status == "completed"
    assert result.retrieval_calls == 1
    assert result.trace[-1].action == "finish"
    assert result.trace[-1].iteration == 1


def test_engine_abstains_after_at_least_one_retrieval():
    state = make_state([make_facet("F1", "healthcare")])

    tools = {
        "lexical": lambda query: [
            make_chunk("chunk_1", "Unrelated information.")
        ],
        "semantic": lambda query: [],
    }

    policy = ScriptedPolicy([
        make_decision("lexical", "healthcare"),
        {
            "action": "abstain",
            "reason": "No useful retrieval action remains.",
        },
    ])

    result = run_adaptive_rag(state, tools, policy)

    assert result.status == "abstained"
    assert result.retrieval_calls == 1
    assert result.trace[-1].action == "abstain"
    assert result.trace[-1].iteration == 1
