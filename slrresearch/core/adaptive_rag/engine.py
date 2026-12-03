
from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

from slrresearch.core.adaptive_rag.contracts import (
    AdaptiveRAGState,
    AgentTraceEvent,
    RetrievalAction,
)
from slrresearch.core.adaptive_rag.policies import DecisionPolicy
from slrresearch.core.adaptive_rag.runtime import (
    initialize_adaptive_state,
    update_state_after_retrieval,
)
from slrresearch.schemas.evidence_extraction import Chunk


RetrievalTool: TypeAlias = Callable[[str], list[Chunk]]


def run_adaptive_rag(
    state: AdaptiveRAGState,
    tools: dict[str, RetrievalTool],
    decision_policy: DecisionPolicy,
) -> AdaptiveRAGState:

    if state.status != "running":
        return state

    required_tools = {"lexical", "semantic"}
    missing_tools = required_tools.difference(tools)

    if missing_tools:
        raise ValueError(
            f"Tools manquants : {sorted(missing_tools)}"
        )

    if any(not callable(tool) for tool in tools.values()):
        raise ValueError(
            "Tous les tools doivent être exécutables."
        )

    initialize_adaptive_state(state)

    if not state.missing_facets:
        state.status = "completed"
        return state

    while state.status == "running":

        if state.iteration >= state.max_iterations:
            state.status = "budget_exhausted"
            break

        # REASON: le LLM décide de l'action.
        allowed_tools = list(tools.keys())

        action = RetrievalAction.model_validate(
            decision_policy(state, allowed_tools)
        )

        if action.action == "retrieve":

            if action.tool not in tools:
                raise ValueError(
                    f"Tool non disponible : {action.tool}"
                )

            # ACT: exécuter le tool choisi par le LLM.
            retrieved_chunks = tools[action.tool](
                action.query
            )

            # OBSERVE: mettre à jour l'état avec les résultats.
            update_state_after_retrieval(
                state=state,
                action=action,
                retrieved_chunks=retrieved_chunks,
            )

        elif action.action == "finish":

            if state.missing_facets:
                state.status = "abstained"
                reason = (
                    "Le LLM a demandé de terminer alors que "
                    "certaines facettes restent manquantes."
                )
            else:
                state.status = "completed"
                reason = action.reason

            state.trace.append(
                AgentTraceEvent(
                    iteration=state.iteration,
                    action="finish",
                    found=0,
                    covered_facets=state.covered_facets,
                    missing_facets=state.missing_facets,
                    reason=reason,
                )
            )

        elif action.action == "abstain":

            state.status = "abstained"

            state.trace.append(
                AgentTraceEvent(
                    iteration=state.iteration,
                    action="abstain",
                    found=0,
                    covered_facets=state.covered_facets,
                    missing_facets=state.missing_facets,
                    reason=action.reason,
                )
            )

    return state
