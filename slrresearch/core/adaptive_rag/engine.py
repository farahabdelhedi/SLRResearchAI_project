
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

        # REASON : première décision du LLM.
        allowed_tools = list(tools.keys())

        action = RetrievalAction.model_validate(
            decision_policy(state, allowed_tools, False)
        )

        # Un premier retrieval est obligatoire.
        # Si le LLM propose finish ou abstain, on lui redemande
        # une décision en imposant le choix d'un outil.
        if state.retrieval_calls == 0 and action.action != "retrieve":
            action = RetrievalAction.model_validate(
                decision_policy(state, allowed_tools, True)
            )

            if action.action != "retrieve":
                raise ValueError(
                    "Le premier choix de l'agent doit être retrieve."
                )

        if action.action == "retrieve":

            if action.tool not in tools:
                raise ValueError(
                    f"Tool non disponible : {action.tool}"
                )

            # ACT : exécuter le tool choisi par le LLM.
            retrieved_chunks = tools[action.tool](action.query)

            # OBSERVE : mettre à jour l'état avec les résultats.
            update_state_after_retrieval(
                state=state,
                action=action,
                retrieved_chunks=retrieved_chunks,
            )

        elif action.action == "finish":

            state.status = "completed"

            state.trace.append(
                AgentTraceEvent(
                    iteration=state.iteration,
                    action="finish",
                    found=0,
                    covered_facets=state.covered_facets,
                    missing_facets=state.missing_facets,
                    reason=action.reason,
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
