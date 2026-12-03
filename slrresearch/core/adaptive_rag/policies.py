
import json
import re
from collections.abc import Callable

from slrresearch.core.adaptive_rag.contracts import (
    AdaptiveRAGState,
    RetrievalAction,
)


DecisionPolicy = Callable[
    [AdaptiveRAGState, list[str], bool],
    RetrievalAction,
]


def state_for_decision(state: AdaptiveRAGState) -> dict:
    return {
        "question": state.question,
        "facets": [facet.model_dump() for facet in state.facets],
        "iteration": state.iteration,
        "max_iterations": state.max_iterations,
        "retrieval_calls": state.retrieval_calls,
        "selected_chunks_count": len(state.selected_chunks),
        "covered_facets": state.covered_facets,
        "missing_facets": state.missing_facets,
        "last_trace": state.trace[-1].model_dump() if state.trace else None,
        "status": state.status,
    }


def build_decision_prompt(
    state: AdaptiveRAGState,
    allowed_tools: list[str],
    must_retrieve: bool = False,
) -> str:
    state_json = json.dumps(
        state_for_decision(state),
        ensure_ascii=False,
        indent=2,
    )
    tools_json = json.dumps(allowed_tools, ensure_ascii=False)

    mandatory_rule = ""
    if must_retrieve:
        mandatory_rule = """
OBLIGATION ABSOLUE :
Aucun retrieval n'a encore été effectué.
Tu dois obligatoirement choisir l'action "retrieve".
Tu dois choisir un outil parmi les outils autorisés et formuler une requête.
Les actions "finish" et "abstain" sont interdites pour cette décision.
"""

    return f"""
Tu es le décideur d'un agent Adaptive RAG spécialisé
dans la recherche de preuves scientifiques.

Ton rôle est d'analyser l'état actuel et de proposer UNE seule action.
Tu ne dois jamais exécuter toi-même un outil.

QUESTION DE RECHERCHE
{state.question}

ÉTAT ACTUEL
{state_json}

OUTILS AUTORISÉS
{tools_json}

ACTIONS POSSIBLES

1. retrieve :
Choisir un outil autorisé et formuler une requête pertinente
pour récupérer des chunks permettant de couvrir les facettes manquantes.

2. finish :
Terminer le processus de retrieval.

3. abstain :
S'abstenir lorsqu'aucune action utile ne peut être proposée.

RÈGLES DE DÉCISION

- Analyse les facettes couvertes et manquantes.
- Si des facettes sont manquantes, privilégie une action retrieve.
- Choisis lexical ou semantic selon la situation.
- Tu peux réutiliser un outil déjà appelé.
- Formule une requête ciblée sur les facettes manquantes.
- Ne prétends jamais qu'une facette est couverte sans preuve.
- Respecte le budget d'itérations.
{mandatory_rule}

FORMAT DE SORTIE
Retourne uniquement un objet JSON valide.

Pour effectuer un retrieval :
{{
    "action": "retrieve",
    "tool": "lexical",
    "query": "targeted retrieval query",
    "reason": "Explanation of the decision"
}}

Pour terminer :
{{
    "action": "finish",
    "tool": null,
    "query": "",
    "reason": "Retrieval is complete"
}}

Pour s'abstenir :
{{
    "action": "abstain",
    "tool": null,
    "query": "",
    "reason": "No useful retrieval action remains"
}}
"""


def extract_json_object(content: str) -> dict:
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content.strip(),
        flags=re.IGNORECASE,
    )

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start < 0 or end < start:
        raise ValueError(
            "Aucun objet JSON trouvé dans la décision du LLM."
        )

    return json.loads(cleaned[start:end + 1])


class LLMDecisionPolicy:
    def __init__(self, model):
        self.model = model

    def __call__(
        self,
        state: AdaptiveRAGState,
        allowed_tools: list[str],
        must_retrieve: bool = False,
    ) -> RetrievalAction:
        prompt = build_decision_prompt(
            state=state,
            allowed_tools=allowed_tools,
            must_retrieve=must_retrieve,
        )

        response = self.model.invoke(prompt)
        content = (
            response.content
            if hasattr(response, "content")
            else str(response)
        )

        action = RetrievalAction.model_validate(
            extract_json_object(str(content))
        )

        if action.action == "retrieve" and action.tool not in allowed_tools:
            raise ValueError(f"Outil non autorisé : {action.tool}")

        if must_retrieve and action.action != "retrieve":
            raise ValueError(
                "Le premier choix de l'agent doit obligatoirement être retrieve."
            )

        return action


class ScriptedPolicy:
    """Politique déterministe utilisée dans les tests."""

    def __init__(self, decisions: list[dict]):
        self.decisions = list(decisions)
        self.calls = 0

    def __call__(
        self,
        state: AdaptiveRAGState,
        allowed_tools: list[str],
        must_retrieve: bool = False,
    ) -> RetrievalAction:
        self.calls += 1

        if not self.decisions:
            raise ValueError(
                "Aucune décision scriptée restante."
            )

        action = RetrievalAction.model_validate(
            self.decisions.pop(0)
        )

        if action.action == "retrieve" and action.tool not in allowed_tools:
            raise ValueError(f"Outil non autorisé : {action.tool}")

        if must_retrieve and action.action != "retrieve":
            raise ValueError(
                "La décision forcée doit être une action retrieve."
            )

        return action
