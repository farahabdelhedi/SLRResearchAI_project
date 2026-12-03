
import json
import re
from collections.abc import Callable

from slrresearch.core.adaptive_rag.contracts import (
    AdaptiveRAGState,
    RetrievalAction,
)


DecisionPolicy = Callable[
    [AdaptiveRAGState, list[str]],
    RetrievalAction,
]


def state_for_decision(state: AdaptiveRAGState) -> dict:
    """Prépare les informations utiles que le LLM doit analyser."""

    return {
        "question": state.question,
        "facets": [
            facet.model_dump()
            for facet in state.facets
        ],
        "iteration": state.iteration,
        "max_iterations": state.max_iterations,
        "retrieval_calls": state.retrieval_calls,
        "selected_chunks_count": len(state.selected_chunks),
        "covered_facets": state.covered_facets,
        "missing_facets": state.missing_facets,
        "last_trace": (
            state.trace[-1].model_dump()
            if state.trace
            else None
        ),
        "status": state.status,
    }


def build_decision_prompt(
    state: AdaptiveRAGState,
    allowed_tools: list[str],
) -> str:
    """Construit le prompt qui guide la décision du LLM."""

    state_json = json.dumps(
        state_for_decision(state),
        ensure_ascii=False,
        indent=2,
    )

    tools_json = json.dumps(
        allowed_tools,
        ensure_ascii=False,
    )

    return f"""
Tu es le décideur d'un agent Adaptive RAG spécialisé
dans la recherche de preuves scientifiques.

Ton rôle est d'analyser l'état actuel du retrieval et de
proposer UNE seule action. Tu ne dois jamais exécuter
toi-même un outil.

QUESTION DE RECHERCHE
{state.question}

ÉTAT ACTUEL
{state_json}

OUTILS AUTORISÉS
{tools_json}

ACTIONS POSSIBLES

1. retrieve :
Choisir un outil autorisé et formuler une requête pertinente
pour récupérer des chunks permettant de couvrir les facettes
encore manquantes.

2. finish :
Terminer lorsque toutes les facettes sont suffisamment
couvertes par les chunks récupérés.

3. abstain :
S'abstenir lorsqu'aucune action utile ne peut être proposée.

RÈGLES DE DÉCISION

- Analyse les facettes couvertes et manquantes.
- Si toutes les facettes sont couvertes, choisis finish.
- Si des facettes sont manquantes, privilégie une action retrieve.
- Choisis lexical ou semantic selon la situation et la nature
  des informations recherchées.
- Tu peux réutiliser un outil déjà appelé si cela est pertinent.
- Formule une requête ciblée sur les facettes manquantes.
- Ne prétends jamais qu'une facette est couverte sans preuve
  dans l'état fourni.
- Si aucune recherche supplémentaire n'est utile, choisis abstain.
- Ne dépasse pas le budget d'itérations.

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
    "reason": "All facets are sufficiently covered"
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
    """Extrait un objet JSON même si le LLM ajoute des balises Markdown."""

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
    """Demande au LLM de proposer une action, sans exécuter d'outil."""

    def __init__(self, model):
        self.model = model

    def __call__(
        self,
        state: AdaptiveRAGState,
        allowed_tools: list[str],
    ) -> RetrievalAction:

        prompt = build_decision_prompt(
            state,
            allowed_tools,
        )

        response = self.model.invoke(prompt)

        content = (
            response.content
            if hasattr(response, "content")
            else str(response)
        )

        data = extract_json_object(str(content))

        # Validation stricte de la décision avec Pydantic.
        action = RetrievalAction.model_validate(data)

        # Vérification supplémentaire de l'autorisation de l'outil.
        if (
            action.action == "retrieve"
            and action.tool not in allowed_tools
        ):
            raise ValueError(
                f"Outil non autorisé : {action.tool}"
            )

        return action


class ScriptedPolicy:
    """Politique déterministe pour tester le moteur sans appeler un LLM."""

    def __init__(self, decisions: list[dict]):
        self.decisions = list(decisions)
        self.calls = 0

    def __call__(
        self,
        state: AdaptiveRAGState,
        allowed_tools: list[str],
    ) -> RetrievalAction:

        self.calls += 1

        if not self.decisions:
            return RetrievalAction(
                action="abstain",
                reason="No scripted decision remains.",
            )

        data = self.decisions.pop(0)
        action = RetrievalAction.model_validate(data)

        if (
            action.action == "retrieve"
            and action.tool not in allowed_tools
        ):
            raise ValueError(
                f"Outil non autorisé : {action.tool}"
            )

        return action
