import json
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
            if state.trace else None
        ),
        "status": state.status,
    }



def build_decision_prompt(
    state: AdaptiveRAGState,
    allowed_tools: list[str],
    must_retrieve: bool = False,
) -> str:

    facet_details = "\n".join(
        (
            f"- id={facet.id}; "
            f"label={facet.label}; "
            f"mots-clés={facet.keywords}; "
            f"requête conseillée={facet.query_hint}"
        )
        for facet in state.facets
        if facet.id in state.missing_facets
    )

    last_trace = state.trace[-1] if state.trace else None

    last_retriever = (
        last_trace.tool if last_trace else None
    )

    last_query = (
        last_trace.query if last_trace else None
    )

    if must_retrieve:
        strategy = """
PREMIÈRE RECHERCHE OBLIGATOIRE :
- Aucun retrieval n'a encore été effectué.
- Choisis obligatoirement retrieve.
- Utilise lexical comme premier retriever si cet outil est disponible.
- Construis une requête à partir de la question de recherche.
"""

    elif state.retrieval_calls == 1 and state.missing_facets:
        strategy = """
STRATÉGIE APRÈS LA PREMIÈRE RECHERCHE :
- La première recherche lexicale a déjà été effectuée.
- Certaines facettes restent manquantes.
- Tu dois privilégier le retriever semantic.
- Construis une requête sémantique ciblée à partir des
  query_hint et des mots-clés des facettes manquantes.
- Ne répète pas simplement la requête lexicale précédente.
"""

    else:
        strategy = f"""
STRATÉGIE ADAPTATIVE :
- Tu as déjà effectué {state.retrieval_calls} recherches.
- Dernier retriever utilisé : {last_retriever}
- Dernière requête : {last_query}
- Facettes encore manquantes : {state.missing_facets}

Choisis entre lexical et semantic selon les besoins :

- semantic : pour rechercher des informations proches
  sémantiquement des facettes manquantes, même si les
  termes exacts ne sont pas présents.

- lexical : pour rechercher des termes, expressions
  ou mots-clés précis qui n'ont pas encore été couverts.

- Tu peux réutiliser un retriever si cela est pertinent.
- Évite de répéter une requête identique sans raison.
- Si une recherche précédente n'a apporté aucune nouvelle
  couverture, adapte la stratégie de recherche.
"""

    mandatory_rule = ""

    if must_retrieve:
        mandatory_rule = """
OBLIGATION ABSOLUE :
- L'action doit être retrieve.
- finish et abstain sont interdits.
"""

    return f"""
Tu es un expert en recherche documentaire scientifique
et en Adaptive RAG pour les revues systématiques de littérature.

Ta mission est de piloter la récupération adaptative
des passages scientifiques nécessaires pour répondre
à une question de recherche.

QUESTION DE RECHERCHE :
{state.question}

ITÉRATION :
{state.iteration}/{state.max_iterations}

NOMBRE DE RETRIEVALS EFFECTUÉS :
{state.retrieval_calls}

FACETTES COUVERTES :
{state.covered_facets}

FACETTES MANQUANTES :
{state.missing_facets}

DÉTAILS DES FACETTES MANQUANTES :
{facet_details or "Aucune facette manquante."}

NOMBRE DE CHUNKS UNIQUES DÉJÀ RÉCUPÉRÉS :
{len(state.selected_chunks)}

OUTILS AUTORISÉS :
{allowed_tools}

STRATÉGIE DE DÉCISION :
{strategy}

ACTIONS POSSIBLES :

1. retrieve :
   - Choisir lexical ou semantic.
   - Construire une requête ciblée.
   - Utiliser les facettes manquantes pour guider la recherche.

2. finish :
   - Terminer lorsque les facettes sont suffisamment couvertes
     ou qu'aucune recherche supplémentaire n'est utile.

3. abstain :
   - S'abstenir lorsqu'aucune recherche pertinente
     ne peut être proposée.

RÈGLES OBLIGATOIRES :

- N'utilise que les outils autorisés.
- Pour retrieve, tool doit être lexical ou semantic
  et query doit être non vide.
- Pour finish et abstain, tool doit être null
  et query doit être une chaîne vide.
- reason doit expliquer précisément la décision.
- Ne répète pas systématiquement la question initiale.
- Construis des requêtes ciblées sur les facettes manquantes.
- N'invente aucune information ni aucun outil.
- Respecte le budget d'itérations.

{mandatory_rule}

EXEMPLE DE DÉCISION SÉMANTIQUE :

{{
    "action": "retrieve",
    "tool": "semantic",
    "query": "human oversight quality control reproducibility",
    "reason": "La recherche lexicale précédente n'a pas couvert la facette human oversight. Une recherche sémantique ciblée est nécessaire."
}}

EXEMPLE DE DÉCISION TERMINALE :

{{
    "action": "finish",
    "tool": null,
    "query": "",
    "reason": "Les facettes pertinentes sont couvertes et aucune recherche supplémentaire n'est nécessaire."
}}
"""



def build_llm_decider(model) -> DecisionPolicy:
    """
    Construit un décideur LLM avec sortie structurée,
    selon le principe utilisé dans le TD06.
    """

    structured_model = model.with_structured_output(
        RetrievalAction
    )

    def decide(
        state: AdaptiveRAGState,
        allowed_tools: list[str],
        must_retrieve: bool = False,
    ) -> RetrievalAction:

        prompt = build_decision_prompt(
            state=state,
            allowed_tools=allowed_tools,
            must_retrieve=must_retrieve,
        )

        action = structured_model.invoke(prompt)

        action = RetrievalAction.model_validate(action)

        if (
            action.action == "retrieve"
            and action.tool not in allowed_tools
        ):
            raise ValueError(
                f"Outil non autorisé : {action.tool}"
            )

        if must_retrieve and action.action != "retrieve":
            raise ValueError(
                "La première décision doit être retrieve."
            )

        return action

    return decide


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

        if (
            action.action == "retrieve"
            and action.tool not in allowed_tools
        ):
            raise ValueError(
                f"Outil non autorisé : {action.tool}"
            )

        if must_retrieve and action.action != "retrieve":
            raise ValueError(
                "La décision forcée doit être retrieve."
            )

        return action