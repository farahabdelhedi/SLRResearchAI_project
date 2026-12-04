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

    mandatory_rule = ""

    if must_retrieve:
        mandatory_rule = """
OBLIGATION ABSOLUE :
Aucun retrieval n'a encore été effectué.
Tu dois obligatoirement choisir l'action retrieve.
Les actions finish et abstain sont interdites.
"""

    return f"""
Tu pilotes un agent Adaptive RAG pour une revue systématique
de littérature scientifique.

Ton rôle est de choisir la prochaine action de retrieval.

QUESTION DE RECHERCHE :
{state.question}

ITÉRATION :
{state.iteration}/{state.max_iterations}

FACETTES COUVERTES :
{state.covered_facets}

FACETTES MANQUANTES :
{state.missing_facets}

DÉTAILS DES FACETTES MANQUANTES :
{facet_details or "Aucune facette manquante."}

NOMBRE DE CHUNKS DÉJÀ RÉCUPÉRÉS :
{len(state.selected_chunks)}

OUTILS AUTORISÉS :
{allowed_tools}

ACTIONS POSSIBLES :

1. retrieve :
   - Choisir lexical ou semantic.
   - Construire une query ciblée.
   - Utiliser les facettes manquantes pour construire la query.

2. finish :
   Terminer le processus de retrieval.

3. abstain :
   S'abstenir si aucune action utile ne peut être proposée.

RÈGLES :

- Tu choisis librement entre lexical et semantic.
- Tu peux réutiliser plusieurs fois le même outil.
- Tu peux changer de retriever entre deux itérations.
- Ne répète pas systématiquement la question initiale.
- Construis une query adaptée aux facettes manquantes.
- Si les facettes sont couvertes, tu peux choisir finish.
- Respecte le budget d'itérations.
- N'invente aucun outil.
- Pour retrieve, query doit être non vide.
- Pour finish et abstain, tool doit être null et query vide.

{mandatory_rule}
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