
from pydantic import BaseModel, Field

from slrresearch.core.adaptive_rag.contracts import EvidenceFacet
from slrresearch.schemas.research_question import ResearchQuestion


class QuestionFacetGroup(BaseModel):
    """Facettes générées pour une question de recherche."""

    question_id: str
    facets: list[EvidenceFacet] = Field(min_length=1)


class FacetGenerationOutput(BaseModel):
    """Structure de sortie attendue du LLM."""

    groups: list[QuestionFacetGroup] = Field(min_length=1)


class FacetGenerationAgent:
    """
    Génère des facettes pertinentes pour chaque question de recherche.

    Toutes les questions sont traitées dans un seul appel au LLM.
    Chaque question possède ses propres facettes.
    """

    def __init__(self, model):
        self.model = model.with_structured_output(
            FacetGenerationOutput
        )

    def run(
        self,
        questions: list[ResearchQuestion],
    ) -> dict[str, list[EvidenceFacet]]:

        # 1. Validate input questions
        if not questions:
            raise ValueError(
                "Au moins une question est obligatoire."
            )

        question_ids = [
            question.identifier for question in questions
        ]

        if len(question_ids) != len(set(question_ids)):
            raise ValueError(
                "Les identifiants des questions doivent être uniques."
            )

        # 2. Prepare questions for the LLM
        questions_text = "\n".join(
            f"{question.identifier}: {question.question}"
            for question in questions
        )

        # 3. Prompt
        prompt = f"""
You are an expert in Systematic Literature Reviews (SLR),
scientific literature analysis, and information retrieval.

Your task is to identify the evidence facets needed to answer
each research question.

RESEARCH QUESTIONS:
{questions_text}

WHAT IS AN EVIDENCE FACET?

An evidence facet represents an important dimension,
concept, or aspect that must be investigated to answer
a specific research question.

Each facet must contain:
- id: a unique identifier within its question.
- label: a short name describing the dimension.
- keywords: a list of relevant scientific terms.
- query_hint: a concise search hint describing what to retrieve.

IMPORTANT INSTRUCTIONS:

1. Analyze each research question independently.

2. Generate a separate list of facets for every question.

3. Identify only the dimensions that are genuinely necessary
   to answer the corresponding question.

4. Do not generate generic or artificial dimensions.

5. Do not automatically add dimensions such as:
   - Study Design
   - Population Focus
   - Outcome Measures
   unless they are explicitly relevant to the question.

6. Each facet must represent a distinct aspect.
   Avoid redundant or overlapping facets.

7. For each facet, provide approximately 3 to 6 concise,
   meaningful keywords.

8. Keywords must be scientifically relevant and useful
   for retrieving information from scientific articles.

9. Include relevant synonyms or alternative terminology
   when useful for literature retrieval.

10. The query_hint must be a concise natural-language
    retrieval hint. Do not construct a complex Boolean query.

11. Generate a reasonable number of facets according
    to the complexity of each question.
    Do not force the same number of facets for every question.

12. Use unique facet IDs within each question.
    Prefer IDs such as RQ1_F1, RQ1_F2, RQ2_F1.

13. Preserve EXACTLY the question identifiers provided:
    {", ".join(question_ids)}

14. Never invent, modify, or replace a question identifier.

15. Every question must have at least one facet.

Return the structured output only.
"""

        # 4. Invoke LLM once for all questions
        output = self.model.invoke(prompt)

        # 5. Validate generated question groups
        expected_ids = set(question_ids)

        received_ids = [
            group.question_id
            for group in output.groups
        ]

        if len(received_ids) != len(set(received_ids)):
            raise ValueError(
                "Le LLM a retourné plusieurs groupes pour une même question."
            )

        received_set = set(received_ids)

        unknown_ids = received_set - expected_ids
        missing_ids = expected_ids - received_set

        if unknown_ids:
            raise ValueError(
                f"Identifiants de questions inconnus : {unknown_ids}"
            )

        if missing_ids:
            raise ValueError(
                f"Questions sans facettes générées : {missing_ids}"
            )

        # 6. Build facets_by_question
        facets_by_question = {}

        for group in output.groups:

            facet_ids = [
                facet.id for facet in group.facets
            ]

            if len(facet_ids) != len(set(facet_ids)):
                raise ValueError(
                    f"IDs de facettes dupliqués pour {group.question_id}."
                )

            for facet in group.facets:

                if not facet.keywords:
                    raise ValueError(
                        f"La facette {facet.id} ne contient aucun mot-clé."
                    )

                if not facet.label.strip():
                    raise ValueError(
                        f"La facette {facet.id} possède un label vide."
                    )

                if not facet.query_hint.strip():
                    raise ValueError(
                        f"La facette {facet.id} possède un query_hint vide."
                    )

            facets_by_question[group.question_id] = group.facets

        return facets_by_question
