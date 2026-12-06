
import json


CANDIDATE_PERSPECTIVES = {
    1: (
        "Organisation centrée sur les Research Questions : "
        "construire une progression logique entre les questions."
    ),
    2: (
        "Organisation thématique et comparative : "
        "regrouper les résultats qui peuvent être comparés "
        "et mettre en évidence leurs différences."
    ),
    3: (
        "Organisation transversale : "
        "identifier les relations entre les questions, "
        "les résultats communs, les complémentarités "
        "et les éventuelles contradictions."
    ),
}


def _serialize(value):
    """
    Convertit les objets Pydantic ou les dictionnaires
    en structures compatibles avec JSON.
    """

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    if isinstance(value, dict):
        return value

    if isinstance(value, list):
        return [_serialize(item) for item in value]

    return value


def build_tot_planning_prompt(
    objective: str,
    questions: list,
    evidence_catalog: list,
    candidate_number: int,
) -> str:
    """
    Construit le prompt de génération d'un candidat ToT.

    Toutes les Research Questions et toutes les preuves
    disponibles sont transmises dans un seul prompt.

    Le Planner sera appelé trois fois pour obtenir
    trois plans alternatifs.
    """

    if candidate_number not in CANDIDATE_PERSPECTIVES:
        raise ValueError(
            "candidate_number doit être compris entre 1 et 3."
        )

    if not questions:
        raise ValueError(
            "Au moins une Research Question est nécessaire."
        )

    if not evidence_catalog:
        raise ValueError(
            "Le catalogue des preuves ne peut pas être vide."
        )

    questions_data = _serialize(questions)
    evidence_data = _serialize(evidence_catalog)

    perspective = CANDIDATE_PERSPECTIVES[candidate_number]

    return f"""
You are an expert scientific writing planner specialized
in Systematic Literature Reviews (SLR).

Your task is to construct ONE complete global writing plan
for the entire literature review.

RESEARCH OBJECTIVE:
{objective}

ALL APPROVED RESEARCH QUESTIONS:
{json.dumps(questions_data, ensure_ascii=False, indent=2)}

AVAILABLE EVIDENCE CATALOG:
{json.dumps(evidence_data, ensure_ascii=False, indent=2)}

EXACT AUTHORIZED EVIDENCE IDS (copy these IDs verbatim):
{json.dumps([item["id"] for item in evidence_data], ensure_ascii=False)}

CANDIDATE NUMBER:
{candidate_number}

PLANNING PERSPECTIVE:
{perspective}

IMPORTANT:
You are generating candidate {candidate_number} out of three
alternative plans. Explore the assigned perspective while
respecting all scientific and evidence constraints.

PLANNING REQUIREMENTS:

1. GLOBAL PLANNING
- Consider ALL Research Questions together.
- Generate one global plan, not independent plans per question.
- The plan must address every approved Research Question.
- You may create synthesis steps involving multiple questions
  when scientifically justified.

2. EVIDENCE AUTHORIZATION
- Use ONLY evidence IDs present in the supplied catalog.
- Never invent evidence IDs, papers, findings or citations.
- Each step must reference the evidence IDs it actually needs.
- Do not assign a question's facets to individual chunks
  unless that relationship is explicitly provided in the catalog.

3. FACET COVERAGE
- Use the facets supplied for each Research Question.
- Organize steps so that the relevant available facets
  are addressed.
- Do not claim that missing facets are supported by evidence.
- Do not invent new facets.

4. STEP DESIGN
Each step must contain:
- A unique step ID.
- The Research Question IDs concerned.
- A clear scientific writing objective.
- The authorized evidence IDs to use.
- The required facets to address.
- Dependencies on previous steps, if necessary.
- A suitable mode:
  synthesis, comparison, limitations, or transversal.

5. DEPENDENCIES
- Dependencies must refer to existing earlier steps.
- Do not create circular dependencies.
- Use dependencies only when one step genuinely requires
  the result of another step.

6. SCIENTIFIC QUALITY
- Avoid redundant writing steps.
- Organize the plan in a coherent scientific progression.
- Distinguish findings, comparisons and limitations.
- Do not make conclusions that are unsupported by evidence.
- Preserve the distinction between evidence and interpretation.

7. OUTPUT FORMAT
Return a structured WritingPlanCandidate object.
IMPORTANT : respecte strictement le schéma JSON suivant.

Pour chaque étape :
- Utilise obligatoirement "question_ids", jamais "research_question_ids".
- "question_ids" doit être une liste d'identifiants de Research Questions.

Pour le candidat :
- "reasoning_summary" doit être une liste de chaînes de caractères.
- "explored_alternatives" doit être une liste de chaînes de caractères.
- "llm_calls" doit être un entier.

Ne retourne jamais une chaîne simple pour un champ qui attend une liste.
Ne retourne aucun champ supplémentaire.
Retourne uniquement un objet JSON valide.
The output must contain:
- strategy: "tot"
- objective
- steps
- reasoning_summary
- explored_alternatives
- llm_calls

Do not return Markdown.
Do not include explanations outside the structured output.
"""
