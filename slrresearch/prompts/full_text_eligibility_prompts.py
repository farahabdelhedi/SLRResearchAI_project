
import json


def build_full_text_eligibility_prompt(
    paper_id: str,
    title: str,
    full_text: str,
    inclusion_criteria: list[str],
    exclusion_criteria: list[str],
) -> str:
    """
    Construit le prompt pour évaluer l'éligibilité d'un article
    à partir de son texte intégral et des critères approuvés.
    """

    if not paper_id or not paper_id.strip():
        raise ValueError("L'identifiant de l'article est obligatoire.")

    if not full_text or not full_text.strip():
        raise ValueError("Le texte intégral est obligatoire.")

    if not inclusion_criteria:
        raise ValueError("Les critères d'inclusion sont obligatoires.")

    if not exclusion_criteria:
        raise ValueError("Les critères d'exclusion sont obligatoires.")

    inclusion_json = json.dumps(
        inclusion_criteria,
        ensure_ascii=False,
        indent=2,
    )

    exclusion_json = json.dumps(
        exclusion_criteria,
        ensure_ascii=False,
        indent=2,
    )

    return f"""
You are an expert in Systematic Literature Review (SLR) methodology.

Your task is to evaluate the eligibility of one scientific article
based on its full text and the approved inclusion and exclusion criteria.

ARTICLE ID:
{paper_id}

ARTICLE TITLE:
{title}

APPROVED INCLUSION CRITERIA:
{inclusion_json}

APPROVED EXCLUSION CRITERIA:
{exclusion_json}

FULL TEXT:
{full_text}

INSTRUCTIONS:

1. Evaluate the article against every inclusion criterion.

2. Evaluate the article against every exclusion criterion.

3. Do not create, modify, or interpret new eligibility criteria.

4. Assess each criterion using only information explicitly supported
   by the provided full text.

5. For each criterion, return:
   - criterion: the exact criterion being evaluated
   - status: satisfied, not_satisfied, or uncertain
   - evidence: a short exact quotation from the article
   - page_number: the page number if it can be identified, otherwise null
   - explanation: a concise explanation of the assessment

6. Never invent quotations, evidence, page numbers, or article facts.

7. If the text does not provide enough information to evaluate a
   criterion, use uncertain.

8. Do not consider a criterion satisfied merely because the article
   does not contradict it.

9. Decision rules:
   - exclude if at least one exclusion criterion is clearly satisfied
     or an essential inclusion criterion is clearly not satisfied.
   - include only if all inclusion criteria are satisfied and no
     exclusion criterion is satisfied.
   - uncertain if evidence is insufficient, ambiguous, or conflicting.

10. If the decision is uncertain, set needs_human_review to true.

11. Confidence must be a number between 0 and 1.

12. Reasons must explain the overall decision.

13. Evidence must contain short supporting quotations from the article.

Return ONLY a valid JSON object with this exact structure:

{{
    "paper_id": "{paper_id}",
    "decision": "include",
    "confidence": 0.85,
    "criterion_assessments": [
        {{
            "criterion": "Exact criterion from the approved list",
            "status": "satisfied",
            "evidence": "Short quotation from the article",
            "page_number": 5,
            "explanation": "Why this evidence satisfies the criterion"
        }}
    ],
    "reasons": [
        "Explanation of the overall eligibility decision"
    ],
    "evidence": [
        "Short quotation supporting the decision"
    ],
    "needs_human_review": false
}}
"""
