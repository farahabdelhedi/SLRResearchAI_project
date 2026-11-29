
import json
import re

from pydantic import ValidationError

from slrresearch.prompts.full_text_eligibility_prompts import (
    build_full_text_eligibility_prompt,
)
from slrresearch.schemas.download_eligibility import (
    FullTextEligibilityDecision,
)
from slrresearch.services.llm_service import invoke_model


class FullTextEligibilityEvaluator:
    """
    Évalue l'éligibilité d'un article à partir de son texte intégral
    et des critères de screening déjà approuvés.
    """

    def __init__(self, model, provider: str = "demo"):
        self.model = model
        self.provider = provider

    def evaluate(
        self,
        paper_id: str,
        title: str,
        full_text: str,
        inclusion_criteria: list[str],
        exclusion_criteria: list[str],
    ) -> FullTextEligibilityDecision:

        if not full_text or not full_text.strip():
            raise ValueError("Le texte intégral de l'article est vide.")

        if not inclusion_criteria:
            raise ValueError("Les critères d'inclusion sont obligatoires.")
        if any(not criterion.strip() for criterion in exclusion_criteria):
            raise ValueError("Les critères d'exclusion ne doivent pas être vides.")
        messages = build_full_text_eligibility_prompt(
            paper_id=paper_id,
            title=title,
            full_text=full_text,
            inclusion_criteria=inclusion_criteria,
            exclusion_criteria=exclusion_criteria,
        )

        response = invoke_model(
            model=self.model,
            messages=messages,
            provider=self.provider,
        )

        content = self._clean_json_response(response.content)

        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Le LLM n'a pas retourné un JSON valide."
            ) from exc

        try:
            decision = FullTextEligibilityDecision.model_validate(data)
        except ValidationError as exc:
            raise ValueError(
                "La décision retournée par le LLM ne respecte pas "
                "le schéma FullTextEligibilityDecision."
            ) from exc

        if decision.paper_id != paper_id:
            raise ValueError(
                "L'identifiant de l'article retourné par le LLM "
                "ne correspond pas à l'article évalué."
            )

        return decision

    @staticmethod
    def _clean_json_response(content: str) -> str:
        """
        Retire les éventuelles balises Markdown autour du JSON.
        """
        content = content.strip()

        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE,
        )
        content = re.sub(r"\s*```$", "", content)

        return content.strip()
