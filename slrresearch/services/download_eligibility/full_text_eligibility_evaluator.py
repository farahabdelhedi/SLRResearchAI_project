
from slrresearch.prompts.full_text_eligibility_prompts import (
    build_full_text_eligibility_prompt,
)
from slrresearch.schemas.download_eligibility import (
    FullTextEligibilityDecision,
)
from slrresearch.services.structured_output import (
    invoke_structured_output,
    output_repair_policy,
)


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

        def validate_decision(
            decision: FullTextEligibilityDecision,
        ) -> None:
            if decision.paper_id != paper_id:
                raise ValueError(
                    "L'identifiant de l'article retourné par le LLM "
                    "ne correspond pas à l'article évalué."
                )

        with output_repair_policy(True):
            return invoke_structured_output(
                model=self.model,
                messages=messages,
                output_schema=FullTextEligibilityDecision,
                provider=self.provider,
                output_validator=validate_decision,
                repair_all_validation_errors=True,
            )
