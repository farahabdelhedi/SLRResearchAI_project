
from slrresearch.prompts.screening_criteria_prompts import (
    build_screening_criteria_prompt,
)
from slrresearch.schemas.screening import ScreeningCriteria
from slrresearch.services.structured_output import invoke_structured_output


class CriteriaGenerationAgent:
    """
    Agent chargé de générer les critères d'inclusion et d'exclusion
    à partir de l'objectif de la SLR et des Research Questions approuvées.
    """

    def __init__(self, model, provider="demo"):
        self.model = model
        self.provider = provider

    def generate(
        self,
        objective: str,
        approved_questions: list,
    ) -> ScreeningCriteria:

        prompt = build_screening_criteria_prompt(
            objective=objective,
            approved_questions=approved_questions,
        )

        return invoke_structured_output(
            model=self.model,
            messages=prompt,
            output_schema=ScreeningCriteria,
            provider=self.provider,
        )
