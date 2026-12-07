
from slrresearch.prompts.technology_extraction_prompts import (
    build_technology_extraction_prompt
)
from slrresearch.schemas.query_construction import (
    TechnologyExtractionResult
)
from slrresearch.services.structured_output import invoke_structured_output


class TechnologyExtractionAgent:
    def __init__(self, model):
        self.model = model

    @staticmethod
    def _normalize_concepts(data: dict) -> dict:
        for category in (
            "technologies",
            "domain_concepts",
            "research_tasks",
        ):
            values = data.get(category)
            if not isinstance(values, list):
                continue

            cleaned_values = []
            seen = set()
            for value in values:
                if not isinstance(value, str):
                    cleaned_values.append(value)
                    continue
                value = " ".join(value.split()).strip()
                if not value:
                    continue
                normalized = value.casefold()
                if normalized not in seen:
                    cleaned_values.append(value)
                    seen.add(normalized)
            data[category] = cleaned_values
        return data

    @staticmethod
    def _validate_concepts(result: TechnologyExtractionResult) -> None:
        if not any([
            result.technologies,
            result.domain_concepts,
            result.research_tasks
        ]):
            raise ValueError(
                "Aucun concept pertinent n'a été extrait."
            )

    def extract(self, questions: list) -> TechnologyExtractionResult:
        if not questions:
            raise ValueError(
                "Au moins une Research Question approuvée est nécessaire."
            )

        prompt = build_technology_extraction_prompt(questions)

        result = invoke_structured_output(
            model=self.model,
            messages=prompt,
            output_schema=TechnologyExtractionResult,
            normalizer=self._normalize_concepts,
            output_validator=self._validate_concepts,
        )

        return result
