
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from slrresearch.prompts.llm_screening_prompts import (
    build_llm_screening_prompt,
)

from slrresearch.schemas.screening import (
    ScreeningCriteria,
    LLMScreeningDecision,
)

from slrresearch.core.react.contracts import PaperRecord

from slrresearch.services.structured_output import (
    StructuredOutputValidationError,
    invoke_structured_output,
)


class LLMScreeningAgent:
    """
    Agent responsable de l'analyse approfondie
    des articles scientifiques par un LLM.
    """

    def __init__(self, model, provider: str = "demo"):
        self.model = model
        self.provider = provider

    def analyze(
        self,
        paper: PaperRecord,
        criteria: ScreeningCriteria,
    ) -> LLMScreeningDecision:
        """
        Analyse un article selon les critères approuvés.

        Le LLM évalue chaque critère individuellement,
        fournit des preuves et retourne une décision globale.
        """

        # 1. Construire le prompt.
        prompt = build_llm_screening_prompt(
            paper=paper,
            criteria=criteria,
        )

        # 2. Envoyer le prompt au LLM.
        try:
            decision = invoke_structured_output(
                model=self.model,
                messages=[
                    HumanMessage(content=prompt)
                ],
                output_schema=LLMScreeningDecision,
                provider=self.provider,
            )
        except (StructuredOutputValidationError, ValidationError):
            raise
        except Exception as error:
            raise RuntimeError(
                f"Échec de l'analyse LLM de l'article {paper.id}."
            ) from error

        # 7. Vérifier que la décision concerne le bon article.
        if decision.paper_id != paper.id:
            raise ValueError(
                "L'identifiant de l'article retourné par le LLM "
                "ne correspond pas à l'article analysé."
            )

        # 8. Vérifier que tous les critères ont été évalués.
        expected_criteria = (
            criteria.inclusion_criteria
            + criteria.exclusion_criteria
        )

        assessed_criteria = [
            assessment.criterion
            for assessment in decision.criterion_assessments
        ]
        if (
            len(assessed_criteria) != len(expected_criteria)
            or len(set(assessed_criteria)) != len(assessed_criteria)
            or set(assessed_criteria) != set(expected_criteria)
        ):
            raise ValueError(
                "Le LLM doit évaluer chaque critère approuvé "
                "exactement une fois."
            )

        assessments_by_criterion = {
            assessment.criterion: assessment
            for assessment in decision.criterion_assessments
        }
        decision.criterion_assessments = [
            assessments_by_criterion[criterion]
            for criterion in expected_criteria
        ]

        # 9. Retourner la décision validée.
        return decision
