from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from slrresearch.schemas.screening import ScreeningCriteria
from slrresearch.services.structured_output import (
    StructuredOutputValidationError,
    invoke_structured_output,
    output_repair_policy,
)


VALID_CRITERIA_JSON = """
{
  "inclusion_criteria": ["Studies analyze systematic reviews."],
  "exclusion_criteria": ["Studies are unrelated to the research objective."]
}
"""


class SequenceModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(content=response)


def test_valid_output_is_validated_without_repair():
    model = SequenceModel([VALID_CRITERIA_JSON])

    result = invoke_structured_output(
        model=model,
        messages="Generate criteria.",
        output_schema=ScreeningCriteria,
    )

    assert result.inclusion_criteria == [
        "Studies analyze systematic reviews."
    ]
    assert len(model.prompts) == 1


def test_invalid_json_gets_one_repair_and_is_revalidated():
    model = SequenceModel(["Not JSON", VALID_CRITERIA_JSON])

    with output_repair_policy(True):
        result = invoke_structured_output(
            model=model,
            messages="Generate criteria.",
            output_schema=ScreeningCriteria,
        )

    assert isinstance(result, ScreeningCriteria)
    assert len(model.prompts) == 2
    assert "Candidate response" in model.prompts[1]
    assert (
        "ScreeningCriteria" in model.prompts[1]
        or "inclusion_criteria" in model.prompts[1]
    )


def test_invalid_repair_is_reported_with_original_output():
    model = SequenceModel(["Not JSON", "Still not JSON"])

    with output_repair_policy(True):
        with pytest.raises(StructuredOutputValidationError) as raised:
            invoke_structured_output(
                model=model,
                messages="Generate criteria.",
                output_schema=ScreeningCriteria,
            )

    assert raised.value.raw_output == "Not JSON"
    assert raised.value.repair_attempts == 1
    assert "JSON valide" in str(raised.value)


def test_semantic_schema_failure_is_not_invented_or_repaired():
    model = SequenceModel([
        """
        {
          "inclusion_criteria": [],
          "exclusion_criteria": ["Studies are unrelated to the objective."]
        }
        """
    ])

    with pytest.raises(ValidationError):
        invoke_structured_output(
            model=model,
            messages="Generate criteria.",
            output_schema=ScreeningCriteria,
        )

    assert len(model.prompts) == 1


def test_model_service_failure_is_not_sent_to_output_repair():
    model = SequenceModel([RuntimeError("Ollama CUDA error")])

    with pytest.raises(RuntimeError, match="Ollama CUDA error"):
        invoke_structured_output(
            model=model,
            messages="Generate criteria.",
            output_schema=ScreeningCriteria,
        )

    assert len(model.prompts) == 1


def test_orchestration_can_defer_common_repair_until_final_worker_attempt():
    model = SequenceModel(["Not JSON"])

    with output_repair_policy(False):
        with pytest.raises(StructuredOutputValidationError) as raised:
            invoke_structured_output(
                model=model,
                messages="Generate criteria.",
                output_schema=ScreeningCriteria,
            )

    assert raised.value.repair_attempts == 0
    assert len(model.prompts) == 1


def test_common_repair_is_disabled_outside_orchestrated_final_attempt():
    model = SequenceModel(["Not JSON", VALID_CRITERIA_JSON])

    with pytest.raises(StructuredOutputValidationError) as raised:
        invoke_structured_output(
            model=model,
            messages="Generate criteria.",
            output_schema=ScreeningCriteria,
        )

    assert raised.value.repair_attempts == 0
    assert len(model.prompts) == 1
