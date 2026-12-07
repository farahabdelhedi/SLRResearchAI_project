import json
from types import SimpleNamespace

import pytest

from slrresearch.services.download_eligibility import (
    full_text_eligibility_evaluator as evaluator_module,
)
from slrresearch.services.download_eligibility.full_text_eligibility_evaluator import (
    FullTextEligibilityEvaluator,
)
from slrresearch.services.structured_output import (
    StructuredOutputValidationError,
)


class SequenceModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return SimpleNamespace(content=self.responses.pop(0))


@pytest.fixture
def evaluator():
    return FullTextEligibilityEvaluator(model=object())


@pytest.fixture
def valid_decision():
    return {
        "paper_id": "paper-001",
        "decision": "include",
        "confidence": 0.95,
        "criterion_assessments": [],
        "reasons": ["The study satisfies the inclusion criteria."],
        "evidence": ["Machine learning was used in the study."],
        "needs_human_review": False,
    }


def use_test_prompt(monkeypatch):
    monkeypatch.setattr(
        evaluator_module,
        "build_full_text_eligibility_prompt",
        lambda **kwargs: "Evaluate this article.",
    )


def test_evaluate_returns_valid_decision(
    evaluator, valid_decision, monkeypatch
):
    use_test_prompt(monkeypatch)
    model = SequenceModel([json.dumps(valid_decision)])
    evaluator.model = model

    result = evaluator.evaluate(
        paper_id="paper-001",
        title="Machine Learning Study",
        full_text="Full article text...",
        inclusion_criteria=["Uses machine learning"],
        exclusion_criteria=[],
    )

    assert result.paper_id == "paper-001"
    assert result.decision == "include"
    assert len(model.prompts) == 1


def test_evaluate_rejects_empty_full_text(evaluator):
    with pytest.raises(ValueError, match="texte intégral"):
        evaluator.evaluate(
            paper_id="paper-001",
            title="Study",
            full_text="   ",
            inclusion_criteria=["Uses machine learning"],
            exclusion_criteria=[],
        )


def test_evaluate_rejects_empty_inclusion_criteria(evaluator):
    with pytest.raises(ValueError, match="critères d'inclusion"):
        evaluator.evaluate(
            paper_id="paper-001",
            title="Study",
            full_text="Full article text",
            inclusion_criteria=[],
            exclusion_criteria=[],
        )


def test_evaluate_repairs_invalid_json(evaluator, valid_decision, monkeypatch):
    use_test_prompt(monkeypatch)
    model = SequenceModel([
        "not valid json",
        json.dumps(valid_decision),
    ])
    evaluator.model = model

    result = evaluator.evaluate(
        paper_id="paper-001",
        title="Machine Learning Study",
        full_text="Full article text...",
        inclusion_criteria=["Uses machine learning"],
        exclusion_criteria=[],
    )

    assert result.paper_id == "paper-001"
    assert result.decision == "include"
    assert len(model.prompts) == 2
    assert "Candidate response" in model.prompts[1]


def test_evaluate_repairs_schema_validation_errors(
    evaluator, valid_decision, monkeypatch
):
    use_test_prompt(monkeypatch)
    invalid_decision = {**valid_decision, "decision": "includee"}
    model = SequenceModel([
        json.dumps(invalid_decision),
        json.dumps(valid_decision),
    ])
    evaluator.model = model

    result = evaluator.evaluate(
        paper_id="paper-001",
        title="Study",
        full_text="Full article text",
        inclusion_criteria=["Uses machine learning"],
        exclusion_criteria=[],
    )

    assert result.decision == "include"
    assert len(model.prompts) == 2


def test_evaluate_repairs_mismatched_paper_id(
    evaluator, valid_decision, monkeypatch
):
    use_test_prompt(monkeypatch)
    invalid_decision = {**valid_decision, "paper_id": "another-paper"}
    model = SequenceModel([
        json.dumps(invalid_decision),
        json.dumps(valid_decision),
    ])
    evaluator.model = model

    result = evaluator.evaluate(
        paper_id="paper-001",
        title="Study",
        full_text="Full article text",
        inclusion_criteria=["Uses machine learning"],
        exclusion_criteria=[],
    )

    assert result.paper_id == "paper-001"
    assert len(model.prompts) == 2


def test_evaluate_preserves_error_after_failed_repair(
    evaluator, monkeypatch
):
    use_test_prompt(monkeypatch)
    evaluator.model = SequenceModel(["not JSON", "still not JSON"])

    with pytest.raises(
        StructuredOutputValidationError,
        match="réparation",
    ):
        evaluator.evaluate(
            paper_id="paper-001",
            title="Study",
            full_text="Full article text",
            inclusion_criteria=["Uses machine learning"],
            exclusion_criteria=[],
        )
