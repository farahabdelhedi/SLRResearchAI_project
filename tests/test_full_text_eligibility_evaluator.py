
import pytest
from types import SimpleNamespace

from slrresearch.services.download_eligibility import (
    full_text_eligibility_evaluator as evaluator_module,
)
from slrresearch.services.download_eligibility.full_text_eligibility_evaluator import (
    FullTextEligibilityEvaluator,
)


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


def test_evaluate_returns_valid_decision(
    evaluator, valid_decision, monkeypatch
):
    monkeypatch.setattr(
        evaluator_module,
        "build_full_text_eligibility_prompt",
        lambda **kwargs: [],
    )
    monkeypatch.setattr(
        evaluator_module,
        "invoke_model",
        lambda **kwargs: SimpleNamespace(
            content=__import__("json").dumps(valid_decision)
        ),
    )

    result = evaluator.evaluate(
        paper_id="paper-001",
        title="Machine Learning Study",
        full_text="Full article text...",
        inclusion_criteria=["Uses machine learning"],
        exclusion_criteria=[],
    )

    assert result.paper_id == "paper-001"
    assert result.decision == "include"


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


def test_evaluate_rejects_invalid_json(evaluator, monkeypatch):
    monkeypatch.setattr(
        evaluator_module,
        "build_full_text_eligibility_prompt",
        lambda **kwargs: [],
    )
    monkeypatch.setattr(
        evaluator_module,
        "invoke_model",
        lambda **kwargs: SimpleNamespace(content="not valid json"),
    )

    with pytest.raises(ValueError, match="JSON valide"):
        evaluator.evaluate(
            paper_id="paper-001",
            title="Study",
            full_text="Full article text",
            inclusion_criteria=["Uses machine learning"],
            exclusion_criteria=[],
        )


def test_evaluate_rejects_wrong_paper_id(
    evaluator, valid_decision, monkeypatch
):
    valid_decision["paper_id"] = "another-paper"

    monkeypatch.setattr(
        evaluator_module,
        "build_full_text_eligibility_prompt",
        lambda **kwargs: [],
    )
    monkeypatch.setattr(
        evaluator_module,
        "invoke_model",
        lambda **kwargs: SimpleNamespace(
            content=__import__("json").dumps(valid_decision)
        ),
    )

    with pytest.raises(ValueError, match="identifiant"):
        evaluator.evaluate(
            paper_id="paper-001",
            title="Study",
            full_text="Full article text",
            inclusion_criteria=["Uses machine learning"],
            exclusion_criteria=[],
        )
