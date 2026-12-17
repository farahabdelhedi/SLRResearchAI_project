import json
from types import SimpleNamespace

import pytest

from slrresearch.agents.llm_screening_agent import LLMScreeningAgent
from slrresearch.core.react.contracts import PaperRecord
from slrresearch.schemas.screening import ScreeningCriteria


class SequenceModel:
    def __init__(self, response):
        self.response = response

    def invoke(self, _messages):
        assert _messages
        return SimpleNamespace(content=json.dumps(self.response))


def screening_response(assessments):
    return {
        "paper_id": "paper-001",
        "decision": "include",
        "criterion_assessments": assessments,
        "confidence": 0.9,
        "reasons": ["The study addresses the topic."],
    }


def make_assessment(criterion):
    return {
        "criterion": criterion,
        "status": "satisfied",
        "evidence": "",
        "explanation": "The abstract supports this assessment.",
    }


def test_analyze_accepts_and_normalizes_reordered_criteria():
    criteria = ScreeningCriteria(
        inclusion_criteria=["Uses machine learning", "Network data"],
        exclusion_criteria=["Not about cyberattacks"],
    )
    model = SequenceModel(
        screening_response([
            make_assessment("Not about cyberattacks"),
            make_assessment("Network data"),
            make_assessment("Uses machine learning"),
        ])
    )
    agent = LLMScreeningAgent(model)
    paper = PaperRecord(
        id="paper-001",
        title="Machine Learning for Network Cyberattack Detection",
        source="OpenAlex",
    )

    decision = agent.analyze(paper, criteria)

    assert [item.criterion for item in decision.criterion_assessments] == [
        "Uses machine learning",
        "Network data",
        "Not about cyberattacks",
    ]


@pytest.mark.parametrize(
    "assessments",
    [
        [make_assessment("Uses machine learning")],
        [
            make_assessment("Uses machine learning"),
            make_assessment("Uses machine learning"),
            make_assessment("Not about cyberattacks"),
        ],
    ],
)
def test_analyze_rejects_missing_or_duplicate_criteria(assessments):
    criteria = ScreeningCriteria(
        inclusion_criteria=["Uses machine learning"],
        exclusion_criteria=["Not about cyberattacks"],
    )
    model = SequenceModel(screening_response(assessments))
    agent = LLMScreeningAgent(model)
    paper = PaperRecord(
        id="paper-001",
        title="Machine Learning for Network Cyberattack Detection",
        source="OpenAlex",
    )

    with pytest.raises(ValueError, match="chaque critère"):
        agent.analyze(paper, criteria)
