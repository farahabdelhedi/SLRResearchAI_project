
import json
from types import SimpleNamespace

import pytest

from slrresearch.agents.writing_agent import WritingAgent
from slrresearch.schemas.writing_plan import (
    WritingPlanCandidate,
    WritingPlanStep,
)


@pytest.fixture
def agent():
    return WritingAgent(model=None)


# ============================================================
# 1. JSON extraction
# ============================================================

def test_extract_json_from_markdown(agent):
    content = """
    Voici le résultat :

    ```json
    {"strategy": "tot", "steps": []}
    ```
    """

    result = agent._extract_json(content)

    assert result["strategy"] == "tot"
    assert result["steps"] == []


def test_extract_json_invalid_content(agent):
    with pytest.raises(ValueError):
        agent._extract_json("Aucun JSON dans cette réponse.")


# ============================================================
# 2. Plan normalization
# ============================================================

def test_normalize_plan_data(agent):
    data = {
        "steps": [
            {
                "id": "S1",
                "research_question_ids": ["RQ1"],
            }
        ],
        "reasoning_summary": "Plan adapté",
        "explored_alternatives": None,
    }

    result = agent._normalize_plan_data(data)

    assert result["steps"][0]["question_ids"] == ["RQ1"]
    assert "research_question_ids" not in result["steps"][0]
    assert result["reasoning_summary"] == ["Plan adapté"]
    assert result["explored_alternatives"] == []
    assert result["llm_calls"] == 1


def test_normalize_plan_data_rejects_invalid_steps(agent):
    data = {
        "steps": "invalid",
    }

    with pytest.raises(ValueError):
        agent._normalize_plan_data(data)


# ============================================================
# 3. Evidence catalog
# ============================================================

def test_normalize_evidence_catalog(agent):
    catalog = [
        {"id": "paper_001", "content": "Evidence 1"},
        {"id": "paper_002", "content": "Evidence 2"},
    ]

    result = agent._normalize_evidence_catalog(catalog)

    assert len(result) == 2
    assert result[0]["id"] == "paper_001"
    assert result[1]["id"] == "paper_002"


def test_normalize_evidence_catalog_rejects_duplicate_ids(agent):
    catalog = [
        {"id": "paper_001"},
        {"id": "paper_001"},
    ]

    with pytest.raises(ValueError, match="dupliqué"):
        agent._normalize_evidence_catalog(catalog)


def test_normalize_evidence_catalog_rejects_missing_id(agent):
    catalog = [
        {"content": "Evidence without ID"},
    ]

    with pytest.raises(ValueError, match="identifiant"):
        agent._normalize_evidence_catalog(catalog)


# ============================================================
# 4. Evidence ID normalization
# ============================================================

def test_normalize_candidate_evidence_ids_case_insensitive(agent):
    data = {
        "steps": [
            {
                "evidence_ids": ["PAPER_001"],
            }
        ]
    }

    catalog = [
        {"id": "paper_001"},
    ]

    result = agent._normalize_candidate_evidence_ids(
        data,
        catalog,
    )

    assert result["steps"][0]["evidence_ids"] == ["paper_001"]


def test_normalize_candidate_evidence_ids_keeps_unknown_ids(agent):
    data = {
        "steps": [
            {
                "evidence_ids": ["unknown_paper"],
            }
        ]
    }

    catalog = [
        {"id": "paper_001"},
    ]

    result = agent._normalize_candidate_evidence_ids(
        data,
        catalog,
    )

    assert result["steps"][0]["evidence_ids"] == ["unknown_paper"]


def test_normalize_candidate_evidence_ids_does_not_guess_ambiguous_ids(agent):
    data = {
        "steps": [
            {
                "evidence_ids": ["PAPER_001"],
            }
        ]
    }

    catalog = [
        {"id": "paper_001"},
        {"id": "Paper_001"},
    ]

    result = agent._normalize_candidate_evidence_ids(
        data,
        catalog,
    )

    assert result["steps"][0]["evidence_ids"] == ["PAPER_001"]


def test_generate_candidate_retries_with_authorized_ids(agent, monkeypatch):
    responses = iter(
        [
            {
                "strategy": "tot",
                "objective": "Analyze the evidence.",
                "steps": [
                    {
                        "id": "S1",
                        "question_ids": ["RQ1"],
                        "objective": "Synthesize the evidence.",
                        "evidence_ids": ["RQ1::paper_002::chunk_999"],
                    }
                ],
            },
            {
                "strategy": "tot",
                "objective": "Analyze the evidence.",
                "steps": [
                    {
                        "id": "S1",
                        "question_ids": ["RQ1"],
                        "objective": "Synthesize the evidence.",
                        "evidence_ids": ["RQ1::PAPER_002::CHUNK_002"],
                    }
                ],
            },
        ]
    )
    prompts = []

    def invoke_json(**kwargs):
        prompts.append(kwargs["user_prompt"])
        return next(responses)

    monkeypatch.setattr(agent, "_invoke_json", invoke_json)

    candidate = agent._generate_candidate(
        objective="Analyze the evidence.",
        questions=[{"identifier": "RQ1"}],
        evidence_catalog=[
            {
                "id": "RQ1::PAPER_002::CHUNK_002",
                "question_id": "RQ1",
                "paper_id": "PAPER_002",
                "chunk_id": "CHUNK_002",
            }
        ],
        candidate_number=1,
    )

    assert candidate.steps[0].evidence_ids == [
        "RQ1::PAPER_002::CHUNK_002"
    ]
    assert len(prompts) == 2
    assert "chunk_999" in prompts[1]
    assert "RQ1::PAPER_002::CHUNK_002" in prompts[1]


def test_generate_candidate_repairs_missing_objective_and_invalid_mode(agent):
    invalid_candidate = {
        "strategy": "tot",
        "objective": "Analyze the evidence.",
        "steps": [
            {
                "id": "S1",
                "question_ids": ["RQ1"],
                "evidence_ids": ["E1"],
                "mode": "identification",
            }
        ],
    }
    valid_candidate = {
        "strategy": "tot",
        "objective": "Analyze the evidence.",
        "steps": [
            {
                "id": "S1",
                "question_ids": ["RQ1"],
                "objective": "Synthesize the evidence.",
                "evidence_ids": ["E1"],
                "mode": "synthesis",
            }
        ],
    }

    class SequenceModel:
        def __init__(self):
            self.responses = [invalid_candidate, valid_candidate]
            self.messages = []

        def invoke(self, messages):
            self.messages.append(messages)
            return SimpleNamespace(
                content=json.dumps(self.responses.pop(0))
            )

    model = SequenceModel()
    agent.model = model

    candidate = agent._generate_candidate(
        objective="Analyze the evidence.",
        questions=[{"identifier": "RQ1"}],
        evidence_catalog=[{"id": "E1"}],
        candidate_number=1,
    )

    assert candidate.steps[0].objective == "Synthesize the evidence."
    assert candidate.steps[0].mode == "synthesis"
    assert len(model.messages) == 2


def test_generate_candidate_retries_with_only_available_facets(
    agent, monkeypatch
):
    responses = iter(
        [
            {
                "strategy": "tot",
                "objective": "Analyze the evidence.",
                "steps": [
                    {
                        "id": "S1",
                        "question_ids": ["RQ1"],
                        "objective": "Describe benefits.",
                        "evidence_ids": ["E1"],
                        "required_facets": ["benefits"],
                    }
                ],
            },
            {
                "strategy": "tot",
                "objective": "Analyze the evidence.",
                "steps": [
                    {
                        "id": "S1",
                        "question_ids": ["RQ1"],
                        "objective": "Describe applications.",
                        "evidence_ids": ["E1"],
                        "required_facets": ["applications"],
                    }
                ],
            },
        ]
    )
    prompts = []

    def invoke_json(**kwargs):
        prompts.append(kwargs["user_prompt"])
        return next(responses)

    monkeypatch.setattr(agent, "_invoke_json", invoke_json)

    candidate = agent._generate_candidate(
        objective="Analyze the evidence.",
        questions=[{"identifier": "RQ1"}],
        evidence_catalog=[{"id": "E1"}],
        candidate_number=1,
        available_facets_by_question={"RQ1": {"applications"}},
    )

    assert candidate.steps[0].required_facets == ["applications"]
    assert len(prompts) == 2
    assert '"RQ1": [' in prompts[0]
    assert '"applications"' in prompts[0]
    assert "unavailable facets by step" in prompts[1]
    assert '"benefits"' in prompts[1]


def test_replan_normalizes_evidence_ids(agent, monkeypatch):
    monkeypatch.setattr(
        agent,
        "_invoke_json",
        lambda **kwargs: {
            "strategy": "tot",
            "objective": "Analyze the evidence.",
            "steps": [
                {
                    "id": "S1",
                    "question_ids": ["RQ1"],
                    "objective": "Synthesize the evidence.",
                    "evidence_ids": ["rq1::paper_002::chunk_002"],
                }
            ],
        },
    )

    evidence_catalog = [
        {
            "id": "RQ1::PAPER_002::CHUNK_002",
            "question_id": "RQ1",
            "paper_id": "PAPER_002",
            "chunk_id": "CHUNK_002",
        }
    ]
    current_plan = WritingPlanCandidate(
        objective="Analyze the evidence.",
        steps=[
            WritingPlanStep(
                id="S1",
                question_ids=["RQ1"],
                objective="Synthesize the evidence.",
                evidence_ids=[evidence_catalog[0]["id"]],
            )
        ],
    )

    replanned = agent._replan(
        objective="Analyze the evidence.",
        questions=[{"identifier": "RQ1", "question": "Question"}],
        evidence_catalog=evidence_catalog,
        current_plan=current_plan,
        failed_step=current_plan.steps[0],
        completed_steps=set(),
        missing_facets=[],
    )

    assert replanned.steps[0].evidence_ids == [
        "RQ1::PAPER_002::CHUNK_002"
    ]


# ============================================================
# 5. Writing step validation
# ============================================================

def test_run_step_accepts_valid_result(agent, monkeypatch):
    step = WritingPlanStep(
        id="S1",
        question_ids=["RQ1"],
        objective="Analyze the selected technologies",
        evidence_ids=["paper_001"],
        required_facets=["performance", "limitations"],
    )

    selected_evidence = [
        {
            "id": "paper_001",
            "content": "Scientific evidence",
        }
    ]

    response = {
        "step_id": "S1",
        "status": "success",
        "content": "The technology improves performance [[paper_001]].",
        "citations": ["paper_001"],
        "covered_facets": ["performance"],
        "missing_facets": [],
        "explanation": "Evidence supports the statement.",
    }

    monkeypatch.setattr(
        agent,
        "_invoke_json",
        lambda **kwargs: response,
    )

    result = agent._run_step(
        step=step,
        selected_evidence=selected_evidence,
        completed_results={},
        questions_by_id={
            "RQ1": {
                "identifier": "RQ1",
                "question": "What are the technologies?",
            }
        },
    )

    assert result.step_id == "S1"
    assert result.status == "insufficient_evidence"
    assert result.covered_facets == ["performance"]
    assert result.missing_facets == ["limitations"]


def test_run_step_rejects_unknown_citations(agent, monkeypatch):
    step = WritingPlanStep(
        id="S1",
        question_ids=["RQ1"],
        objective="Analyze technologies",
        evidence_ids=["paper_001"],
    )

    response = {
        "step_id": "S1",
        "status": "success",
        "content": "Some result [[unknown_paper]].",
        "citations": ["unknown_paper"],
        "covered_facets": [],
        "missing_facets": [],
        "explanation": "Test",
    }

    monkeypatch.setattr(
        agent,
        "_invoke_json",
        lambda **kwargs: response,
    )

    with pytest.raises(ValueError, match="non autorisées"):
        agent._run_step(
            step=step,
            selected_evidence=[
                {"id": "paper_001"}
            ],
            completed_results={},
            questions_by_id={
                "RQ1": {"identifier": "RQ1"}
            },
        )


def test_run_step_rejects_success_without_citations(agent, monkeypatch):
    step = WritingPlanStep(
        id="S1",
        question_ids=["RQ1"],
        objective="Analyze technologies",
        evidence_ids=["paper_001"],
    )

    response = {
        "step_id": "S1",
        "status": "success",
        "content": "A scientific conclusion without citation.",
        "citations": [],
        "covered_facets": [],
        "missing_facets": [],
        "explanation": "Test",
    }

    monkeypatch.setattr(
        agent,
        "_invoke_json",
        lambda **kwargs: response,
    )

    with pytest.raises(ValueError, match="aucune référence"):
        agent._run_step(
            step=step,
            selected_evidence=[
                {"id": "paper_001"}
            ],
            completed_results={},
            questions_by_id={
                "RQ1": {"identifier": "RQ1"}
            },
        )


# ============================================================
# 6. Main input validation
# ============================================================

def test_run_rejects_empty_objective(agent):
    with pytest.raises(ValueError, match="objectif"):
        agent.run(
            objective=" ",
            questions=[{"identifier": "RQ1"}],
            evidence_catalog=[{"id": "paper_001"}],
        )


def test_run_rejects_empty_questions(agent):
    with pytest.raises(ValueError, match="Research Question"):
        agent.run(
            objective="Analyze technologies",
            questions=[],
            evidence_catalog=[{"id": "paper_001"}],
        )
