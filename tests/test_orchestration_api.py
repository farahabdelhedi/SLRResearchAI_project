from fastapi.testclient import TestClient

from slrresearch.api import main as api
from slrresearch.core.orchestration import (
    HumanApprovalStatus,
    OrchestrationStep,
    SLRExecutionStatus,
    SLRState,
)
from slrresearch.schemas.research_question import (
    ResearchQuestion,
    WorkflowOutcome,
)
from slrresearch.schemas.screening import ScreeningCriteria


QUESTIONS = [
    ResearchQuestion(
        identifier="RQ1",
        question="How are large language models applied in systematic reviews?",
    ),
    ResearchQuestion(
        identifier="RQ2",
        question="What methods evaluate their effectiveness and reliability?",
    ),
    ResearchQuestion(
        identifier="RQ3",
        question="What challenges limit their use in evidence synthesis?",
    ),
]


class StubOrchestrator:
    def run(self, state):
        state.research_question_outcome = WorkflowOutcome(
            status="accepted",
            text="\n".join(
                f"{question.identifier}. {question.question}"
                for question in QUESTIONS
            ),
            questions=QUESTIONS,
        )
        state.generated_questions = list(QUESTIONS)
        state.validated_questions = list(QUESTIONS)
        state.status = SLRExecutionStatus.WAITING_FOR_HUMAN
        state.next_step = OrchestrationStep.WAIT_FOR_HUMAN
        return state

    def resume(self, state):
        state.status = SLRExecutionStatus.IN_PROGRESS
        state.next_step = None
        return state


def setup_function():
    api._orchestration_sessions.clear()


def test_swagger_exposes_start_review_state_and_resume_routes(monkeypatch):
    monkeypatch.setattr(
        api,
        "_build_orchestrator",
        lambda state, request: StubOrchestrator(),
    )
    client = TestClient(api.app)

    openapi = client.get("/openapi.json").json()
    assert "/api/orchestration/start" in openapi["paths"]
    assert "/api/orchestration/{session_id}/questions/review" in openapi["paths"]
    assert "/api/orchestration/{session_id}/resume" in openapi["paths"]

    response = client.post(
        "/api/orchestration/start",
        json={
            "project_id": "test-project",
            "topic": "Large language models in systematic reviews",
            "objective": "Evaluate their use in evidence synthesis",
        },
    )
    assert response.status_code == 200
    state = response.json()
    assert state["status"] == "waiting_for_human"
    assert state["human_question_approval"] == "pending"
    session_id = state["session_id"]

    fetched = client.get(f"/api/orchestration/{session_id}")
    assert fetched.status_code == 200
    assert len(fetched.json()["validated_questions"]) == 3

    reviewed = client.post(
        f"/api/orchestration/{session_id}/questions/review",
        json={"approve": True},
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["human_question_approval"] == "approved"
    assert reviewed.json()["human_review_history"][0]["decision"] == "approved"

    resumed = client.post(f"/api/orchestration/{session_id}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "in_progress"


def test_orchestration_requires_explicit_human_approval(monkeypatch):
    monkeypatch.setattr(
        api,
        "_build_orchestrator",
        lambda state, request: StubOrchestrator(),
    )
    client = TestClient(api.app)
    started = client.post(
        "/api/orchestration/start",
        json={
            "project_id": "test-project",
            "topic": "Large language models in systematic reviews",
            "objective": "Evaluate their use in evidence synthesis",
        },
    ).json()

    assert started["approved_questions"] == []
    assert started["human_question_approval"] == "pending"

    resumed = client.post(
        f"/api/orchestration/{started['session_id']}/resume"
    )
    assert resumed.status_code == 409


def test_question_review_rejects_malformed_question_set(monkeypatch):
    monkeypatch.setattr(
        api,
        "_build_orchestrator",
        lambda state, request: StubOrchestrator(),
    )
    client = TestClient(api.app)
    started = client.post(
        "/api/orchestration/start",
        json={
            "project_id": "test-project",
            "topic": "Large language models in systematic reviews",
            "objective": "Evaluate their use in evidence synthesis",
        },
    ).json()

    response = client.post(
        f"/api/orchestration/{started['session_id']}/questions/review",
        json={
            "approve": True,
            "questions": [
                {
                    "identifier": "RQ1",
                    "question": "This is only one invalid question",
                }
            ],
        },
    )
    assert response.status_code == 422
    state = client.get(
        f"/api/orchestration/{started['session_id']}"
    ).json()
    assert state["human_question_approval"] == "pending"


def test_criteria_review_requires_human_action_then_records_approval():
    state = SLRState(
        project_id="test-project",
        topic="Large language models in systematic reviews",
        objective="Evaluate their use in evidence synthesis",
        current_step=OrchestrationStep.SCREENING_CRITERIA,
        status=SLRExecutionStatus.WAITING_FOR_HUMAN,
        screening_criteria=ScreeningCriteria(
            inclusion_criteria=["Studies use language models."],
            exclusion_criteria=["Studies do not concern evidence synthesis."],
        ),
        human_criteria_approval=HumanApprovalStatus.PENDING,
    )
    api._orchestration_sessions[state.session_id] = (
        state,
        StubOrchestrator(),
    )
    client = TestClient(api.app)

    pending = client.post(
        f"/api/orchestration/{state.session_id}/resume"
    )
    assert pending.status_code == 409

    reviewed = client.post(
        f"/api/orchestration/{state.session_id}/criteria/review",
        json={"approve": True},
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["human_criteria_approval"] == "approved"
    assert reviewed.json()["human_review_history"][0]["decision"] == "approved"
