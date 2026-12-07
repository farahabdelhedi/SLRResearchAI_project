import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from slrresearch.api import main as api
from slrresearch.core.orchestration import (
    HumanApprovalStatus,
    OrchestrationError,
    OrchestrationStep,
    OutputValidationIssue,
    SLRExecutionStatus,
    SLRState,
    SupervisorDecision,
    SupervisorDecisionType,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.repositories.orchestration_repository import (
    OrchestrationSessionRepository,
)
from slrresearch.repositories.project_repository import ProjectRepository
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


class AsyncStubOrchestrator:
    def __init__(self, delay_seconds: float = 0.05):
        self.delay_seconds = delay_seconds
        self.on_state_change = None

    def _notify(self, state: SLRState) -> None:
        if self.on_state_change is not None:
            self.on_state_change(state)

    def run(self, state: SLRState) -> SLRState:
        state.status = SLRExecutionStatus.IN_PROGRESS
        state.current_step = OrchestrationStep.RESEARCH_QUESTIONS
        self._notify(state)
        time.sleep(self.delay_seconds)

        state.research_question_outcome = WorkflowOutcome(
            status="accepted",
            text="\n".join(f"{q.identifier}. {q.question}" for q in QUESTIONS),
            questions=QUESTIONS,
        )
        state.generated_questions = list(QUESTIONS)
        state.validated_questions = list(QUESTIONS)
        state.execution_history.append(
            WorkerExecutionResult(
                step=OrchestrationStep.RESEARCH_QUESTIONS,
                status=WorkerExecutionStatus.WAITING_FOR_HUMAN,
                message="Questions generated",
                metadata={"duration_seconds": self.delay_seconds},
            )
        )
        state.supervisor_decisions.append(
            SupervisorDecision(
                decision_type=SupervisorDecisionType.WAIT_FOR_HUMAN,
                current_step=OrchestrationStep.RESEARCH_QUESTIONS,
                next_step=OrchestrationStep.WAIT_FOR_HUMAN,
                reason="Research Questions require human approval.",
                preconditions=["questions_generated: satisfied"],
            )
        )
        state.status = SLRExecutionStatus.WAITING_FOR_HUMAN
        state.next_step = OrchestrationStep.WAIT_FOR_HUMAN
        self._notify(state)
        return state

    def resume(self, state: SLRState) -> SLRState:
        state.status = SLRExecutionStatus.IN_PROGRESS
        state.current_step = OrchestrationStep.QUERY_CONSTRUCTION
        self._notify(state)
        time.sleep(self.delay_seconds)
        state.completed_steps.append(OrchestrationStep.RESEARCH_QUESTIONS)
        state.status = SLRExecutionStatus.COMPLETED
        state.current_step = OrchestrationStep.FINISH
        state.next_step = OrchestrationStep.FINISH
        self._notify(state)
        return state


@pytest.fixture(autouse=True)
def isolated_repositories(tmp_path, monkeypatch):
    api._orchestration_sessions.clear()
    api._session_snapshots.clear()
    api._session_configs.clear()
    api._session_threads.clear()
    api._session_locks.clear()
    monkeypatch.setattr(
        api,
        "_orchestration_repository",
        OrchestrationSessionRepository(tmp_path / "sessions"),
    )
    monkeypatch.setattr(
        api,
        "_project_repository",
        ProjectRepository(tmp_path / "projects"),
    )
    yield
    api._orchestration_sessions.clear()
    api._session_snapshots.clear()
    api._session_configs.clear()
    api._session_threads.clear()
    api._session_locks.clear()


def test_start_without_project_id_creates_project_and_async_polling_completes(
    monkeypatch,
):
    monkeypatch.setattr(
        api,
        "_build_orchestrator",
        lambda state, request: AsyncStubOrchestrator(delay_seconds=0.05),
    )
    client = TestClient(api.app)

    response = client.post(
        "/api/orchestration/start?async_run=true",
        json={
            "topic": "LLMs in Systematic Reviews",
            "objective": "Synthesize empirical evidence on LLM screening",
            "context": "Computer science publications 2022-2026",
        },
    )
    assert response.status_code == 200
    started = response.json()
    assert started["project_id"]
    session_id = started["session_id"]

    # Poll until worker reaches WAITING_FOR_HUMAN
    deadline = time.time() + 2.0
    polled = started
    while time.time() < deadline:
        polled = client.get(f"/api/orchestration/{session_id}").json()
        if polled["status"] == "waiting_for_human":
            break
        time.sleep(0.02)

    assert polled["status"] == "waiting_for_human"
    assert len(polled["validated_questions"]) == 3

    sessions = client.get("/api/orchestration/sessions").json()
    assert any(item["session_id"] == session_id for item in sessions)

    trace = client.get(f"/api/orchestration/{session_id}/trace").json()
    assert trace["session_id"] == session_id
    assert any(
        ev["category"] == "orchestrator" for ev in trace["events"]
    )
    assert any(ev["category"] == "agent" for ev in trace["events"])


def test_session_persists_across_server_restart_and_reconstructs_orchestrator(
    monkeypatch,
):
    monkeypatch.setattr(
        api,
        "_build_orchestrator",
        lambda state, request: AsyncStubOrchestrator(delay_seconds=0.01),
    )
    client = TestClient(api.app)

    started = client.post(
        "/api/orchestration/start",
        json={
            "topic": "Automated SLR",
            "objective": "Evaluate multi-agent orchestration",
            "context": "Peer-reviewed benchmarks",
        },
    ).json()
    session_id = started["session_id"]

    # Simulate server restart by clearing all in-memory caches
    api._orchestration_sessions.clear()
    api._session_snapshots.clear()
    api._session_configs.clear()

    reloaded = client.get(f"/api/orchestration/{session_id}")
    assert reloaded.status_code == 200
    assert reloaded.json()["topic"] == "Automated SLR"
    assert reloaded.json()["status"] == "waiting_for_human"

    reviewed = client.post(
        f"/api/orchestration/{session_id}/questions/review",
        json={"approve": True},
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["human_question_approval"] == "approved"

    resumed = client.post(f"/api/orchestration/{session_id}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "completed"


def test_edit_questions_uses_workflow_repair_once_and_keeps_pending(
    monkeypatch,
):
    monkeypatch.setattr(
        api,
        "_build_orchestrator",
        lambda state, request: AsyncStubOrchestrator(delay_seconds=0.01),
    )
    repair_calls = []

    def fake_repair(text: str, error: str):
        repair_calls.append((text, error))
        return SimpleNamespace(
            content=(
                "RQ1. How do LLMs support automated literature screening accurately?\n"
                "RQ2. What evaluation metrics validate automated review reliability?\n"
                "RQ3. Which failure modes require human-in-the-loop supervision?"
            )
        )

    monkeypatch.setattr(api.research_question_agent, "repair", fake_repair)
    client = TestClient(api.app)

    started = client.post(
        "/api/orchestration/start",
        json={
            "topic": "LLM SLR",
            "objective": "Evaluate LLM reliability",
            "context": "Academic reviews",
        },
    ).json()
    session_id = started["session_id"]

    # Send malformed text so ResearchQuestionWorkflow.edit_questions triggers 1 repair
    edited = client.put(
        f"/api/orchestration/{session_id}/questions/edit",
        json={"questions_text": "1) How do LLMs screen?"},
    )
    assert edited.status_code == 200
    payload = edited.json()
    assert len(repair_calls) == 1
    assert payload["human_question_approval"] == "pending"
    assert len(payload["modified_questions"]) == 3
    assert payload["validated_questions"][0]["identifier"] == "RQ1"


def test_edit_questions_rejects_if_repair_still_invalid(monkeypatch):
    monkeypatch.setattr(
        api,
        "_build_orchestrator",
        lambda state, request: AsyncStubOrchestrator(delay_seconds=0.01),
    )
    monkeypatch.setattr(
        api.research_question_agent,
        "repair",
        lambda text, error: SimpleNamespace(content="Still invalid"),
    )
    client = TestClient(api.app)

    started = client.post(
        "/api/orchestration/start",
        json={
            "topic": "LLM SLR",
            "objective": "Evaluate LLM reliability",
            "context": "Academic reviews",
        },
    ).json()
    session_id = started["session_id"]

    bad_edit = client.put(
        f"/api/orchestration/{session_id}/questions/edit",
        json={"questions_text": "bad text"},
    )
    assert bad_edit.status_code == 422

    state = client.get(f"/api/orchestration/{session_id}").json()
    assert state["human_question_approval"] == "pending"
    assert state["validated_questions"][0]["question"] == QUESTIONS[0].question


def test_edit_criteria_updates_pending_criteria():
    state = SLRState(
        project_id="proj-criteria",
        topic="LLM SLR",
        objective="Evaluate screening",
        context="Context",
        current_step=OrchestrationStep.SCREENING_CRITERIA,
        status=SLRExecutionStatus.WAITING_FOR_HUMAN,
        screening_criteria=ScreeningCriteria(
            inclusion_criteria=["Original inclusion criterion"],
            exclusion_criteria=["Original exclusion criterion"],
        ),
        human_criteria_approval=HumanApprovalStatus.PENDING,
    )
    api._orchestration_sessions[state.session_id] = (
        state,
        AsyncStubOrchestrator(),
    )
    client = TestClient(api.app)

    edited = client.put(
        f"/api/orchestration/{state.session_id}/criteria/edit",
        json={
            "inclusion_criteria": ["Updated inclusion criterion"],
            "exclusion_criteria": ["Updated exclusion criterion"],
            "inclusion_terms": ["large language model"],
            "exclusion_terms": ["editorial"],
        },
    )
    assert edited.status_code == 200
    payload = edited.json()
    assert payload["human_criteria_approval"] == "pending"
    assert payload["screening_criteria"]["inclusion_criteria"] == [
        "Updated inclusion criterion"
    ]
    assert payload["screening_criteria"]["inclusion_terms"] == [
        "large language model"
    ]


def test_criteria_output_validation_failure_can_be_corrected_by_human():
    state = SLRState(
        project_id="proj-criteria-recovery",
        topic="LLM SLR",
        objective="Evaluate screening",
        current_step=OrchestrationStep.SCREENING_CRITERIA,
        status=SLRExecutionStatus.WAITING_FOR_HUMAN,
        human_criteria_approval=HumanApprovalStatus.PENDING,
        failed_steps=[OrchestrationStep.SCREENING_CRITERIA],
        output_validation_issue=OutputValidationIssue(
            step=OrchestrationStep.SCREENING_CRITERIA,
            schema_name="ScreeningCriteria",
            message="Invalid JSON after automatic repair.",
            raw_output_preview="not json",
            repair_attempts=1,
        ),
        error=OrchestrationError(
            step=OrchestrationStep.SCREENING_CRITERIA,
            message="Invalid model output.",
            error_type="output_validation",
        ),
    )
    api._orchestration_sessions[state.session_id] = (
        state,
        AsyncStubOrchestrator(),
    )
    client = TestClient(api.app)

    corrected = client.put(
        f"/api/orchestration/{state.session_id}/criteria/edit",
        json={
            "inclusion_criteria": ["Studies evaluate screening methods."],
            "exclusion_criteria": ["Studies do not concern screening."],
            "inclusion_terms": ["screening"],
            "exclusion_terms": [],
        },
    )

    assert corrected.status_code == 200
    corrected_state = corrected.json()
    assert corrected_state["status"] == "waiting_for_human"
    assert corrected_state["screening_criteria"]["inclusion_criteria"] == [
        "Studies evaluate screening methods."
    ]
    assert corrected_state["output_validation_issue"] is None
    assert corrected_state["error"] is None
    assert corrected_state["failed_steps"] == []
    assert (
        corrected_state["human_review_history"][0]["decision"]
        == "corrected"
    )
    assert corrected_state["human_review_history"][0]["decision"] == "corrected"

    approved = client.post(
        f"/api/orchestration/{state.session_id}/criteria/review",
        json={"approve": True},
    )
    assert approved.status_code == 200
    assert approved.json()["human_criteria_approval"] == "approved"

    resumed = client.post(f"/api/orchestration/{state.session_id}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "completed"


def test_research_questions_can_be_retried_and_then_corrected_by_human():
    state = SLRState(
        project_id="proj-rq-recovery",
        topic="LLM SLR",
        objective="Evaluate screening",
        current_step=OrchestrationStep.RESEARCH_QUESTIONS,
        status=SLRExecutionStatus.WAITING_FOR_HUMAN,
        human_question_approval=HumanApprovalStatus.PENDING,
        research_question_outcome=WorkflowOutcome(
            status="human_required",
            text="RQ1. Incomplete question",
            questions=[],
            error="Three questions are required.",
            repair_attempts=1,
        ),
        failed_steps=[OrchestrationStep.RESEARCH_QUESTIONS],
        output_validation_issue=OutputValidationIssue(
            step=OrchestrationStep.RESEARCH_QUESTIONS,
            schema_name="ResearchQuestionFormat",
            message="Three questions are required.",
            raw_output_preview="RQ1. Incomplete question",
            repair_attempts=1,
        ),
        error=OrchestrationError(
            step=OrchestrationStep.RESEARCH_QUESTIONS,
            message="Three questions are required.",
            error_type="output_validation",
        ),
    )
    api._orchestration_sessions[state.session_id] = (
        state,
        AsyncStubOrchestrator(),
    )
    client = TestClient(api.app)

    corrected = client.put(
        f"/api/orchestration/{state.session_id}/questions/edit",
        json={
            "questions_text": (
                "RQ1. How is AI used in reviews?\n"
                "RQ2. How is screening evaluated?\n"
                "RQ3. What challenges are reported?"
            )
        },
    )

    assert corrected.status_code == 200
    corrected_state = corrected.json()
    assert len(corrected_state["validated_questions"]) == 3
    assert corrected_state["output_validation_issue"] is None
    assert corrected_state["error"] is None
    assert corrected_state["failed_steps"] == []

    approved = client.post(
        f"/api/orchestration/{state.session_id}/questions/review",
        json={"approve": True},
    )
    assert approved.status_code == 200
    assert approved.json()["human_question_approval"] == "approved"

    resumed = client.post(f"/api/orchestration/{state.session_id}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "completed"
