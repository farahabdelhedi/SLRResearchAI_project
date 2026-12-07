from datetime import datetime, timedelta, timezone

import pytest

from slrresearch.core.orchestration.contracts import (
    OrchestrationStep,
    SLRExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState
from slrresearch.repositories.orchestration_repository import (
    OrchestrationSessionNotFoundError,
    OrchestrationSessionRepository,
)


def test_save_and_get_orchestration_session(tmp_path):
    repo = OrchestrationSessionRepository(tmp_path)
    state = SLRState(
        project_id="proj-1",
        topic="Large language models in systematic reviews",
        objective="Evaluate automated screening and extraction",
        context="Software engineering SLR",
        status=SLRExecutionStatus.WAITING_FOR_HUMAN,
        current_step=OrchestrationStep.RESEARCH_QUESTIONS,
    )
    config = {"target_papers": 15, "max_retries": 2}

    repo.save(state, config=config)
    loaded = repo.get(state.session_id)

    assert loaded.state == state
    assert loaded.config == config


def test_list_all_sorts_by_updated_at_descending(tmp_path):
    repo = OrchestrationSessionRepository(tmp_path)
    older_time = datetime.now(timezone.utc) - timedelta(hours=2)
    newer_time = datetime.now(timezone.utc)

    older = SLRState(
        project_id="p1",
        topic="Older topic",
        objective="Older objective",
        updated_at=older_time,
    )
    newer = SLRState(
        project_id="p2",
        topic="Newer topic",
        objective="Newer objective",
        updated_at=newer_time,
    )

    repo.save(older, config={})
    repo.save(newer, config={})

    sessions = repo.list_all()
    assert [item.state.session_id for item in sessions] == [
        newer.session_id,
        older.session_id,
    ]


def test_get_missing_session_raises_and_path_traversal_rejected(tmp_path):
    repo = OrchestrationSessionRepository(tmp_path)

    with pytest.raises(OrchestrationSessionNotFoundError):
        repo.get("nonexistent-session")

    with pytest.raises(ValueError):
        repo.get("../escape")
