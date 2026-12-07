import json
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from slrresearch.core.orchestration.state import SLRState


class OrchestrationSessionNotFoundError(FileNotFoundError):
    """Levée lorsqu'une session d'orchestration n'existe pas sur disque."""


class PersistedOrchestrationSession(BaseModel):
    """Enveloppe persistée d'une session d'orchestration et de sa configuration."""

    state: SLRState
    config: dict[str, Any] = Field(default_factory=dict)
    saved_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class OrchestrationSessionRepository:
    """Gère la persistance atomique au format JSON des sessions SLRState."""

    def __init__(self, storage_dir: Path | str | None = None) -> None:
        if storage_dir is None:
            project_root = Path(__file__).resolve().parents[2]
            storage_dir = project_root / "data" / "orchestration_sessions"

        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._io_lock = RLock()

    def _get_session_path(self, session_id: str) -> Path:
        if not session_id or Path(session_id).name != session_id:
            raise ValueError("Identifiant de session invalide.")
        return self.storage_dir / f"{session_id}.json"

    def save(
        self,
        state: SLRState,
        config: dict[str, Any] | None = None,
    ) -> PersistedOrchestrationSession:
        path = self._get_session_path(state.session_id)
        with self._io_lock:
            existing_config: dict[str, Any] = {}
            if config is None and path.exists():
                existing_payload = json.loads(path.read_text(encoding="utf-8"))
                existing_config = existing_payload.get("config", {})

            record = PersistedOrchestrationSession(
                state=state.model_copy(deep=True),
                config=dict(config) if config is not None else existing_config,
                saved_at=datetime.now(timezone.utc),
            )
            serialized = json.dumps(
                record.model_dump(mode="json"),
                indent=2,
                ensure_ascii=False,
            )
            temporary_path = path.with_name(
                f".{path.stem}.{uuid4().hex}.tmp"
            )
            temporary_path.write_text(serialized, encoding="utf-8")
            temporary_path.replace(path)
            return record

    def exists(self, session_id: str) -> bool:
        path = self._get_session_path(session_id)
        return path.exists()

    def get(self, session_id: str) -> PersistedOrchestrationSession:
        path = self._get_session_path(session_id)
        with self._io_lock:
            if not path.exists():
                raise OrchestrationSessionNotFoundError(
                    f"Session d'orchestration introuvable : {session_id}"
                )
            payload = json.loads(path.read_text(encoding="utf-8"))
            return PersistedOrchestrationSession.model_validate(payload)

    def list_all(self) -> list[PersistedOrchestrationSession]:
        sessions: list[PersistedOrchestrationSession] = []
        with self._io_lock:
            for path in self.storage_dir.glob("*.json"):
                if path.name.startswith("."):
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
                sessions.append(
                    PersistedOrchestrationSession.model_validate(payload)
                )
        sessions.sort(key=lambda item: item.state.updated_at, reverse=True)
        return sessions
