from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from time import perf_counter
from traceback import format_exc
from typing import Protocol

from pydantic import ValidationError

from slrresearch.core.orchestration.contracts import (
    OrchestrationStep,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState
from slrresearch.services.structured_output import (
    StructuredOutputValidationError,
    output_repair_policy,
)

_PROGRESS_CALLBACK: ContextVar[
    Callable[[SLRState], None] | None
] = ContextVar("worker_progress_callback", default=None)


@contextmanager
def worker_progress_policy(
    callback: Callable[[SLRState], None] | None,
) -> Generator[None, None, None]:
    token = _PROGRESS_CALLBACK.set(callback)
    try:
        yield
    finally:
        _PROGRESS_CALLBACK.reset(token)


def notify_worker_progress(state: SLRState) -> None:
    callback = _PROGRESS_CALLBACK.get()
    if callback is not None:
        callback(state)


class Worker(Protocol):
    step: OrchestrationStep

    def execute(self, state: SLRState) -> WorkerExecutionResult:
        ...


class BaseWorker(ABC):
    step: OrchestrationStep

    def execute(
        self,
        state: SLRState,
        *,
        progress_callback: Callable[[SLRState], None] | None = None,
    ) -> WorkerExecutionResult:
        started_at = datetime.now(timezone.utc)
        timer = perf_counter()
        try:
            final_attempt = (
                state.retry_counts.get(self.step, 0) >= state.max_retries
            )
            with output_repair_policy(final_attempt):
                with worker_progress_policy(progress_callback):
                    status, result, message, metadata = self._execute(state)
            if status == WorkerExecutionStatus.FAILURE:
                failure_metadata = dict(metadata)
                error = failure_metadata.pop(
                    "error",
                    message or "Worker execution failed.",
                )
                failure_metadata["duration_seconds"] = (
                    perf_counter() - timer
                )
                return WorkerExecutionResult(
                    step=self.step,
                    status=WorkerExecutionStatus.FAILURE,
                    result=result,
                    message=message,
                    error=error,
                    attempt=state.retry_counts.get(self.step, 0) + 1,
                    revision=state.revision_count,
                    metadata=failure_metadata,
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc),
                )
            return WorkerExecutionResult(
                step=self.step,
                status=status,
                result=result,
                message=message,
                attempt=state.retry_counts.get(self.step, 0) + 1,
                revision=state.revision_count,
                metadata={
                    **metadata,
                    "duration_seconds": perf_counter() - timer,
                },
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
            )
        except Exception as error:
            error_type = (
                f"{type(error).__module__}.{type(error).__qualname__}"
            )
            metadata = {
                "error_type": error_type,
                "traceback": format_exc(),
                "duration_seconds": perf_counter() - timer,
            }
            if isinstance(
                error,
                (StructuredOutputValidationError, ValidationError),
            ):
                raw_output = getattr(error, "raw_output", "")
                metadata["failure_category"] = "output_validation"
                metadata["output_validation_issue"] = {
                    "step": self.step.value,
                    "schema_name": getattr(
                        error,
                        "schema_name",
                        getattr(error, "title", type(error).__name__),
                    ),
                    "message": str(error),
                    "raw_output_preview": raw_output[:4000],
                    "repair_attempts": getattr(
                        error,
                        "repair_attempts",
                        0,
                    ),
                }
            return WorkerExecutionResult(
                step=self.step,
                status=WorkerExecutionStatus.FAILURE,
                message=f"{type(error).__name__}: {error}",
                error=f"{error_type}: {error}",
                attempt=state.retry_counts.get(self.step, 0) + 1,
                revision=state.revision_count,
                metadata=metadata,
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
            )

    @abstractmethod
    def _execute(
        self,
        state: SLRState,
    ) -> tuple[
        WorkerExecutionStatus,
        object | None,
        str,
        dict,
    ]:
        raise NotImplementedError
