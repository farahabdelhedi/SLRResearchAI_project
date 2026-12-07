from abc import ABC, abstractmethod
from datetime import datetime, timezone
from time import perf_counter
from traceback import format_exc
from typing import Protocol

from slrresearch.core.orchestration.contracts import (
    OrchestrationStep,
    WorkerExecutionResult,
    WorkerExecutionStatus,
)
from slrresearch.core.orchestration.state import SLRState


class Worker(Protocol):
    step: OrchestrationStep

    def execute(self, state: SLRState) -> WorkerExecutionResult:
        ...


class BaseWorker(ABC):
    step: OrchestrationStep

    def execute(self, state: SLRState) -> WorkerExecutionResult:
        started_at = datetime.now(timezone.utc)
        timer = perf_counter()
        try:
            status, result, message, metadata = self._execute(state)
            if status == WorkerExecutionStatus.FAILURE:
                raise RuntimeError(
                    message or "Worker returned FAILURE without an exception."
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
            return WorkerExecutionResult(
                step=self.step,
                status=WorkerExecutionStatus.FAILURE,
                message=f"{type(error).__name__}: {error}",
                error=f"{error_type}: {error}",
                attempt=state.retry_counts.get(self.step, 0) + 1,
                revision=state.revision_count,
                metadata={
                    "error_type": error_type,
                    "traceback": format_exc(),
                    "duration_seconds": perf_counter() - timer,
                },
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
