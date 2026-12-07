from collections.abc import Iterable

from slrresearch.core.orchestration.contracts import OrchestrationStep
from slrresearch.core.orchestration.workers.base import Worker


class WorkerNotRegisteredError(LookupError):
    """Raised when an orchestration step has no registered Worker."""


class WorkerRegistry:
    def __init__(self) -> None:
        self._workers: dict[OrchestrationStep, Worker] = {}

    def register(self, worker: Worker) -> None:
        step = getattr(worker, "step", None)
        if not isinstance(step, OrchestrationStep):
            raise TypeError("Worker.step must be an OrchestrationStep.")
        if step in {OrchestrationStep.WAIT_FOR_HUMAN, OrchestrationStep.FINISH}:
            raise ValueError(
                f"{step.value} is a control step and cannot have a Worker."
            )
        if step in self._workers:
            raise ValueError(f"A Worker is already registered for {step.value}.")
        if not callable(getattr(worker, "execute", None)):
            raise TypeError("A Worker must provide an execute(state) method.")
        self._workers[step] = worker

    def get(self, step: OrchestrationStep) -> Worker:
        if not isinstance(step, OrchestrationStep):
            raise TypeError("step must be an OrchestrationStep.")
        try:
            return self._workers[step]
        except KeyError as error:
            raise WorkerNotRegisteredError(
                f"No Worker is registered for {step.value}."
            ) from error

    def has_worker(self, step: OrchestrationStep) -> bool:
        if not isinstance(step, OrchestrationStep):
            raise TypeError("step must be an OrchestrationStep.")
        return step in self._workers

    def registered_steps(self) -> tuple[OrchestrationStep, ...]:
        return tuple(self._workers)


def build_worker_registry(workers: Iterable[Worker]) -> WorkerRegistry:
    """Construct a registry from already-injected Worker instances."""
    registry = WorkerRegistry()
    for worker in workers:
        registry.register(worker)
    return registry
