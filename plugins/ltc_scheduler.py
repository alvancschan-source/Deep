from __future__ import annotations

from collections.abc import Mapping, Sequence

from plugin_base import SchedulerEngine, TaskSpec


class LTCScheduler(SchedulerEngine):
    def __init__(self, neurons: int = 20) -> None:
        if neurons < 1:
            raise ValueError("neurons must be positive")
        self.neurons = neurons
        self.state = [0.0] * neurons

    @staticmethod
    def _task_signal(task: TaskSpec) -> float:
        return (
            len(task.propositions) * 0.5
            + len(task.entities) * 0.25
            + min(len(task.raw_text), 500) / 500
            + task.confidence
        )

    def allocate(self, tasks: Sequence[TaskSpec], state: Mapping[str, float]) -> list[TaskSpec]:
        load = max(0.0, float(state.get("load", 0.0)))
        novelty = max(0.0, float(state.get("novelty", 0.0)))
        decay = 1.0 / (1.0 + load)
        for index in range(self.neurons):
            stimulus = novelty / (index + 1)
            self.state[index] = self.state[index] * decay + stimulus
        return sorted(
            tasks,
            key=lambda task: (
                -(self._task_signal(task) + sum(self.state) / self.neurons),
                task.raw_text,
            ),
        )

    def learn(self, observed_utility: float) -> None:
        bounded = max(-1.0, min(1.0, observed_utility))
        for index, value in enumerate(self.state):
            self.state[index] = value + bounded / (self.neurons * (index + 1))
