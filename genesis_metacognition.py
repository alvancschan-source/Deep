from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ResearchObjective:
    metric: str
    reason: str
    priority: float


class MetacognitiveLoop:
    def evaluate(self, metrics: Mapping[str, float]) -> list[ResearchObjective]:
        accuracy = max(0.0, min(1.0, metrics.get("prediction_accuracy", 1.0)))
        sparsity = max(0.0, min(1.0, metrics.get("graph_sparsity", 0.0)))
        contradiction = max(0.0, metrics.get("contradiction_density", 0.0))
        residual = max(0.0, metrics.get("unexplained_residual", 0.0))
        objectives = [
            ResearchObjective("prediction_accuracy", "reduce prediction error", 1.0 - accuracy),
            ResearchObjective("graph_sparsity", "seek missing causal links", sparsity),
            ResearchObjective(
                "contradiction_density", "resolve incompatible claims", contradiction
            ),
            ResearchObjective("unexplained_residual", "identify latent factors", residual),
        ]
        return sorted(
            (objective for objective in objectives if objective.priority > 0),
            key=lambda objective: (-objective.priority, objective.metric),
        )

    def decompose(self, objective: ResearchObjective) -> tuple[str, ...]:
        words = objective.reason.split()
        return tuple(
            " ".join(words[index : index + 2]) for index in range(0, len(words), 2)
        )
