from __future__ import annotations

from collections.abc import Callable, Mapping
from math import log2

from plugin_base import SimulationEngine, SimulationResult


class DeterministicSimulationEngine(SimulationEngine):
    def __init__(self, max_iterations: int = 100, tolerance: float = 1e-9) -> None:
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def simulate(
        self,
        equations: Mapping[str, Callable[[Mapping[str, float]], float]],
        initial: Mapping[str, float],
        interventions: Mapping[str, float] | None = None,
    ) -> SimulationResult:
        interventions = dict(interventions or {})
        values = {key: float(value) for key, value in initial.items()}
        values.update(interventions)
        unresolved: set[str] = set()
        for _ in range(self.max_iterations):
            changed = False
            unresolved.clear()
            for factor, equation in equations.items():
                if factor in interventions:
                    continue
                try:
                    calculated = float(equation(values))
                except KeyError:
                    unresolved.add(factor)
                    continue
                if factor not in values or abs(values[factor] - calculated) > self.tolerance:
                    values[factor] = calculated
                    changed = True
            if not changed:
                break
        entropy = log2(len(unresolved) + 1)
        confidence = 1.0 if not unresolved else 1.0 / (len(unresolved) + 1)
        return SimulationResult(values, confidence, entropy, interventions)

    def counterfactual(
        self,
        equations: Mapping[str, Callable[[Mapping[str, float]], float]],
        initial: Mapping[str, float],
        intervention: Mapping[str, float],
    ) -> dict[str, float]:
        factual = self.simulate(equations, initial)
        counterfactual = self.simulate(equations, initial, intervention)
        keys = set(factual.values) | set(counterfactual.values)
        return {
            key: counterfactual.values.get(key, 0.0) - factual.values.get(key, 0.0)
            for key in keys
        }
