from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from factor_memory import FactorMemory
from plugin_base import (
    CausalEngine,
    LogicEngine,
    SimulationEngine,
    TaskSpec,
)


class CoTEngine:
    def __init__(
        self,
        logic: LogicEngine,
        causal: CausalEngine,
        simulation: SimulationEngine,
        memory: FactorMemory,
    ) -> None:
        self.logic = logic
        self.causal = causal
        self.simulation = simulation
        self.memory = memory

    def affordances(self, task: TaskSpec) -> dict[str, float]:
        proposition_density = len(task.propositions) / max(1, len(task.raw_text.split()))
        entity_density = len(task.entities) / max(1, len(task.raw_text.split()))
        return {
            "logic": proposition_density + (0.5 if task.intent == "query" else 0.0),
            "causal": entity_density + (0.5 if task.intent == "causal" else 0.0),
            "simulation": entity_density + (0.5 if task.intent == "simulate" else 0.0),
            "memory": task.confidence * (0.5 if task.intent == "teach" else 0.1),
        }

    def reason(self, task: TaskSpec) -> dict[str, object]:
        scores = self.affordances(task)
        ranked = sorted(scores, key=lambda engine: (-scores[engine], engine))
        selected = [engine for engine in ranked if scores[engine] > 0][:2]
        if not selected:
            selected = ["memory"]
        with ThreadPoolExecutor(max_workers=len(selected)) as executor:
            futures = {
                engine: executor.submit(self._dispatch, engine, task) for engine in selected
            }
            paths = {engine: future.result() for engine, future in futures.items()}
        winner = max(
            selected,
            key=lambda engine: (
                self._result_confidence(paths[engine]),
                scores[engine],
            ),
        )
        return {
            "task": asdict(task),
            "affordances": scores,
            "paths": paths,
            "result": paths[winner],
            "engine_used": winner,
            "confidence": self._result_confidence(paths[winner]),
            "trace": self._trace(paths[winner]),
        }

    def _dispatch(self, engine: str, task: TaskSpec) -> dict[str, object]:
        if engine == "logic":
            return self._logic_path(task)
        if engine == "causal":
            return self._causal_path(task)
        if engine == "simulation":
            return self._simulation_path(task)
        return self._memory_path(task)

    def _logic_path(self, task: TaskSpec) -> dict[str, object]:
        statements, conclusion = self._logic_problem(task)
        result = self.logic.prove(conclusion, statements)
        return {
            "proved": result.proved,
            "conclusion": result.conclusion,
            "consistent": result.consistent,
            "proof": [asdict(step) for step in result.steps],
            "confidence": 1.0 if result.proved and result.consistent else 0.0,
        }

    @staticmethod
    def _logic_problem(task: TaskSpec) -> tuple[Sequence[str], str]:
        propositions = list(task.propositions)
        raw = task.raw_text.casefold().strip(" ?")
        if raw.startswith("prove ") and " from " in raw:
            conclusion, source = raw[6:].split(" from ", 1)
            return tuple(item.strip() for item in source.split(",")), conclusion.strip()
        if len(propositions) >= 2:
            return tuple(propositions[:-1]), propositions[-1]
        if propositions:
            return tuple(propositions), propositions[-1]
        return (), raw

    def _causal_path(self, task: TaskSpec) -> dict[str, object]:
        factors = tuple(task.entities) or tuple(
            sorted({word for proposition in task.propositions for word in proposition.split()})
        )
        rows: list[Mapping[str, float]] = []
        links = self.causal.discover(factors, rows)
        return {
            "links": [asdict(link) for link in links],
            "factors": factors,
            "confidence": 0.0 if not links else 0.5,
        }

    def _simulation_path(self, task: TaskSpec) -> dict[str, object]:
        initial = {
            key: float(value)
            for key, value in task.entities.items()
            if self._is_number(value)
        }
        result = self.simulation.simulate({}, initial)
        return {
            "values": dict(result.values),
            "residual_entropy": result.residual_entropy,
            "confidence": result.confidence if initial else 0.0,
        }

    def _memory_path(self, task: TaskSpec) -> dict[str, object]:
        matches = self.memory.search_factors(task.raw_text)
        return {"matches": matches, "confidence": 1.0 if matches else 0.0}

    @staticmethod
    def _is_number(value: str) -> bool:
        try:
            float(value)
        except ValueError:
            return False
        return True

    @staticmethod
    def _result_confidence(result: Mapping[str, object]) -> float:
        confidence = result.get("confidence", 0.0)
        if isinstance(confidence, int | float | str):
            return float(confidence)
        raise TypeError("result confidence must be numeric")

    @staticmethod
    def _trace(result: Mapping[str, object]) -> list[dict[str, object]]:
        proof = result.get("proof")
        if isinstance(proof, list):
            return [dict(step) for step in proof if isinstance(step, dict)]
        return [{"result_keys": tuple(sorted(result))}]
