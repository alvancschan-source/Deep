from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from factor_memory import FactorMemory


@dataclass(frozen=True)
class Concept:
    id: int
    name: str
    definition: str


class ConceptRegistry:
    def __init__(self, memory: FactorMemory) -> None:
        self.memory = memory

    def create_concept(self, name: str, definition: str) -> Concept:
        normalized = self._name(name)
        existing = next(
            (row for row in self.memory.rows("factors") if row["name"] == normalized), None
        )
        if existing:
            return Concept(
                int(str(existing["id"])),
                str(existing["name"]),
                str(existing["definition"]),
            )
        concept_id = self.memory.add_factor(normalized, definition.strip())
        return Concept(concept_id, normalized, definition.strip())

    def link_concepts(
        self, source: Concept, target: Concept, relation: str, coefficient: float = 1.0
    ) -> int:
        return self.memory.add_causal_link(
            source.name,
            target.name,
            coefficient,
            {"relation": relation, "source_id": source.id, "target_id": target.id},
        )

    def discover(self, observations: Iterable[str]) -> list[Concept]:
        concepts: list[Concept] = []
        for observation in observations:
            tokens = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", observation.casefold())
            for token in sorted(set(tokens)):
                concepts.append(self.create_concept(token, f"Observed in: {observation.strip()}"))
        return concepts

    @staticmethod
    def _name(name: str) -> str:
        normalized = re.sub(r"\W+", "_", name.strip().casefold()).strip("_")
        if not normalized:
            raise ValueError("concept name must contain letters or digits")
        return normalized
