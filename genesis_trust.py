from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceTrust:
    source: str
    state: str
    corroborations: int
    contradictions: int


class EmergentTrust:
    def __init__(self) -> None:
        self._claims: dict[str, list[tuple[str, bool]]] = {}

    def observe(self, source: str, claim: str, consistent: bool) -> SourceTrust:
        self._claims.setdefault(source, []).append((claim, consistent))
        return self.assess(source)

    def assess(self, source: str) -> SourceTrust:
        outcomes = self._claims.get(source, [])
        counts = Counter(consistent for _, consistent in outcomes)
        corroborations = counts[True]
        contradictions = counts[False]
        state = "neutral"
        if outcomes and contradictions > corroborations:
            state = "isolated"
        elif outcomes and corroborations > contradictions:
            state = "consistent"
        return SourceTrust(source, state, corroborations, contradictions)

    def compare_with_knowledge(
        self, source: str, claims: Iterable[str], verified: Mapping[str, bool]
    ) -> SourceTrust:
        for claim in claims:
            if claim in verified:
                self.observe(source, claim, verified[claim])
        return self.assess(source)
