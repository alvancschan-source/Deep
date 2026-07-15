from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import sqrt

from plugin_base import CausalEngine, ProposedLink


class NotearsLingamEngine(CausalEngine):
    def __init__(self, minimum_strength: float = 0.2) -> None:
        self.minimum_strength = minimum_strength

    @staticmethod
    def _coefficient(xs: Sequence[float], ys: Sequence[float]) -> float:
        if len(xs) != len(ys) or len(xs) < 2:
            return 0.0
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        variance_x = sum((value - mean_x) ** 2 for value in xs)
        if variance_x == 0:
            return 0.0
        covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=False))
        return covariance / variance_x

    def discover(
        self, factor_ids: Sequence[str], rows: Sequence[Mapping[str, float]]
    ) -> list[ProposedLink]:
        links: list[ProposedLink] = []
        for source_index, source in enumerate(factor_ids):
            for target in factor_ids[source_index + 1 :]:
                paired = [
                    (float(row[source]), float(row[target]))
                    for row in rows
                    if source in row and target in row
                ]
                if len(paired) < 2:
                    continue
                coefficient = self._coefficient(
                    [pair[0] for pair in paired], [pair[1] for pair in paired]
                )
                if abs(coefficient) >= self.minimum_strength:
                    links.append(
                        ProposedLink(source, target, coefficient, evidence_count=len(paired))
                    )
        return links

    def validate(
        self, link: ProposedLink, rows: Sequence[Mapping[str, float]]
    ) -> ProposedLink:
        paired = [
            (float(row[link.source]), float(row[link.target]))
            for row in rows
            if link.source in row and link.target in row
        ]
        if len(paired) < 3:
            return replace(link, validation_score=0.0)
        residuals = [y - link.coefficient * x for x, y in paired]
        target_energy = sum(y * y for _, y in paired)
        residual_energy = sum(value * value for value in residuals)
        score = 1.0 if target_energy == 0 and residual_energy == 0 else 0.0
        if target_energy:
            score = max(0.0, min(1.0, 1.0 - residual_energy / target_energy))
        return replace(link, validation_score=score)

    def merge_chains(
        self, links: Sequence[ProposedLink], max_depth: int = 10
    ) -> list[ProposedLink]:
        merged = {(link.source, link.target): link for link in links}
        frontier = list(links)
        for _ in range(max(0, max_depth - 1)):
            discovered: list[ProposedLink] = []
            for left in frontier:
                for right in links:
                    key = (left.source, right.target)
                    if left.target != right.source or left.source == right.target or key in merged:
                        continue
                    link = ProposedLink(
                        left.source,
                        right.target,
                        left.coefficient * right.coefficient,
                        min(left.evidence_count, right.evidence_count),
                    )
                    merged[key] = link
                    discovered.append(link)
            if not discovered:
                break
            frontier = discovered
        return list(merged.values())

    def residual_entropy(
        self, link: ProposedLink, rows: Sequence[Mapping[str, float]]
    ) -> float:
        residuals = [
            float(row[link.target]) - link.coefficient * float(row[link.source])
            for row in rows
            if link.source in row and link.target in row
        ]
        if not residuals:
            return 0.0
        mean = sum(residuals) / len(residuals)
        return sqrt(sum((value - mean) ** 2 for value in residuals) / len(residuals))
