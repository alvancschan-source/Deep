from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass


@dataclass(frozen=True)
class CaptureResult:
    source: str
    content: str
    error: str | None = None


class ParallelCapture:
    def __init__(self, workers: int = 8) -> None:
        if workers < 1:
            raise ValueError("workers must be positive")
        self.workers = workers

    def fetch(
        self, sources: Sequence[str], fetcher: Callable[[str], str]
    ) -> list[CaptureResult]:
        indexed = {source: index for index, source in enumerate(sources)}
        results: list[CaptureResult] = []
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = {executor.submit(fetcher, source): source for source in sources}
            for future in as_completed(futures):
                source = futures[future]
                try:
                    results.append(CaptureResult(source, future.result()))
                except Exception as error:
                    results.append(CaptureResult(source, "", type(error).__name__))
        return sorted(results, key=lambda result: indexed[result.source])
