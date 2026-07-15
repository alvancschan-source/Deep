from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from domain_sharder import DomainSharder
from plugins.file_omni_processor import FileOmniProcessor
from plugins.parallel_capture import CaptureResult, ParallelCapture
from plugins.web_explorer import WebExplorer


class UniversalCapture:
    def __init__(self, workers: int = 8) -> None:
        self.parallel = ParallelCapture(workers)
        self.files = FileOmniProcessor()
        self.web = WebExplorer()
        self.sharder = DomainSharder()
        self._seen_files: set[Path] = set()

    def capture_urls(self, urls: list[str]) -> list[CaptureResult]:
        def fetch(url: str) -> str:
            document = self.web.fetch(url)
            self.sharder.classify(document.url, document.text)
            return document.text

        return self.parallel.fetch(urls, fetch)

    def scan_drop(self, directory: str | Path) -> list[dict[str, object]]:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, object]] = []
        for path in sorted(item for item in root.iterdir() if item.is_file()):
            if path in self._seen_files:
                continue
            records.extend(self.files.process(path))
            self._seen_files.add(path)
        return records

    def watch_drop(
        self,
        directory: str | Path,
        consumer: Callable[[list[dict[str, object]]], None],
        stop: threading.Event,
        interval: float = 1.0,
    ) -> None:
        while not stop.wait(interval):
            records = self.scan_drop(directory)
            if records:
                consumer(records)
