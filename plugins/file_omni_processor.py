from __future__ import annotations

import csv
import json
from pathlib import Path


class FileOmniProcessor:
    def process(self, path: str | Path) -> list[dict[str, object]]:
        source = Path(path)
        suffix = source.suffix.casefold()
        if suffix in {".txt", ".md", ".py", ".log"}:
            return [{"text": source.read_text(encoding="utf-8"), "source": str(source)}]
        if suffix == ".json":
            data = json.loads(source.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else [data]
            return [{"data": item, "source": str(source)} for item in items]
        if suffix == ".csv":
            with source.open(encoding="utf-8", newline="") as handle:
                return [
                    {"data": dict(row), "source": str(source)}
                    for row in csv.DictReader(handle)
                ]
        raise ValueError(f"Unsupported file type: {suffix or '<none>'}")
