from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from factor_memory import FactorMemory


class VersionManager:
    def __init__(self, memory: FactorMemory, checkpoint_dir: str | Path) -> None:
        self.memory = memory
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint(self) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        return self.memory.checkpoint(self.checkpoint_dir / f"factors-{stamp}.db")

    def latest(self) -> Path | None:
        checkpoints = sorted(self.checkpoint_dir.glob("factors-*.db"))
        return checkpoints[-1] if checkpoints else None

    def recover_latest(self) -> Path | None:
        latest = self.latest()
        if latest:
            self.memory.restore(latest)
        return latest
