from __future__ import annotations

import signal
import threading
from collections.abc import Callable
from pathlib import Path

import yaml

from factor_memory import FactorMemory
from genesis_metacognition import MetacognitiveLoop
from versioning import VersionManager


class MainLoop:
    def __init__(
        self,
        config_path: str | Path = "config/udlc.yaml",
        db_path: str | Path = "data/factors.db",
    ) -> None:
        self.config_path = Path(config_path)
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.memory = FactorMemory(db_path)
        self.versioning = VersionManager(self.memory, "data/checkpoints")
        self.metacognition = MetacognitiveLoop()
        self.stop = threading.Event()
        self.threads: list[threading.Thread] = []

    def _periodic(self, name: str, interval: float, action: Callable[[], object]) -> None:
        thread = threading.Thread(
            name=name,
            daemon=True,
            target=lambda: self._run_periodic(interval, action),
        )
        thread.start()
        self.threads.append(thread)

    def _run_periodic(self, interval: float, action: Callable[[], object]) -> None:
        while not self.stop.wait(interval):
            action()

    def start(self) -> None:
        clean = self.memory.mark_started()
        if not clean:
            self.versioning.recover_latest()
        autonomous = self.config["autonomous"]
        self._periodic(
            "verification",
            float(autonomous["verification_interval_min"]) * 60,
            self.verify,
        )
        self._periodic(
            "causal-discovery",
            float(autonomous["causal_discovery_interval_min"]) * 60,
            self.discover,
        )
        self._periodic("checkpoint", 3600, self.versioning.checkpoint)
        self._periodic("progress", 600, self.report)

    def verify(self) -> None:
        claims = self.memory.rows("claims")
        contradictions = sum(row["status"] == "contradicted" for row in claims)
        density = contradictions / len(claims) if claims else 0.0
        self.metacognition.evaluate({"contradiction_density": density})

    def discover(self) -> None:
        graph = self.memory.causal_graph()
        node_count = max(1, len(graph))
        possible = max(1, node_count * max(1, node_count - 1))
        self.metacognition.evaluate({"graph_sparsity": 1.0 - len(graph.edges) / possible})

    def report(self) -> dict[str, int]:
        return {
            "factors": len(self.memory.rows("factors")),
            "links": len(self.memory.rows("causal_links")),
            "claims": len(self.memory.rows("claims")),
            "database_bytes": self.memory.db_path.stat().st_size,
        }

    def shutdown(self) -> None:
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=2)
        self.versioning.checkpoint()
        self.memory.mark_clean_shutdown()
        self.memory.close()


def main() -> None:
    loop = MainLoop()
    signal.signal(signal.SIGINT, lambda *_: loop.stop.set())
    signal.signal(signal.SIGTERM, lambda *_: loop.stop.set())
    loop.start()
    loop.stop.wait()
    loop.shutdown()


if __name__ == "__main__":
    main()
