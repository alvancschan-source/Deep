from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx

TABLES = (
    "factors",
    "observations",
    "claims",
    "causal_links",
    "chat_history",
    "user_profile",
)


class FactorMemory:
    def __init__(self, db_path: str | Path = "data/factors.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.db_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._initialize()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._connection
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def _initialize(self) -> None:
        schema = """
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS factors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            definition TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            factor_id INTEGER NOT NULL,
            value_json TEXT NOT NULL,
            source TEXT NOT NULL,
            observed_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS claims (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            statement TEXT NOT NULL,
            status TEXT NOT NULL,
            source TEXT NOT NULL,
            proof_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS causal_links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_factor TEXT NOT NULL,
            target_factor TEXT NOT NULL,
            coefficient REAL NOT NULL,
            evidence_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            speaker TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS user_profile (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            attribute TEXT NOT NULL,
            value_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS system_journal (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            operation TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS system_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            clean_shutdown INTEGER NOT NULL
        );
        INSERT OR IGNORE INTO system_state(id, clean_shutdown) VALUES (1, 1);
        """
        with self._transaction() as connection:
            connection.executescript(schema)
            for table in TABLES:
                connection.executescript(
                    f"""
                    CREATE TRIGGER IF NOT EXISTS {table}_no_update
                    BEFORE UPDATE ON {table}
                    BEGIN SELECT RAISE(ABORT, 'append-only table'); END;
                    CREATE TRIGGER IF NOT EXISTS {table}_no_delete
                    BEFORE DELETE ON {table}
                    BEGIN SELECT RAISE(ABORT, 'append-only table'); END;
                    """
                )

    def mark_started(self) -> bool:
        with self._transaction() as connection:
            clean = bool(
                connection.execute(
                    "SELECT clean_shutdown FROM system_state WHERE id = 1"
                ).fetchone()[0]
            )
            connection.execute("UPDATE system_state SET clean_shutdown = 0 WHERE id = 1")
        return clean

    def mark_clean_shutdown(self) -> None:
        with self._transaction() as connection:
            connection.execute("UPDATE system_state SET clean_shutdown = 1 WHERE id = 1")

    def _append(self, table: str, values: Mapping[str, object]) -> int:
        if table not in TABLES:
            raise ValueError(f"Unsupported append table: {table}")
        columns = tuple(values)
        placeholders = ", ".join("?" for _ in columns)
        query = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
        with self._transaction() as connection:
            cursor = connection.execute(query, tuple(values[column] for column in columns))
            if cursor.lastrowid is None:
                raise RuntimeError("database did not return an inserted row id")
            row_id = cursor.lastrowid
            connection.execute(
                "INSERT INTO system_journal(operation, payload_json, created_at) VALUES (?, ?, ?)",
                (
                    f"append:{table}",
                    json.dumps({"id": row_id, **values}, sort_keys=True),
                    self._now(),
                ),
            )
        return row_id

    def add_factor(self, name: str, definition: str) -> int:
        return self._append(
            "factors", {"name": name, "definition": definition, "created_at": self._now()}
        )

    def add_observation(
        self, factor_id: int, value: object, source: str, observed_at: str | None = None
    ) -> int:
        return self._append(
            "observations",
            {
                "factor_id": factor_id,
                "value_json": json.dumps(value, sort_keys=True),
                "source": source,
                "observed_at": observed_at or self._now(),
            },
        )

    def add_claim(
        self,
        statement: str,
        status: str,
        source: str,
        proof: Sequence[Mapping[str, object]] = (),
    ) -> int:
        return self._append(
            "claims",
            {
                "statement": statement,
                "status": status,
                "source": source,
                "proof_json": json.dumps(list(proof), sort_keys=True),
                "created_at": self._now(),
            },
        )

    def add_causal_link(
        self, source: str, target: str, coefficient: float, evidence: Mapping[str, object]
    ) -> int:
        return self._append(
            "causal_links",
            {
                "source_factor": source,
                "target_factor": target,
                "coefficient": coefficient,
                "evidence_json": json.dumps(evidence, sort_keys=True),
                "created_at": self._now(),
            },
        )

    def add_chat(self, session_id: str, speaker: str, content: str) -> int:
        return self._append(
            "chat_history",
            {
                "session_id": session_id,
                "speaker": speaker,
                "content": content,
                "created_at": self._now(),
            },
        )

    def add_user_fact(self, user_id: str, attribute: str, value: object) -> int:
        return self._append(
            "user_profile",
            {
                "user_id": user_id,
                "attribute": attribute,
                "value_json": json.dumps(value, sort_keys=True),
                "created_at": self._now(),
            },
        )

    def rows(self, table: str) -> list[dict[str, object]]:
        if table not in TABLES:
            raise ValueError(f"Unsupported table: {table}")
        with self._lock:
            return [dict(row) for row in self._connection.execute(f"SELECT * FROM {table}")]

    def get_snapshot(self, timestamp: str) -> dict[str, list[dict[str, object]]]:
        snapshot: dict[str, list[dict[str, object]]] = {}
        time_columns = {
            "observations": "observed_at",
            "factors": "created_at",
            "claims": "created_at",
            "causal_links": "created_at",
            "chat_history": "created_at",
            "user_profile": "created_at",
        }
        with self._lock:
            for table, time_column in time_columns.items():
                rows = self._connection.execute(
                    f"SELECT * FROM {table} WHERE {time_column} <= ?", (timestamp,)
                )
                snapshot[table] = [dict(row) for row in rows]
        return snapshot

    def search_factors(self, query: str, limit: int = 10) -> list[dict[str, object]]:
        terms = {term.casefold() for term in query.split() if term}
        scored: list[tuple[int, dict[str, object]]] = []
        for row in self.rows("factors"):
            text = f"{row['name']} {row['definition']}".casefold()
            score = sum(term in text for term in terms)
            if score:
                scored.append((score, row))
        scored.sort(key=lambda item: (-item[0], int(str(item[1]["id"]))))
        return [row for _, row in scored[:limit]]

    def causal_graph(self) -> nx.DiGraph:
        graph = nx.DiGraph()
        for row in self.rows("causal_links"):
            graph.add_edge(
                row["source_factor"],
                row["target_factor"],
                coefficient=row["coefficient"],
            )
        return graph

    def checkpoint(self, destination: str | Path) -> Path:
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            backup = sqlite3.connect(target)
            try:
                self._connection.backup(backup)
            finally:
                backup.close()
        return target

    def restore(self, checkpoint: str | Path) -> None:
        source = Path(checkpoint)
        if not source.exists():
            raise FileNotFoundError(source)
        with self._lock:
            self._connection.close()
            shutil.copy2(source, self.db_path)
            self._connection = sqlite3.connect(self.db_path, check_same_thread=False)
            self._connection.row_factory = sqlite3.Row

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> FactorMemory:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
