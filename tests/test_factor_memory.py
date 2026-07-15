from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from factor_memory import FactorMemory


class FactorMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.memory = FactorMemory(self.root / "factors.db")

    def tearDown(self) -> None:
        self.memory.close()
        self.temporary.cleanup()

    def test_add_factor(self) -> None:
        factor_id = self.memory.add_factor("rain", "water falling")
        self.assertEqual(factor_id, 1)
        self.assertEqual(self.memory.rows("factors")[0]["name"], "rain")

    def test_add_observation_serializes_value(self) -> None:
        factor_id = self.memory.add_factor("temperature", "degrees")
        self.memory.add_observation(factor_id, {"c": 20}, "sensor")
        row = self.memory.rows("observations")[0]
        self.assertEqual(json.loads(str(row["value_json"])), {"c": 20})

    def test_add_claim_serializes_proof(self) -> None:
        self.memory.add_claim("wet", "verified", "logic", [{"rule": "asserted"}])
        row = self.memory.rows("claims")[0]
        self.assertEqual(json.loads(str(row["proof_json"]))[0]["rule"], "asserted")

    def test_add_causal_link_builds_graph(self) -> None:
        self.memory.add_causal_link("rain", "wet", 1.0, {"count": 3})
        graph = self.memory.causal_graph()
        self.assertTrue(graph.has_edge("rain", "wet"))
        self.assertEqual(graph["rain"]["wet"]["coefficient"], 1.0)

    def test_add_chat(self) -> None:
        self.memory.add_chat("s1", "user", "hello")
        self.assertEqual(self.memory.rows("chat_history")[0]["content"], "hello")

    def test_add_user_fact(self) -> None:
        self.memory.add_user_fact("u1", "name", "Ada")
        row = self.memory.rows("user_profile")[0]
        self.assertEqual(json.loads(str(row["value_json"])), "Ada")

    def test_snapshot_excludes_future_rows(self) -> None:
        before = datetime.now(timezone.utc).isoformat()
        self.memory.add_factor("future", "created later")
        snapshot = self.memory.get_snapshot(before)
        self.assertEqual(snapshot["factors"], [])

    def test_snapshot_includes_existing_rows(self) -> None:
        self.memory.add_factor("present", "created now")
        after = datetime.now(timezone.utc).isoformat()
        snapshot = self.memory.get_snapshot(after)
        self.assertEqual(len(snapshot["factors"]), 1)

    def test_search_factors_ranks_matches(self) -> None:
        self.memory.add_factor("rain", "water from sky")
        self.memory.add_factor("soil", "ground")
        matches = self.memory.search_factors("sky water")
        self.assertEqual(matches[0]["name"], "rain")

    def test_rows_rejects_unknown_table(self) -> None:
        with self.assertRaises(ValueError):
            self.memory.rows("system_state")

    def test_application_append_rejects_unknown_table(self) -> None:
        with self.assertRaises(ValueError):
            self.memory._append("unknown", {"value": 1})

    def test_database_trigger_blocks_update(self) -> None:
        self.memory.add_factor("rain", "water")
        connection = sqlite3.connect(self.memory.db_path)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute("UPDATE factors SET name = 'snow' WHERE id = 1")
        finally:
            connection.close()

    def test_checkpoint_and_restore(self) -> None:
        self.memory.add_factor("first", "one")
        checkpoint = self.memory.checkpoint(self.root / "checkpoint.db")
        self.memory.add_factor("second", "two")
        self.memory.restore(checkpoint)
        self.assertEqual([row["name"] for row in self.memory.rows("factors")], ["first"])

    def test_clean_shutdown_state(self) -> None:
        self.assertTrue(self.memory.mark_started())
        self.assertFalse(self.memory.mark_started())
        self.memory.mark_clean_shutdown()
        self.assertTrue(self.memory.mark_started())
