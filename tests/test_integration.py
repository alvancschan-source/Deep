from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cot_engine import CoTEngine
from factor_memory import FactorMemory
from plugin_base import TaskSpec
from plugin_registry import PluginRegistry
from plugins.deterministic_sim_engine import DeterministicSimulationEngine
from plugins.notears_lingam_engine import NotearsLingamEngine
from plugins.z3_pydatalog_engine import Z3PyDatalogEngine
from task_interface import TaskInterface
from universal_capture import UniversalCapture

ROOT = Path(__file__).resolve().parents[1]


class RegistryTests(unittest.TestCase):
    def test_loads_all_configured_roles(self) -> None:
        registry = PluginRegistry(ROOT / "config" / "udlc.yaml")
        registry.load()
        self.assertEqual(
            set(registry.roles),
            {"causal", "logic", "nlg", "nlu", "scheduler", "simulation"},
        )

    def test_get_loads_lazily(self) -> None:
        registry = PluginRegistry(ROOT / "config" / "udlc.yaml")
        self.assertIsInstance(registry.get("logic"), Z3PyDatalogEngine)

    def test_unknown_role_raises(self) -> None:
        registry = PluginRegistry(ROOT / "config" / "udlc.yaml")
        with self.assertRaises(KeyError):
            registry.get("unknown")

    def test_unchanged_config_does_not_reload(self) -> None:
        registry = PluginRegistry(ROOT / "config" / "udlc.yaml")
        registry.load()
        self.assertFalse(registry.reload_if_changed())


class CoTEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.memory = FactorMemory(Path(self.temporary.name) / "memory.db")
        self.engine = CoTEngine(
            Z3PyDatalogEngine(),
            NotearsLingamEngine(),
            DeterministicSimulationEngine(),
            self.memory,
        )

    def tearDown(self) -> None:
        self.memory.close()
        self.temporary.cleanup()

    def test_affordance_prefers_logic_for_propositions(self) -> None:
        task = TaskSpec("rain wet", "query", propositions=("rain", "wet"))
        scores = self.engine.affordances(task)
        self.assertGreater(scores["logic"], scores["memory"])

    def test_reason_returns_proof_trace(self) -> None:
        task = TaskSpec(
            "prove wet from rain, rain -> wet",
            "query",
            propositions=("rain", "rain -> wet", "wet"),
        )
        result = self.engine.reason(task)
        self.assertEqual(result["engine_used"], "logic")
        self.assertTrue(result["result"]["proved"])

    def test_memory_path_finds_concept(self) -> None:
        self.memory.add_factor("rain", "water from sky")
        task = TaskSpec("rain", "teach")
        result = self.engine.reason(task)
        self.assertEqual(result["engine_used"], "memory")

    def test_simulation_path_parses_numeric_entities(self) -> None:
        task = TaskSpec("simulate x=2", "simulate", entities={"x": "2"})
        result = self.engine.reason(task)
        self.assertEqual(result["result"]["values"], {"x": 2.0})


class TaskInterfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.interface = TaskInterface(
            ROOT / "config" / "udlc.yaml",
            Path(self.temporary.name) / "memory.db",
            "test",
        )

    def tearDown(self) -> None:
        self.interface.close()
        self.temporary.cleanup()

    def test_process_returns_engine_metadata(self) -> None:
        result = self.interface.process("prove wet from rain, rain -> wet")
        self.assertEqual(result["engine_used"], "logic")

    def test_chat_persists_both_turns(self) -> None:
        self.interface.chat("What is rain?")
        self.assertEqual(len(self.interface.memory.rows("chat_history")), 2)

    def test_chat_returns_dynamic_sentence(self) -> None:
        response = self.interface.chat("prove wet from rain, rain -> wet")
        self.assertTrue(response.endswith("."))

    def test_process_adds_social_state(self) -> None:
        result = self.interface.process("What is rain?")
        self.assertEqual(result["social"].social_goal, "inform")


class CaptureIntegrationTests(unittest.TestCase):
    def test_scan_drop_processes_each_file_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "note.txt").write_text("hello", encoding="utf-8")
            capture = UniversalCapture()
            self.assertEqual(len(capture.scan_drop(root)), 1)
            self.assertEqual(capture.scan_drop(root), [])
