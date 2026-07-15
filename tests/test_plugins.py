from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from plugin_base import ProposedLink, TaskSpec
from plugins.deterministic_sim_engine import DeterministicSimulationEngine
from plugins.file_omni_processor import FileOmniProcessor
from plugins.ltc_scheduler import LTCScheduler
from plugins.nlg_dynamic import DynamicNLG
from plugins.nlu_basic import BasicNLU
from plugins.notears_lingam_engine import NotearsLingamEngine
from plugins.parallel_capture import ParallelCapture


class CausalEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = NotearsLingamEngine(minimum_strength=0.1)
        self.rows = [{"x": float(x), "y": float(2 * x)} for x in range(1, 6)]

    def test_discovers_linear_link(self) -> None:
        links = self.engine.discover(["x", "y"], self.rows)
        self.assertEqual((links[0].source, links[0].target), ("x", "y"))

    def test_coefficient_matches_slope(self) -> None:
        links = self.engine.discover(["x", "y"], self.rows)
        self.assertAlmostEqual(links[0].coefficient, 2.0)

    def test_skips_missing_data(self) -> None:
        self.assertEqual(self.engine.discover(["x", "z"], self.rows), [])

    def test_validation_scores_exact_relation(self) -> None:
        link = ProposedLink("x", "y", 2.0, 5)
        validated = self.engine.validate(link, self.rows)
        self.assertEqual(validated.validation_score, 1.0)

    def test_validation_requires_three_rows(self) -> None:
        link = ProposedLink("x", "y", 2.0, 2)
        validated = self.engine.validate(link, self.rows[:2])
        self.assertEqual(validated.validation_score, 0.0)

    def test_merge_chains(self) -> None:
        links = [
            ProposedLink("a", "b", 2.0, 5),
            ProposedLink("b", "c", 3.0, 4),
        ]
        merged = self.engine.merge_chains(links)
        indirect = next(link for link in merged if link.source == "a" and link.target == "c")
        self.assertEqual(indirect.coefficient, 6.0)

    def test_residual_entropy_zero_for_exact_relation(self) -> None:
        link = ProposedLink("x", "y", 2.0, 5)
        self.assertEqual(self.engine.residual_entropy(link, self.rows), 0.0)


class SimulationEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = DeterministicSimulationEngine()

    def test_exact_equation(self) -> None:
        result = self.engine.simulate({"y": lambda values: values["x"] * 2}, {"x": 3})
        self.assertEqual(result.values["y"], 6)
        self.assertEqual(result.confidence, 1.0)

    def test_intervention_overrides_equation(self) -> None:
        result = self.engine.simulate(
            {"y": lambda values: values["x"] * 2}, {"x": 3}, {"y": 10}
        )
        self.assertEqual(result.values["y"], 10)

    def test_unresolved_equation_reduces_confidence(self) -> None:
        result = self.engine.simulate({"y": lambda values: values["x"]}, {})
        self.assertLess(result.confidence, 1.0)

    def test_counterfactual_returns_delta(self) -> None:
        delta = self.engine.counterfactual(
            {"y": lambda values: values["x"] * 2}, {"x": 2}, {"x": 4}
        )
        self.assertEqual(delta["y"], 4)


class LanguagePluginTests(unittest.TestCase):
    def test_nlu_empty_requests_clarification(self) -> None:
        task = BasicNLU().parse("")
        self.assertEqual(task.intent, "clarify")
        self.assertEqual(task.confidence, 0.0)

    def test_nlu_detects_query(self) -> None:
        self.assertEqual(BasicNLU().parse("What is rain?").intent, "query")

    def test_nlu_extracts_entities(self) -> None:
        task = BasicNLU().parse("simulate x=2, y=3")
        self.assertEqual(task.entities, {"x": "2", "y": "3"})

    def test_nlu_detects_mixed_language(self) -> None:
        self.assertEqual(BasicNLU().parse("你好 world").language, "mixed")

    def test_nlg_realizes_meaning(self) -> None:
        output = DynamicNLG().realize(
            {"subject": "logic", "relation": "entails", "object": "wet"}
        )
        self.assertEqual(output, "Logic entails wet.")

    def test_nlg_varies_repeated_output(self) -> None:
        generator = DynamicNLG()
        meaning = {"subject": "logic", "relation": "entails", "object": "wet"}
        self.assertNotEqual(generator.realize(meaning), generator.realize(meaning))

    def test_nlg_rejects_empty_meaning(self) -> None:
        output = DynamicNLG().realize({})
        self.assertTrue(output.endswith("."))


class UtilityPluginTests(unittest.TestCase):
    def test_scheduler_has_twenty_neurons(self) -> None:
        self.assertEqual(LTCScheduler().neurons, 20)

    def test_scheduler_orders_higher_signal_first(self) -> None:
        scheduler = LTCScheduler()
        low = TaskSpec("a", "unknown", confidence=0.1)
        high = TaskSpec("a b", "query", propositions=("a", "b"))
        self.assertIs(scheduler.allocate([low, high], {})[0], high)

    def test_scheduler_learning_changes_state(self) -> None:
        scheduler = LTCScheduler()
        scheduler.learn(1.0)
        self.assertGreater(scheduler.state[0], 0.0)

    def test_parallel_capture_preserves_order(self) -> None:
        results = ParallelCapture(2).fetch(["b", "a"], lambda source: source.upper())
        self.assertEqual([result.content for result in results], ["B", "A"])

    def test_parallel_capture_records_errors(self) -> None:
        def fail(_: str) -> str:
            raise ValueError("bad")

        result = ParallelCapture(1).fetch(["x"], fail)[0]
        self.assertEqual(result.error, "ValueError")

    def test_file_processor_reads_text(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "note.txt"
            path.write_text("content", encoding="utf-8")
            self.assertEqual(FileOmniProcessor().process(path)[0]["text"], "content")

    def test_file_processor_rejects_binary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "item.bin"
            path.write_bytes(b"x")
            with self.assertRaises(ValueError):
                FileOmniProcessor().process(path)
