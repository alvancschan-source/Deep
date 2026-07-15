from __future__ import annotations

import unittest

from plugins.z3_pydatalog_engine import Z3PyDatalogEngine


class LogicEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = Z3PyDatalogEngine()

    def test_consistent_atom(self) -> None:
        self.assertTrue(self.engine.check_consistency(["rain"]))

    def test_detects_direct_contradiction(self) -> None:
        self.assertFalse(self.engine.check_consistency(["rain", "not rain"]))

    def test_proves_asserted_fact(self) -> None:
        result = self.engine.prove("rain", ["rain"])
        self.assertTrue(result.proved)

    def test_does_not_prove_unknown_fact(self) -> None:
        result = self.engine.prove("wet", ["rain"])
        self.assertFalse(result.proved)

    def test_proves_modus_ponens(self) -> None:
        result = self.engine.prove("wet", ["rain", "rain -> wet"])
        self.assertTrue(result.proved)
        self.assertEqual(result.steps[-1].rule, "modus ponens")

    def test_understands_if_then_form(self) -> None:
        result = self.engine.prove("wet", ["rain", "if rain then wet"])
        self.assertTrue(result.proved)

    def test_proves_conjunctive_premise(self) -> None:
        result = self.engine.prove("grow", ["rain", "sun", "rain and sun -> grow"])
        self.assertTrue(result.proved)

    def test_chains_rules(self) -> None:
        result = self.engine.prove("slip", ["rain", "rain -> wet", "wet -> slip"])
        self.assertTrue(result.proved)
        self.assertEqual(len(result.steps), 3)

    def test_inconsistent_knowledge_has_no_proof(self) -> None:
        result = self.engine.prove("wet", ["rain", "not rain", "rain -> wet"])
        self.assertFalse(result.proved)
        self.assertFalse(result.consistent)

    def test_explain_returns_serializable_steps(self) -> None:
        result = self.engine.prove("wet", ["rain", "rain -> wet"])
        explanation = self.engine.explain(result)
        self.assertEqual(explanation[-1]["conclusion"], "wet")

    def test_normalization_is_case_insensitive(self) -> None:
        result = self.engine.prove("WET", ["RAIN", "IF RAIN THEN WET"])
        self.assertTrue(result.proved)

    def test_negated_conclusion(self) -> None:
        result = self.engine.prove("not dry", ["not dry"])
        self.assertTrue(result.proved)
