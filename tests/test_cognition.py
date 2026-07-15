from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from conversation_memory import ConversationMemory
from domain_sharder import DomainSharder
from factor_memory import FactorMemory
from genesis_concepts import ConceptRegistry
from genesis_metacognition import MetacognitiveLoop
from genesis_social_reasoning import SocialReasoner
from genesis_trust import EmergentTrust
from plugin_base import TaskSpec
from plugins.web_explorer import WebDocument, WebExplorer
from versioning import VersionManager


class ConceptRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.memory = FactorMemory(Path(self.temporary.name) / "memory.db")
        self.registry = ConceptRegistry(self.memory)

    def tearDown(self) -> None:
        self.memory.close()
        self.temporary.cleanup()

    def test_create_normalizes_name(self) -> None:
        concept = self.registry.create_concept("Heavy Rain", "weather")
        self.assertEqual(concept.name, "heavy_rain")

    def test_create_is_idempotent(self) -> None:
        first = self.registry.create_concept("rain", "weather")
        second = self.registry.create_concept("rain", "other")
        self.assertEqual(first.id, second.id)

    def test_link_creates_causal_edge(self) -> None:
        rain = self.registry.create_concept("rain", "weather")
        wet = self.registry.create_concept("wet", "state")
        self.registry.link_concepts(rain, wet, "causes")
        self.assertTrue(self.memory.causal_graph().has_edge("rain", "wet"))

    def test_discover_extracts_concepts(self) -> None:
        concepts = self.registry.discover(["Rain changes soil"])
        self.assertEqual({concept.name for concept in concepts}, {"changes", "rain", "soil"})


class TrustTests(unittest.TestCase):
    def test_new_source_is_neutral(self) -> None:
        self.assertEqual(EmergentTrust().assess("source").state, "neutral")

    def test_consistent_source_emerges(self) -> None:
        trust = EmergentTrust().observe("source", "rain", True)
        self.assertEqual(trust.state, "consistent")

    def test_contradictory_source_is_isolated(self) -> None:
        trust = EmergentTrust().observe("source", "rain", False)
        self.assertEqual(trust.state, "isolated")

    def test_equal_evidence_returns_neutral(self) -> None:
        trust = EmergentTrust()
        trust.observe("source", "rain", True)
        result = trust.observe("source", "snow", False)
        self.assertEqual(result.state, "neutral")


class SocialAndMetacognitionTests(unittest.TestCase):
    def test_social_goal_for_query(self) -> None:
        state = SocialReasoner().infer(TaskSpec("why?", "query"), [])
        self.assertEqual(state.social_goal, "inform")

    def test_social_tone_for_sadness(self) -> None:
        state = SocialReasoner().infer(TaskSpec("I am sad", "unknown"), [])
        self.assertEqual(state.emotional_tone, "supportive")

    def test_relationship_stage_uses_history(self) -> None:
        history = [{"content": "x"}] * 10
        state = SocialReasoner().infer(TaskSpec("hello", "greet"), history)
        self.assertEqual(state.relationship_stage, "established")

    def test_metacognition_orders_largest_gap_first(self) -> None:
        objectives = MetacognitiveLoop().evaluate(
            {"prediction_accuracy": 0.9, "unexplained_residual": 0.8}
        )
        self.assertEqual(objectives[0].metric, "unexplained_residual")

    def test_metacognition_omits_resolved_metrics(self) -> None:
        objectives = MetacognitiveLoop().evaluate(
            {
                "prediction_accuracy": 1.0,
                "graph_sparsity": 0.0,
                "contradiction_density": 0.0,
                "unexplained_residual": 0.0,
            }
        )
        self.assertEqual(objectives, [])

    def test_objective_decomposition(self) -> None:
        objective = MetacognitiveLoop().evaluate({"graph_sparsity": 1.0})[0]
        self.assertGreater(len(MetacognitiveLoop().decompose(objective)), 0)


class ConversationAndVersionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.memory = FactorMemory(self.root / "memory.db")

    def tearDown(self) -> None:
        self.memory.close()
        self.temporary.cleanup()

    def test_conversation_remembers_turn(self) -> None:
        conversation = ConversationMemory(self.memory)
        conversation.remember("user", "hello")
        self.assertEqual(conversation.context()[0]["content"], "hello")

    def test_conversation_extracts_user_fact(self) -> None:
        conversation = ConversationMemory(self.memory, user_id="u1")
        conversation.remember("user", "My name is Ada.")
        self.assertEqual(self.memory.rows("user_profile")[0]["attribute"], "name")

    def test_recent_context_is_bounded(self) -> None:
        conversation = ConversationMemory(self.memory, recent_limit=2)
        for number in range(3):
            conversation.remember("user", str(number))
        self.assertEqual(len(conversation.context()), 2)

    def test_version_manager_finds_latest(self) -> None:
        manager = VersionManager(self.memory, self.root / "checkpoints")
        checkpoint = manager.checkpoint()
        self.assertEqual(manager.latest(), checkpoint)

    def test_version_manager_returns_none_without_checkpoint(self) -> None:
        manager = VersionManager(self.memory, self.root / "empty")
        self.assertIsNone(manager.latest())


class WebAndShardingTests(unittest.TestCase):
    def test_sharder_classifies_academic_pdf(self) -> None:
        shard = DomainSharder().classify("https://example.edu/paper.pdf", "Study")
        self.assertEqual((shard.tld, shard.content_type), (".edu", "academic"))

    def test_sharder_detects_mixed_language(self) -> None:
        shard = DomainSharder().classify("https://example.com", "你好 world")
        self.assertEqual(shard.language, "mixed")

    def test_search_urls_uses_requested_provider(self) -> None:
        urls = WebExplorer().search_urls(["causal graph"], ["duckduckgo"])
        self.assertIn("causal+graph", urls[0])

    def test_unknown_search_provider_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WebExplorer().search_urls(["gap"], ["unknown"])

    def test_markup_stripping(self) -> None:
        text = WebExplorer._strip_markup("<style>x</style><p>Hello &amp; world</p>")
        self.assertEqual(text, "Hello & world")

    def test_crawl_is_bounded_and_deduplicated(self) -> None:
        class FakeExplorer(WebExplorer):
            def fetch(self, url: str) -> WebDocument:
                return WebDocument(url, url, "text", ("https://example.com/next",))

        documents = FakeExplorer().crawl(
            ["https://example.com/start"], 1, lambda document: int(bool(document.text))
        )
        self.assertEqual(len(documents), 2)
