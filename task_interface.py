from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

from conversation_memory import ConversationMemory
from cot_engine import CoTEngine
from factor_memory import FactorMemory
from genesis_language import GenesisLanguage
from genesis_social_reasoning import SocialReasoner
from plugin_base import CausalEngine, LogicEngine, NLUEngine, SimulationEngine
from plugin_registry import PluginRegistry


class TaskInterface:
    def __init__(
        self,
        config_path: str | Path = "config/udlc.yaml",
        db_path: str | Path = "data/factors.db",
        session_id: str = "default",
    ) -> None:
        self.registry = PluginRegistry(config_path)
        self.registry.load()
        self.memory = FactorMemory(db_path)
        self.conversation = ConversationMemory(self.memory, session_id=session_id)
        self.social = SocialReasoner()
        self.language = GenesisLanguage()
        nlu = self.registry.get("nlu")
        logic = self.registry.get("logic")
        causal = self.registry.get("causal")
        simulation = self.registry.get("simulation")
        if not isinstance(nlu, NLUEngine):
            raise TypeError("nlu plugin does not implement NLUEngine")
        if not isinstance(logic, LogicEngine):
            raise TypeError("logic plugin does not implement LogicEngine")
        if not isinstance(causal, CausalEngine):
            raise TypeError("causal plugin does not implement CausalEngine")
        if not isinstance(simulation, SimulationEngine):
            raise TypeError("simulation plugin does not implement SimulationEngine")
        self.nlu = nlu
        self.reasoner = CoTEngine(logic, causal, simulation, self.memory)

    def process(self, query: str) -> dict[str, object]:
        task = self.nlu.parse(query)
        result = self.reasoner.reason(task)
        result["social"] = self.social.infer(task, list(self.conversation.context()))
        return result

    def chat(self, query: str) -> str:
        self.conversation.remember("user", query)
        reasoning = self.process(query)
        result = reasoning["result"]
        if not isinstance(result, Mapping):
            raise TypeError("reasoner result must be a mapping")
        conclusion = result.get(
            "conclusion",
            result.get("values", result.get("matches", "unknown")),
        )
        proved = result.get("proved")
        if proved is True:
            relation = "entails"
        elif proved is False:
            relation = "does not establish"
        else:
            relation = "yields"
        response = self.language.speak(
            {
                "subject": reasoning["engine_used"],
                "relation": relation,
                "object": conclusion,
                "evidence": self._evidence(result),
                "confidence": reasoning["confidence"],
            }
        )
        self.conversation.remember("assistant", response)
        return response

    @staticmethod
    def _evidence(result: Mapping[str, object]) -> str:
        proof = result.get("proof")
        if isinstance(proof, list):
            return f"{len(proof)} proof steps"
        return ", ".join(sorted(str(key) for key in result if key != "confidence"))

    def close(self) -> None:
        self.memory.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--config", default="config/udlc.yaml")
    parser.add_argument("--database", default="data/factors.db")
    arguments = parser.parse_args()
    interface = TaskInterface(arguments.config, arguments.database)
    try:
        print(interface.chat(arguments.query))
    finally:
        interface.close()


if __name__ == "__main__":
    main()
