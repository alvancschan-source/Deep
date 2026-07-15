from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from plugin_base import TaskSpec


@dataclass(frozen=True)
class SocialState:
    social_goal: str
    emotional_tone: str
    relationship_stage: str


class SocialReasoner:
    def infer(self, task: TaskSpec, history: Sequence[dict[str, object]]) -> SocialState:
        tone = self._tone(task.raw_text)
        goal = {
            "greet": "establish_contact",
            "query": "inform",
            "command": "coordinate",
            "teach": "acknowledge_learning",
            "simulate": "explain_consequence",
            "causal": "examine_causation",
        }.get(task.intent, "clarify")
        turns = len(history)
        stage = "new" if turns == 0 else "developing" if turns < 10 else "established"
        return SocialState(goal, tone, stage)

    @staticmethod
    def _tone(text: str) -> str:
        lowered = text.casefold()
        if any(token in lowered for token in ("angry", "hate", "嬲", "憤怒")):
            return "calm"
        if any(token in lowered for token in ("sad", "hurt", "難過", "傷心")):
            return "supportive"
        if any(token in lowered for token in ("great", "happy", "開心", "正")):
            return "warm"
        if "/s" in lowered or "yeah right" in lowered:
            return "measured"
        return "neutral"
