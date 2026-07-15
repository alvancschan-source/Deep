from __future__ import annotations

import re

from plugin_base import NLUEngine, TaskSpec


class BasicNLU(NLUEngine):
    def parse(self, text: str) -> TaskSpec:
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return TaskSpec(text, "clarify", confidence=0.0)
        language = self._language(cleaned)
        intent = self._intent(cleaned)
        entities = {
            key.casefold(): value.strip()
            for key, value in re.findall(r"\b([A-Za-z_]\w*)\s*=\s*([^,;]+)", cleaned)
        }
        propositions = self._propositions(cleaned)
        confidence = 1.0 if intent != "unknown" else 0.4
        return TaskSpec(cleaned, intent, entities, propositions, confidence, language)

    @staticmethod
    def _language(text: str) -> str:
        has_cjk = bool(re.search(r"[\u3400-\u9fff]", text))
        has_latin = bool(re.search(r"[A-Za-z]", text))
        if has_cjk and has_latin:
            return "mixed"
        return "yue" if has_cjk else "en"

    @staticmethod
    def _intent(text: str) -> str:
        lowered = text.casefold()
        if re.match(r"^(hello|hi|hey|你好|早晨)\b", lowered):
            return "greet"
        if lowered.startswith(("remember ", "learn ", "記住")):
            return "teach"
        if "simulate" in lowered or "counterfactual" in lowered or "如果" in lowered:
            return "simulate"
        if "cause" in lowered or "causal" in lowered or "導致" in lowered:
            return "causal"
        if lowered.endswith("?") or lowered.startswith(("prove ", "is ", "why ", "what ", "點解")):
            return "query"
        if lowered.startswith(("do ", "run ", "create ", "建立")):
            return "command"
        return "unknown"

    @staticmethod
    def _propositions(text: str) -> tuple[str, ...]:
        normalized = text.casefold().replace("then", "->")
        parts = re.split(r"[.;]|\band\b(?=\s+(?:if|not)\b)", normalized)
        return tuple(part.strip(" ?") for part in parts if part.strip(" ?"))
