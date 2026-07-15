from __future__ import annotations

import hashlib
from collections.abc import Mapping

from plugin_base import NLGEngine


class DynamicNLG(NLGEngine):
    def __init__(self) -> None:
        self._seen: set[str] = set()

    def realize(self, meaning: Mapping[str, object]) -> str:
        subject = self._words(meaning.get("subject", meaning.get("core_concept", "reasoning")))
        relation = self._words(meaning.get("relation", "supports"))
        obj = self._words(meaning.get("object", meaning.get("conclusion", "the conclusion")))
        evidence = meaning.get("evidence")
        confidence = meaning.get("confidence")
        parts = [subject, relation, obj]
        if evidence:
            parts.extend(("because", self._words(evidence)))
        if confidence is not None:
            parts.extend(("with", self._confidence_word(self._number(confidence)), "support"))
        sentence = " ".join(part for part in parts if part).strip()
        if not sentence:
            raise ValueError("meaning representation contains no realizable content")
        sentence = sentence[0].upper() + sentence[1:]
        digest = hashlib.sha256(sentence.encode("utf-8")).hexdigest()
        if digest in self._seen:
            sentence = self._vary(sentence, len(self._seen))
            digest = hashlib.sha256(sentence.encode("utf-8")).hexdigest()
        self._seen.add(digest)
        return sentence + ("" if sentence.endswith((".", "!", "?")) else ".")

    @staticmethod
    def _words(value: object) -> str:
        if isinstance(value, tuple | list):
            return " ".join(str(item) for item in value)
        return str(value).strip()

    @staticmethod
    def _number(value: object) -> float:
        if isinstance(value, int | float | str):
            return float(value)
        raise TypeError("confidence must be numeric")

    @staticmethod
    def _confidence_word(confidence: float) -> str:
        if confidence == 1.0:
            return "complete"
        if confidence >= 0.75:
            return "strong"
        if confidence >= 0.5:
            return "partial"
        return "limited"

    @staticmethod
    def _vary(sentence: str, variation: int) -> str:
        words = sentence.split()
        if len(words) < 3:
            return f"{sentence} {variation}"
        rotation = variation % len(words)
        return " ".join(words[rotation:] + words[:rotation])
