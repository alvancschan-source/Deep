from __future__ import annotations

from collections.abc import Mapping

from plugins.nlg_dynamic import DynamicNLG


class GenesisLanguage:
    def __init__(self, generator: DynamicNLG | None = None) -> None:
        self.generator = generator or DynamicNLG()

    def speak(self, meaning: Mapping[str, object]) -> str:
        return self.generator.realize(meaning)
