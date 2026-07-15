from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlparse


@dataclass(frozen=True)
class DomainShard:
    tld: str
    content_type: str
    language: str


class DomainSharder:
    def __init__(self) -> None:
        self.activity: Counter[DomainShard] = Counter()

    def classify(self, url: str, text: str = "", content_type: str = "") -> DomainShard:
        parsed = urlparse(url)
        suffix = PurePosixPath(parsed.hostname or "").suffix.casefold() or "unknown"
        kind = self._content_kind(parsed.path, content_type)
        language = self._language(text)
        shard = DomainShard(suffix, kind, language)
        self.activity[shard] += 1
        return shard

    @staticmethod
    def _content_kind(path: str, content_type: str) -> str:
        lowered = f"{path} {content_type}".casefold()
        if "pdf" in lowered or "academic" in lowered or "paper" in lowered:
            return "academic"
        if "gov" in lowered or "government" in lowered:
            return "government"
        if "forum" in lowered or "discussion" in lowered:
            return "forum"
        if "news" in lowered or "article" in lowered:
            return "news"
        return "general"

    @staticmethod
    def _language(text: str) -> str:
        cjk = len(re.findall(r"[\u3400-\u9fff]", text))
        latin = len(re.findall(r"[A-Za-z]", text))
        if cjk and latin:
            return "mixed"
        if cjk:
            return "zh"
        return "en" if latin else "unknown"

    def least_active(self) -> DomainShard | None:
        if not self.activity:
            return None
        return min(self.activity, key=lambda shard: (self.activity[shard], repr(shard)))
