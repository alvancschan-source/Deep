from __future__ import annotations

import html
import re
import urllib.robotparser
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from urllib.parse import quote_plus, urljoin, urlparse
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class WebDocument:
    url: str
    title: str
    text: str
    links: tuple[str, ...]


class WebExplorer:
    SEARCH_ENDPOINTS = {
        "duckduckgo": "https://html.duckduckgo.com/html/?q={query}",
        "bing": "https://www.bing.com/search?q={query}",
        "google": "https://www.google.com/search?q={query}",
    }

    def __init__(self, timeout: float = 10.0, user_agent: str = "UDLCResearch/0.1") -> None:
        self.timeout = timeout
        self.user_agent = user_agent
        self.no_new_claims: dict[str, int] = {}

    def search_urls(self, knowledge_gaps: Iterable[str], providers: Iterable[str]) -> list[str]:
        urls: list[str] = []
        for gap in knowledge_gaps:
            query = quote_plus(" ".join(gap.split()))
            for provider in providers:
                if provider not in self.SEARCH_ENDPOINTS:
                    raise ValueError(f"Unsupported search provider: {provider}")
                urls.append(self.SEARCH_ENDPOINTS[provider].format(query=query))
        return urls

    def allowed(self, url: str) -> bool:
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(robots_url)
        try:
            parser.read()
        except OSError:
            return False
        return parser.can_fetch(self.user_agent, url)

    def fetch(self, url: str) -> WebDocument:
        if not self.allowed(url):
            raise PermissionError(f"robots.txt disallows or could not verify: {url}")
        request = Request(url, headers={"User-Agent": self.user_agent})
        with urlopen(request, timeout=self.timeout) as response:
            content_type = response.headers.get_content_charset() or "utf-8"
            body = response.read().decode(content_type, errors="replace")
        title_match = re.search(r"<title[^>]*>(.*?)</title>", body, re.I | re.S)
        title = self._strip_markup(title_match.group(1)) if title_match else url
        links = tuple(
            urljoin(url, html.unescape(match))
            for match in re.findall(r'href=["\']([^"\']+)', body, re.I)
            if match.startswith(("http", "/"))
        )
        return WebDocument(url, title, self._strip_markup(body), links)

    @staticmethod
    def _strip_markup(body: str) -> str:
        without_scripts = re.sub(r"<(script|style).*?>.*?</\1>", " ", body, flags=re.I | re.S)
        return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", without_scripts)).split())

    def crawl(
        self,
        seeds: Iterable[str],
        depth: int,
        consumer: Callable[[WebDocument], int],
    ) -> list[WebDocument]:
        bounded_depth = max(0, min(10, depth))
        queue = deque((url, 0) for url in seeds)
        visited: set[str] = set()
        documents: list[WebDocument] = []
        while queue:
            url, current_depth = queue.popleft()
            if url in visited or self.no_new_claims.get(url, 0) >= 2:
                continue
            visited.add(url)
            document = self.fetch(url)
            documents.append(document)
            new_claims = consumer(document)
            self.no_new_claims[url] = 0 if new_claims else self.no_new_claims.get(url, 0) + 1
            if current_depth < bounded_depth:
                queue.extend((link, current_depth + 1) for link in document.links)
        return documents
