from __future__ import annotations

import re
from collections import deque

from factor_memory import FactorMemory


class ConversationMemory:
    def __init__(
        self,
        memory: FactorMemory,
        session_id: str = "default",
        user_id: str = "default",
        recent_limit: int = 50,
    ) -> None:
        self.memory = memory
        self.session_id = session_id
        self.user_id = user_id
        self.recent: deque[dict[str, object]] = deque(maxlen=recent_limit)
        for row in self.memory.rows("chat_history")[-recent_limit:]:
            if row["session_id"] == session_id:
                self.recent.append(row)

    def remember(self, speaker: str, content: str) -> int:
        row_id = self.memory.add_chat(self.session_id, speaker, content)
        self.recent.append({"id": row_id, "speaker": speaker, "content": content})
        if speaker == "user":
            self._extract_user_facts(content)
        return row_id

    def context(self) -> tuple[dict[str, object], ...]:
        return tuple(self.recent)

    def _extract_user_facts(self, text: str) -> None:
        patterns = (
            r"\bmy\s+([A-Za-z_]\w*)\s+is\s+([^.;]+)",
            r"\bi am\s+([^.;]+)",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.I):
                if len(match.groups()) == 2:
                    attribute, value = match.groups()
                else:
                    attribute, value = "description", match.group(1)
                self.memory.add_user_fact(self.user_id, attribute.casefold(), value.strip())
