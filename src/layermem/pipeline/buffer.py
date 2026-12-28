from __future__ import annotations

from typing import Any, Dict, List, Optional

from layermem.core.schema import Message

try:  # tiktoken is a declared dependency, but never let counting break a run
    import tiktoken

    _ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - defensive
    _ENCODER = None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENCODER is not None:
        try:
            return len(_ENCODER.encode(text))
        except Exception:  # pragma: no cover - defensive
            pass
    return max(1, len(text) // 4)


class DialogBuffer:

    def __init__(self, turn_threshold: int = 10, token_threshold: int = 4096) -> None:
        self.turn_threshold = turn_threshold
        self.token_threshold = token_threshold
        self._messages: List[Message] = []
        self._tokens = 0

    def add(self, message: Message) -> None:
        content = message.get("content") or ""
        if not str(content).strip():
            return
        self._messages.append(dict(message))
        self._tokens += count_tokens(str(content))

    def add_messages(self, messages: List[Message]) -> None:
        for message in messages:
            self.add(message)

    @property
    def pending_turns(self) -> int:
        return len(self._messages)

    @property
    def pending_tokens(self) -> int:
        return self._tokens

    def should_flush(self) -> bool:
        if not self._messages:
            return False
        return (
            len(self._messages) >= self.turn_threshold
            or self._tokens >= self.token_threshold
        )

    def drain(self) -> List[Message]:
        batch = self._messages
        self._messages = []
        self._tokens = 0
        return batch

    def peek(self) -> List[Message]:
        return list(self._messages)


def session_to_messages(session: Any) -> List[Message]:
    messages: List[Message] = []
    for message in getattr(session, "messages", []):
        metadata: Dict[str, Any] = dict(getattr(message, "metadata", {}) or {})
        messages.append(
            {
                "role": getattr(message, "role", "user"),
                "content": getattr(message, "content", ""),
                "timestamp": getattr(message, "timestamp", None),
                "speaker_name": metadata.get("name"),
                "session_id": getattr(session, "id", None) or getattr(session, "session_id", None),
            }
        )
    return messages
