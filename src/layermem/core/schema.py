from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

Message = Dict[str, Any]

ENTRY_TYPES = ("factual", "relational")
LAYERS = ("L1", "L2", "L3", "L4")


@dataclass
class Entry:

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    entry_type: str = "factual"
    layer: str = "L1"
    memory: str = ""
    current_topic_id: Optional[str] = None
    source_topic_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.entry_type not in ENTRY_TYPES:
            raise ValueError(
                f"Unknown entry_type {self.entry_type!r}; expected one of {ENTRY_TYPES}"
            )
        if self.layer not in LAYERS:
            raise ValueError(f"Unknown layer {self.layer!r}; expected one of {LAYERS}")
        if self.layer == "L1" and self.source_topic_id is not None:
            raise ValueError("L1 nodes cannot have source_topic_id")
        if self.layer != "L1" and not self.source_topic_id:
            raise ValueError(f"{self.layer} nodes require source_topic_id")

    @property
    def topic_id(self) -> Optional[str]:
        """Compatibility alias for older callers."""
        return self.current_topic_id

    @topic_id.setter
    def topic_id(self, value: Optional[str]) -> None:
        self.current_topic_id = value

    def payload(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, [], "")}


def entry_from_payload(payload: Dict[str, Any]) -> Entry:
    payload = dict(payload)
    payload["id"] = str(payload.get("id"))
    if payload.get("current_topic_id") is None and payload.get("topic_id") is not None:
        payload["current_topic_id"] = payload["topic_id"]
    fields = set(Entry.__dataclass_fields__)
    return Entry(**{k: v for k, v in payload.items() if k in fields})
