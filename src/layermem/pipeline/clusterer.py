from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from layermem.configs.config import LayerMemConfig
from layermem.core.schema import Entry
from layermem.storage.vector_store import VectorStore


@dataclass
class Assignment:
    topic_id: str
    is_new_topic: bool
    vector: Sequence[float]
    similarity: float = 0.0


class Clusterer:

    def __init__(self, store: VectorStore, embedder: Any, config: Optional[LayerMemConfig] = None) -> None:
        self.store = store
        self.embedder = embedder
        self.config = config or LayerMemConfig()

    def assign(
        self,
        entry: Entry,
        layer: str,
    ) -> Assignment:
        vector = self.embedder.embed(entry.memory)
        neighbours = self.store.search(
            vector,
            limit=20,
            entry_type=entry.entry_type,
            layer=layer,
        )
        for candidate, score in neighbours:
            if candidate.current_topic_id and score >= self.config.theta_cluster:
                return Assignment(topic_id=candidate.current_topic_id, is_new_topic=False, vector=vector, similarity=score)
        best_score = neighbours[0][1] if neighbours else 0.0
        return Assignment(topic_id=str(uuid.uuid4()), is_new_topic=True, vector=vector, similarity=best_score)

    def topic_entries(
        self,
        topic_id: str,
        entry_type: str,
        layer: str,
        limit: int = 10000,
    ) -> List[Entry]:
        return self.store.scroll(
            limit=limit,
            entry_type=entry_type,
            layer=layer,
            current_topic_id=topic_id,
        )
