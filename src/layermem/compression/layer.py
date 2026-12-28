"""Count-driven, online L1 -> L2 -> L3 -> L4 compression."""

from __future__ import annotations

import logging
from typing import Any, Callable, List, Optional, Sequence

from layermem.configs.config import LayerMemConfig
from layermem.core.schema import Entry
from layermem.pipeline.clusterer import Clusterer
from layermem.prompts import compression as prompts
from layermem.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


class LayerCompressor:
    def __init__(
        self,
        store: VectorStore,
        embedder: Any,
        llm: Any,
        config: Optional[LayerMemConfig] = None,
        clusterer: Optional[Clusterer] = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.config = config or LayerMemConfig()
        self.clusterer = clusterer or Clusterer(store, embedder, self.config)

    def on_topic_batch(
        self,
        topic_id: str,
        entry_type: str,
        new_entries: Sequence[Entry],
    ) -> List[Entry]:
        """Compress one affected L1 topic and recursively promote its summary."""
        if not new_entries:
            return []
        if self.store.count(
            entry_type=entry_type, layer="L1", current_topic_id=topic_id
        ) < self.config.K_count:
            return []

        summaries: List[Entry] = []
        l2 = self._upsert_l2(topic_id, entry_type, list(new_entries))
        summaries.append(l2)
        l3 = self._promote(l2, "L2", "L3", entry_type)
        if l3 is not None:
            summaries.append(l3)
            l4 = self._promote(l3, "L3", "L4", entry_type)
            if l4 is not None:
                summaries.append(l4)
        return summaries

    def on_write(
        self, topic_id: Optional[str], entry_type: str, new_entries: Optional[Sequence[Entry]] = None
    ) -> List[Entry]:
        """Compatibility wrapper for callers that flush one topic at a time."""
        if not topic_id:
            return []
        entries = list(new_entries or self.clusterer.topic_entries(topic_id, entry_type, "L1"))
        return self.on_topic_batch(topic_id, entry_type, entries)

    def _upsert_l2(self, source_topic_id: str, entry_type: str, new_entries: List[Entry]) -> Entry:
        existing = self._source_node("L2", entry_type, source_topic_id)
        parts = []
        if existing is not None:
            parts.append(f"Existing L2 summary:\n{existing.memory}")
        parts.append("New L1 memories:\n" + "\n".join(f"- {entry.memory}" for entry in new_entries))
        text = self._generate(
            prompts.L2_PROMPTS[entry_type].format(entries="\n\n".join(parts)),
            on_failure=lambda: "; ".join(entry.memory for entry in new_entries),
        )
        if existing is None:
            entry = Entry(
                entry_type=entry_type,
                layer="L2",
                memory=text,
                source_topic_id=source_topic_id,
            )
            self._persist_new(entry)
            logger.debug("created L2 source_topic=%s", source_topic_id[:8])
            return entry

        existing.memory = text
        self._persist_existing(existing)
        logger.debug("updated L2 source_topic=%s", source_topic_id[:8])
        return existing

    def _promote(
        self,
        source_node: Entry,
        source_layer: str,
        target_layer: str,
        entry_type: str,
    ) -> Optional[Entry]:
        source_topic_id = source_node.current_topic_id
        if not source_topic_id:
            return None
        if self.store.count(
            entry_type=entry_type,
            layer=source_layer,
            current_topic_id=source_topic_id,
        ) < self.config.K_count:
            return None

        source_entries = self.clusterer.topic_entries(
            source_topic_id, entry_type, source_layer
        )
        existing = self._source_node(target_layer, entry_type, source_topic_id)
        body = "\n".join(f"- {entry.memory}" for entry in source_entries)
        prompt = {
            "L3": prompts.L3_PROMPTS[entry_type],
            "L4": prompts.L4_PROMPTS[entry_type],
        }[target_layer]
        placeholder = "summaries" if target_layer == "L3" else "portraits"
        fallback = " ".join(entry.memory for entry in source_entries)
        text = self._generate(prompt.format(**{placeholder: body}), on_failure=lambda: fallback)

        if existing is None:
            entry = Entry(
                entry_type=entry_type,
                layer=target_layer,
                memory=text,
                source_topic_id=source_topic_id,
            )
            self._persist_new(entry)
            logger.debug("created %s source_topic=%s", target_layer, source_topic_id[:8])
            return entry

        existing.memory = text
        self._persist_existing(existing)
        logger.debug("updated %s source_topic=%s", target_layer, source_topic_id[:8])
        return existing

    def _source_node(self, layer: str, entry_type: str, source_topic_id: str) -> Optional[Entry]:
        matches = self.store.scroll(
            limit=2,
            entry_type=entry_type,
            layer=layer,
            source_topic_id=source_topic_id,
        )
        if len(matches) > 1:
            raise RuntimeError(
                f"Expected one {layer} node for source topic {source_topic_id}, found {len(matches)}"
            )
        return matches[0] if matches else None

    def _persist_new(self, entry: Entry) -> None:
        assignment = self.clusterer.assign(entry, layer=entry.layer)
        entry.current_topic_id = assignment.topic_id
        self.store.upsert(entry, assignment.vector)

    def _persist_existing(self, entry: Entry) -> None:
        vector = self.embedder.embed(entry.memory)
        self.store.upsert(entry, vector)

    def _generate(self, prompt: str, on_failure: Callable[[], str]) -> str:
        try:
            text, _ = self.llm.generate_response([{"role": "user", "content": prompt}])
        except Exception as exc:  # pragma: no cover - provider dependent
            logger.warning("compression call failed (%s); using fallback text", exc)
            return on_failure()
        return (text or "").strip() or on_failure()
