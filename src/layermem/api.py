from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Dict, List, Optional

from layermem.compression.layer import LayerCompressor
from layermem.configs.config import LayerMemConfig
from layermem.core.schema import Entry
from layermem.memory.embedder import EmbedderFactory
from layermem.memory.llm import LLMFactory
from layermem.pipeline.buffer import DialogBuffer, Message
from layermem.pipeline.clusterer import Clusterer
from layermem.pipeline.extractor import Extractor
from layermem.retrieval.retriever import RetrievalResult, Retriever
from layermem.retrieval.router import RetrievalRouter
from layermem.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


class LayerMemory:
    def __init__(
        self,
        config: Optional[LayerMemConfig] = None,
        embedder: Any = None,
        llm: Any = None,
        store: Optional[VectorStore] = None,
    ) -> None:
        self.config = config or LayerMemConfig()
        self.embedder = embedder or EmbedderFactory.from_config(self.config.embedder)
        self.llm = llm or LLMFactory.from_config(self.config.llm)
        self.store = store or VectorStore(
            path=self.config.qdrant_path,
            collection_name=self.config.collection_name,
            embedding_dims=self._embedding_dims(),
            sparse_dim=self.config.sparse_dim,
            on_disk=self.config.on_disk,
        )
        self.store.connect()
        self.buffer = DialogBuffer(
            turn_threshold=self.config.buffer_turn_threshold,
            token_threshold=self.config.buffer_token_threshold,
        )
        self.extractor = Extractor(self.llm, self.config)
        self.clusterer = Clusterer(self.store, self.embedder, self.config)
        self.compressor = LayerCompressor(
            self.store, self.embedder, self.llm, self.config, self.clusterer
        )
        self.router = RetrievalRouter(self.llm)
        self.retriever = Retriever(self.store, self.embedder, self.config)

    def add(self, messages: List[Message]) -> None:
        for message in messages:
            self.buffer.add(message)
            if self.buffer.should_flush():
                self.flush()

    def flush(self) -> Dict[str, int]:
        batch = self.buffer.drain()
        if not batch:
            return {"factual": 0, "relational": 0}
        atoms = self.extractor.extract(batch) # 从对话中提取出原子记忆
        affected: Dict[tuple[str, str], List[Entry]] = {}
        for entry_type in ("factual", "relational"):
            for entry in atoms[entry_type]:
                written = self._write_clustered(entry)
                if written.current_topic_id:
                    affected.setdefault((entry_type, written.current_topic_id), []).append(written)
        for (entry_type, topic_id), entries in affected.items():
            self.compressor.on_topic_batch(topic_id, entry_type, entries)
        return {key: len(value) for key, value in atoms.items()}

    # 计算 embedding + 匹配/创建主题 + 设置current_topic_id + 最后写入Qdrant
    def _write_clustered(self, entry: Entry) -> Entry:
        assignment = self.clusterer.assign(entry, layer="L1")
        entry.current_topic_id = assignment.topic_id
        self.store.upsert(entry, assignment.vector)
        return entry

    def retrieve(self, query: str, k: Optional[int] = None) -> List[str]:
        return self.retrieve_detailed(query, k=k).memories

    def retrieve_detailed(self, query: str, k: Optional[int] = None) -> RetrievalResult:
        plan = self.router.plan(query)
        result = self.retriever.retrieve(query, plan, k=k)
        logger.debug("retrieved tracks=%s n=%d", result.tracks_used, len(result.memories))
        return result

    def close(self) -> None:
        self.store.close()

    def delete(self, entry_id: str) -> bool:
        if self.store.get_by_id(entry_id) is None:
            return False
        self.store.delete([entry_id])
        return True

    def update(self, entry_id: str, patch: Dict[str, Any]) -> bool:
        entry = self.store.get_by_id(entry_id)
        if entry is None:
            return False
        allowed = {"memory", "current_topic_id", "source_topic_id", "layer"}
        unknown = set(patch) - allowed
        if unknown:
            raise ValueError(f"Unsupported update fields: {sorted(unknown)}")
        updated = replace(entry, **patch)
        self.store.upsert(updated, self.embedder.embed(updated.memory))
        return True

    def stats(self) -> Dict[str, Any]:
        by_layer = {layer: self.store.count(layer=layer) for layer in ("L1", "L2", "L3", "L4")}
        by_type = {entry_type: self.store.count(entry_type=entry_type) for entry_type in ("factual", "relational")}
        return {
            "total": sum(by_type.values()),
            "by_layer": by_layer,
            "by_type": by_type,
            "embedder": self.embedder.get_stats() if hasattr(self.embedder, "get_stats") else {},
            "llm": self.llm.get_stats() if hasattr(self.llm, "get_stats") else {},
        }

    def _embedding_dims(self) -> int:
        dims = getattr(self.config.embedder, "embedding_dims", None)
        if dims:
            return int(dims)
        probe = self.embedder.embed("dimension probe")
        dims = getattr(self.config.embedder, "embedding_dims", None) or len(probe)
        return int(dims)
