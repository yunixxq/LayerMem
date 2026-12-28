from __future__ import annotations

import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from qdrant_client import QdrantClient, models

from layermem.core.schema import ENTRY_TYPES, Entry, entry_from_payload

logger = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "sparse"
INDEXED_FIELDS = ("layer", "current_topic_id", "source_topic_id")
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have i in is it its of on or that the to was were will with".split()
)


def _hash_token(token: str, dim: int) -> int:
    from zlib import crc32

    return crc32(token.encode("utf-8")) % dim


def sparse_encode(text: str, dim: int) -> models.SparseVector:
    counts: Dict[int, float] = {}
    for token in _TOKEN_RE.findall(text.lower()):
        if token in _STOPWORDS or len(token) < 2:
            continue
        index = _hash_token(token, dim)
        counts[index] = counts.get(index, 0.0) + 1.0
    indices = sorted(counts)
    return models.SparseVector(indices=indices, values=[counts[i] for i in indices])


class VectorStore:
    """Qdrant storage with one physical collection per memory track."""

    def __init__(
        self,
        path: str,
        collection_name: str,
        embedding_dims: int,
        sparse_dim: int = 2 ** 20,
        on_disk: bool = True,
        client: Optional[QdrantClient] = None,
    ) -> None:
        self.path = path
        self.collection_name = collection_name
        self.embedding_dims = embedding_dims
        self.sparse_dim = sparse_dim
        self._on_disk = on_disk
        self._client = client

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            raise RuntimeError("VectorStore.connect() must be called first")
        return self._client

    def collection_for(self, entry_type: str) -> str:
        if entry_type not in ENTRY_TYPES:
            raise ValueError(f"Unknown entry_type {entry_type!r}; expected {ENTRY_TYPES}")
        return f"{self.collection_name}_{entry_type}"

    def _collections(self, entry_type: Optional[str | Sequence[str]] = None) -> List[str]:
        if entry_type is None:
            types = ENTRY_TYPES
        elif isinstance(entry_type, (list, tuple, set)):
            types = tuple(entry_type)
        else:
            types = (entry_type,)
        return [self.collection_for(memory_type) for memory_type in types]

    def connect(self, path: Optional[str] = None) -> "VectorStore":
        self._client = QdrantClient(path=path or self.path)
        self.ensure_collections()
        return self

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def ensure_collections(self) -> None:
        for entry_type in ENTRY_TYPES:
            name = self.collection_for(entry_type)
            if self.client.collection_exists(name):
                continue
            self.client.create_collection(
                collection_name=name,
                vectors_config={DENSE: models.VectorParams(
                    size=self.embedding_dims,
                    distance=models.Distance.COSINE,
                    on_disk=self._on_disk,
                )},
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            for field in INDEXED_FIELDS:
                self.client.create_payload_index(
                    collection_name=name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    def upsert(self, entry: Entry, dense: Sequence[float]) -> None:
        payload = entry.payload()
        payload["id"] = entry.id
        self.client.upsert(
            collection_name=self.collection_for(entry.entry_type),
            points=[models.PointStruct(
                id=entry.id,
                vector={
                    DENSE: list(dense),
                    SPARSE: sparse_encode(entry.memory, self.sparse_dim),
                },
                payload=payload,
            )],
        )

    def delete(self, ids: Iterable[str], entry_type: Optional[str] = None) -> None:
        ids = list(ids)
        if not ids:
            return
        for collection in self._collections(entry_type):
            self.client.delete(
                collection_name=collection,
                points_selector=models.PointIdsList(points=ids),
            )

    def update_payload(
        self, entry_id: str, patch: Dict[str, Any], entry_type: Optional[str] = None
    ) -> bool:
        for collection in self._collections(entry_type):
            try:
                self.client.set_payload(
                    collection_name=collection, payload=dict(patch), points=[entry_id]
                )
            except Exception:  # embedded Qdrant raises for a missing point
                continue
            return True
        return False

    @staticmethod
    def _build_filter(
        layer: Optional[str | Sequence[str]] = None,
        current_topic_id: Optional[str | Sequence[str]] = None,
        source_topic_id: Optional[str | Sequence[str]] = None,
        topic_id: Optional[str | Sequence[str]] = None,
    ) -> Optional[models.Filter]:
        def match(value: Any) -> Any:
            if isinstance(value, (list, tuple, set)):
                return models.MatchAny(any=list(value))
            return models.MatchValue(value=value)

        current_topic_id = current_topic_id if current_topic_id is not None else topic_id
        conditions: List[models.Condition] = []
        if layer is not None:
            conditions.append(models.FieldCondition(key="layer", match=match(layer)))
        if current_topic_id is not None:
            conditions.append(models.FieldCondition(key="current_topic_id", match=match(current_topic_id)))
        if source_topic_id is not None:
            conditions.append(models.FieldCondition(key="source_topic_id", match=match(source_topic_id)))
        return models.Filter(must=conditions) if conditions else None

    @staticmethod
    def _to_entry(point: Any) -> Entry:
        payload = dict(point.payload or {})
        payload["id"] = str(point.id)
        return entry_from_payload(payload)

    def search(
        self,
        dense: Sequence[float],
        limit: int,
        entry_type: Optional[str | Sequence[str]] = None,
        score_threshold: Optional[float] = None,
        **filters: Any,
    ) -> List[Tuple[Entry, float]]:
        query_filter = self._build_filter(**filters)
        hits: List[Tuple[Entry, float]] = []
        for collection in self._collections(entry_type):
            response = self.client.query_points(
                collection_name=collection,
                query=list(dense),
                using=DENSE,
                limit=limit,
                score_threshold=score_threshold,
                query_filter=query_filter,
                with_payload=True,
            )
            hits.extend((self._to_entry(point), float(point.score)) for point in response.points)
        hits.sort(key=lambda item: item[1], reverse=True)
        return hits[:limit]

    def hybrid_search(
        self,
        dense: Sequence[float],
        query_text: str,
        limit: int,
        entry_type: Optional[str | Sequence[str]] = None,
        prefetch_limit: Optional[int] = None,
        **filters: Any,
    ) -> List[Tuple[Entry, float]]:
        prefetch_limit = prefetch_limit or max(limit * 4, 20)
        sparse_query = sparse_encode(query_text, self.sparse_dim)
        query_filter = self._build_filter(**filters)
        if not sparse_query.indices:
            return self.search(dense, limit, entry_type=entry_type, **filters)

        per_collection: List[List[Tuple[Entry, float]]] = []
        for collection in self._collections(entry_type):
            response = self.client.query_points(
                collection_name=collection,
                prefetch=[
                    models.Prefetch(query=list(dense), using=DENSE, limit=prefetch_limit, filter=query_filter),
                    models.Prefetch(query=sparse_query, using=SPARSE, limit=prefetch_limit, filter=query_filter),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                query_filter=query_filter,
                with_payload=True,
            )
            per_collection.append([
                (self._to_entry(point), float(point.score)) for point in response.points
            ])

        if len(per_collection) == 1:
            return per_collection[0]
        merged: List[Tuple[Entry, float]] = []
        for rank in range(max((len(items) for items in per_collection), default=0)):
            for items in per_collection:
                if rank < len(items):
                    merged.append(items[rank])
                if len(merged) >= limit:
                    return merged
        return merged

    def scroll(
        self,
        limit: int = 1000,
        entry_type: Optional[str | Sequence[str]] = None,
        **filters: Any,
    ) -> List[Entry]:
        """Read up to ``limit`` matching entries across all requested tracks."""
        query_filter = self._build_filter(**filters)
        entries: List[Entry] = []
        for collection in self._collections(entry_type):
            offset = None
            while len(entries) < limit:
                page_limit = min(256, limit - len(entries))
                records, offset = self.client.scroll(
                    collection_name=collection,
                    scroll_filter=query_filter,
                    offset=offset,
                    limit=page_limit,
                    with_payload=True,
                    with_vectors=False,
                )
                entries.extend(self._to_entry(record) for record in records)
                if offset is None or not records:
                    break
        return entries[:limit]

    def get_by_id(self, entry_id: str, entry_type: Optional[str] = None) -> Optional[Entry]:
        for collection in self._collections(entry_type):
            records = self.client.retrieve(collection_name=collection, ids=[entry_id], with_payload=True)
            if records:
                return self._to_entry(records[0])
        return None

    def count(self, entry_type: Optional[str] = None, **filters: Any) -> int:
        query_filter = self._build_filter(**filters)
        total = 0
        for collection in self._collections(entry_type):
            total += int(self.client.count(
                collection_name=collection, count_filter=query_filter, exact=True
            ).count)
        return total
