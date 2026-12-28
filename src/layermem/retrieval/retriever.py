"""Hybrid retrieval for the Factual and Relational tracks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from layermem.configs.config import LayerMemConfig
from layermem.core.schema import Entry
from layermem.retrieval.router import RetrievalPlan
from layermem.storage.vector_store import VectorStore


@dataclass
class RetrievalResult:
    memories: List[str] = field(default_factory=list)
    entries: List[Entry] = field(default_factory=list)
    tracks_used: List[str] = field(default_factory=list)


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Any,
        config: Optional[LayerMemConfig] = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.config = config or LayerMemConfig()

    def retrieve(self, query: str, plan: RetrievalPlan, k: Optional[int] = None) -> RetrievalResult:
        limit = k or self.config.top_k
        ranked: List[Tuple[str, List[Tuple[Entry, float]]]] = []
        tracks_used: List[str] = []
        for track in ("factual", "relational"):
            if track not in plan.tracks:
                continue
            hits = self._semantic_track(query, plan, track, limit)
            if hits:
                tracks_used.append(track)
                ranked.append((track, hits))

        merged = self._fuse(ranked, limit)
        entries = [entry for entry, _ in merged]
        return RetrievalResult(
            memories=[_render(entry) for entry in entries],
            entries=entries,
            tracks_used=tracks_used,
        )

    def _semantic_track(
        self, query: str, plan: RetrievalPlan, entry_type: str, k: int
    ) -> List[Tuple[Entry, float]]:
        layers = _expand_layers(plan.factual_layers)
        vector = self.embedder.embed(_embed_text(query, plan.keywords))
        candidate_pool = max(k * self.config.candidate_multiplier, 20)

        dense_hits = self.store.search(
            vector,
            limit=candidate_pool,
            entry_type=entry_type,
            layer=layers,
        )
        dense_scores = {
            entry.id: score for entry, score in dense_hits
            if score >= self.config.theta_retrieval
        }
        hybrid_hits = self.store.hybrid_search(
            vector,
            " ".join(plan.keywords) or query,
            limit=candidate_pool,
            prefetch_limit=candidate_pool,
            entry_type=entry_type,
            layer=layers,
        )
        results = []
        for entry, score in hybrid_hits:
            if entry.id in dense_scores or _mentions_any(entry.memory, plan.keywords):
                results.append((entry, score))
        return results[:candidate_pool]

    def _fuse(
        self,
        tracks: Sequence[Tuple[str, List[Tuple[Entry, float]]]],
        k: int,
    ) -> List[Tuple[Entry, float]]:
        scores: Dict[str, float] = {}
        seen: Dict[str, Entry] = {}
        for _track, hits in tracks:
            for rank, (entry, _score) in enumerate(hits, start=1):
                scores[entry.id] = scores.get(entry.id, 0.0) + 1.0 / (self.config.rrf_k + rank)
                seen[entry.id] = entry
        ordered = sorted(scores, key=scores.get, reverse=True)
        return [(seen[entry_id], scores[entry_id]) for entry_id in ordered[:k]]


def _expand_layers(layers: Sequence[str]) -> List[str]:
    expanded: List[str] = []
    if "L1" in layers:
        expanded.append("L1")
    if "L2-L4" in layers:
        expanded.extend(["L2", "L3", "L4"])
    return expanded or ["L1", "L2", "L3", "L4"]


def _embed_text(query: str, keywords: Sequence[str]) -> str:
    extra = " ".join(keyword for keyword in keywords if keyword.lower() not in query.lower())
    return f"{query} {extra}".strip() if extra else query


def _mentions_any(text: str, keywords: Sequence[str]) -> bool:
    lowered = (text or "").lower()
    return any(keyword.lower() in lowered for keyword in keywords if len(keyword) > 2)


def _render(entry: Entry) -> str:
    if entry.layer in ("L2", "L3", "L4"):
        label = {"L2": "topic summary", "L3": "stage portrait", "L4": "profile"}[entry.layer]
        return f"[{label}] {entry.memory}"
    return entry.memory
