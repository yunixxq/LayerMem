from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, List

from layermem.prompts.retrieval import render_planner_prompt

logger = logging.getLogger(__name__)
ALL_TRACKS = ("factual", "relational")
VALID_LAYER_PLANS = ("L1", "L2-L4")


@dataclass
class RetrievalPlan:
    tracks: List[str] = field(default_factory=lambda: list(ALL_TRACKS))
    keywords: List[str] = field(default_factory=list)
    factual_layers: List[str] = field(default_factory=lambda: ["L1", "L2-L4"])

    @property
    def layers(self) -> List[str]:
        return self.factual_layers


class RetrievalRouter:
    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def plan(self, query: str) -> RetrievalPlan:
        try:
            text, _ = self.llm.generate_response(
                [{"role": "user", "content": render_planner_prompt(query)}]
            )
            payload = _extract_json(text)
            return _to_plan(payload, query)
        except Exception as exc:  # pragma: no cover - provider dependent
            logger.warning("retrieval planner failed (%s); querying all tracks", exc)
            return _to_plan({}, query)


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        result = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {}
    return result if isinstance(result, dict) else {}


def _to_plan(payload: dict, query: str) -> RetrievalPlan:
    tracks = payload.get("tracks", list(ALL_TRACKS))
    if isinstance(tracks, str):
        tracks = [tracks]
    if not isinstance(tracks, list):
        tracks = list(ALL_TRACKS)
    tracks = [track for track in tracks if track in ALL_TRACKS]
    tracks = tracks or list(ALL_TRACKS)

    keywords = payload.get("keywords", [])
    if isinstance(keywords, str):
        keywords = [keywords]
    if not isinstance(keywords, list):
        keywords = []
    keywords = [str(item).strip() for item in keywords if str(item).strip()]
    if not keywords:
        keywords = [query]

    layers = payload.get("factual_layers", ["L1", "L2-L4"])
    if isinstance(layers, str):
        layers = [layers]
    if not isinstance(layers, list):
        layers = ["L1", "L2-L4"]
    layers = [layer for layer in layers if layer in VALID_LAYER_PLANS]
    if not layers:
        layers = ["L1", "L2-L4"]
    return RetrievalPlan(tracks=tracks, keywords=keywords[:6], factual_layers=layers)
