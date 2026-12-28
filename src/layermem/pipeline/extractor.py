from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from layermem.configs.config import LayerMemConfig
from layermem.core.schema import Entry
from layermem.pipeline.buffer import Message

logger = logging.getLogger(__name__)


class Extractor:
    def __init__(self, llm: Any, config: Optional[LayerMemConfig] = None) -> None:
        self.llm = llm
        self.config = config or LayerMemConfig()

    def extract(self, batch: List[Message]) -> Dict[str, List[Entry]]:
        if not batch:
            return {"factual": [], "relational": []}
        raw = self._extract_with_retry(batch)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("extraction response:\n%s", json.dumps(
                raw, ensure_ascii=False, indent=2, default=str,
            ))
        result = {
            "factual": [
                Entry(entry_type="factual", layer="L1", memory=memory)
                for memory in raw.get("factual") or []
            ],
            "relational": [
                Entry(entry_type="relational", layer="L1", memory=memory)
                for memory in raw.get("relational") or []
            ],
        }
        logger.debug(
            "extracted factual=%d relational=%d",
            len(result["factual"]), len(result["relational"]),
        )
        return result

    def _extract_with_retry(self, batch: List[Message]) -> Dict[str, Any]:
        for attempt in (1, 2):
            try:
                return self.llm.extract_memories(batch)
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError("LLM memory extraction failed after two attempts") from exc
                logger.warning("extraction attempt %d failed: %s", attempt, exc)
        raise AssertionError("unreachable")

