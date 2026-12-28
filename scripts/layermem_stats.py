#!/usr/bin/env python
"""Report the two-track LayerMem hierarchy."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from layermem.storage.vector_store import VectorStore  # noqa: E402


def main() -> int:
    qdrant_dir, collection = sys.argv[1], sys.argv[2]
    store = VectorStore(qdrant_dir, collection, embedding_dims=384).connect()
    entries = store.scroll(limit=100000)
    by_layer = Counter(entry.layer for entry in entries)
    by_type = Counter(entry.entry_type for entry in entries)
    topics = {
        (entry.entry_type, entry.layer, entry.current_topic_id)
        for entry in entries
        if entry.current_topic_id
    }
    report = {
        "total_entries": len(entries),
        "by_layer": dict(sorted(by_layer.items())),
        "by_type": dict(sorted(by_type.items())),
        "topics": len(topics),
        "compression": {
            "L1_per_L2": round(by_layer.get("L1", 0) / by_layer["L2"], 2)
            if by_layer.get("L2") else None,
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
