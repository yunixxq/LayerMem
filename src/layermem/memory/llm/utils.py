"""Parsing and conversation rendering helpers for LayerMem."""

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List

from layermem.core.schema import Message

EXTRACTION_KEYS = ("factual", "relational")
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_TIME_KEYS = ("timestamp", "time_stamp", "float_time_stamp")
_SPEAKER_KEYS = ("speaker_name", "speaker")


def _turn_timestamp(message: Message) -> str:
    for key in _TIME_KEYS:
        value = message.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat(timespec="seconds")
            except (OverflowError, OSError, ValueError):
                continue
        text = str(value).strip()
        if text:
            return text
    return ""

def _turn_speaker(message: Message) -> str:
    for key in _SPEAKER_KEYS:
        if message.get(key):
            return str(message[key])
    return str(message.get("role", "user"))

def conversation_text(conversation: List[Message]) -> str:
    lines: List[str] = []
    for index, message in enumerate(conversation, 1):
        content = message.get("content", "")
        if not content:
            continue
        timestamp = _turn_timestamp(message)
        prefix = f"[{timestamp}] " if timestamp else ""
        lines.append(f"[message {index}] {prefix}{_turn_speaker(message)}: {content}")
    return "\n".join(lines)


def parse_json_object(response_text: str) -> Dict[str, Any]:
    text = (response_text or "").strip()
    match = _FENCE_RE.search(text)
    if match:
        text = match.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("The response does not contain a JSON object")
    parsed = json.loads(text[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("The response must be a JSON object")
    return parsed


def normalize_extraction(result: Dict[str, Any]) -> Dict[str, List[Any]]:
    normalized: Dict[str, List[Any]] = {}
    for key in EXTRACTION_KEYS:
        value = result.get(key, [])
        if value is None:
            value = []
        if not isinstance(value, list):
            raise ValueError(f"Extraction field '{key}' must be a list")
        normalized[key] = [item for item in value if isinstance(item, (str, dict))]
    return normalized


def normalize_factual_relational(result: Dict[str, Any]) -> Dict[str, List[Any]]:
    return normalize_extraction(result)
