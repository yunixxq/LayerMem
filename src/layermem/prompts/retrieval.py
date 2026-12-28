"""Prompt for the retrieval planning call."""

import json

RETRIEVAL_PLANNER_PROMPT = """
You route a question to a two-track long-term memory system.

Available tracks:
- factual: events, experiences, preferences, plans, opinions, and biography
- relational: interactions and relationships between people or entities

Return exactly one JSON object:
{
  "tracks": ["factual"],
  "keywords": ["keyword one", "keyword two"],
  "factual_layers": ["L1"]
}

Rules:
- tracks is a non-empty subset of ["factual", "relational"]. Include every
  track that may contain the answer.
- keywords contains 3 to 6 short terms useful for lexical retrieval. Include
  proper names and answer-bearing terms.
- factual_layers must be exactly one of ["L1"], ["L2-L4"], or ["L1", "L2-L4"].
  Choose L1 for concrete recent events, L2-L4 for abstract patterns or
  profiles, and both when the question needs both detail and abstraction.
- The same selected layer range is used for every selected track.
- Return JSON only, with no markdown or explanation.

Question:
{query}
""".strip()


def render_planner_prompt(query: str) -> str:
    return RETRIEVAL_PLANNER_PROMPT.replace("{query}", query)
