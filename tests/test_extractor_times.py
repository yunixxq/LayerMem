from layermem.pipeline.extractor import Extractor


def test_extractor_returns_only_the_two_memory_tracks():
    class LLM:
        def extract_memories(self, batch):
            return {"factual": ["a fact"], "relational": ["a relation"], "state": ["ignored"]}

    result = Extractor(LLM()).extract([{"role": "user", "content": "hello"}])
    assert set(result) == {"factual", "relational"}
    assert [entry.memory for entry in result["factual"]] == ["a fact"]
