import types
from pathlib import Path
from unittest.mock import patch

import pytest

from layermem.compression.layer import LayerCompressor
from layermem.configs.config import EmbedderConfig, LLMConfig, LayerMemConfig
from layermem.core.schema import Entry
from layermem.memory.llm import OpenAILLM
from layermem.pipeline.clusterer import Clusterer
from layermem.retrieval.retriever import Retriever
from layermem.retrieval.router import RetrievalPlan, _to_plan
from layermem.storage.vector_store import VectorStore
from layermem import LayerMemory


class FixedEmbedder:
    def embed(self, text):
        if isinstance(text, str):
            return [1.0, 0.0, 0.0, 0.0]
        return [[1.0, 0.0, 0.0, 0.0] for _ in text]


class FakeLLM:
    def __init__(self):
        self.calls = []

    def extract_memories(self, batch):
        return {
            "factual": ["Alice watched a film"],
            "relational": ["Alice praised Bob's work"],
        }

    def generate_response(self, messages):
        prompt = messages[0]["content"]
        self.calls.append(prompt)
        if "route a question" in prompt:
            return '{"tracks": ["factual"], "keywords": ["film"], "factual_layers": ["L1"]}', {}
        return "summary", {}

    def get_stats(self):
        return {"total_calls": len(self.calls)}


@pytest.fixture()
def store(tmp_path):
    store = VectorStore(str(tmp_path / "qdrant"), "test", embedding_dims=4)
    store.connect()
    yield store
    store.close()


def test_schema_has_two_tracks_and_two_topic_ids():
    entry = Entry(entry_type="factual", memory="fact")
    assert entry.entry_type in {"factual", "relational"}
    assert entry.current_topic_id is None
    with pytest.raises(ValueError):
        Entry(entry_type="state", memory="removed")
    with pytest.raises(ValueError):
        Entry(entry_type="factual", layer="L2", memory="bad")


def test_each_track_has_an_independent_collection(store):
    factual = Entry(entry_type="factual", memory="fact", current_topic_id="f1")
    relational = Entry(entry_type="relational", memory="relation", current_topic_id="r1")
    store.upsert(factual, [1, 0, 0, 0])
    store.upsert(relational, [0, 1, 0, 0])
    assert store.count(entry_type="factual") == 1
    assert store.count(entry_type="relational") == 1
    assert store.count() == 2
    with pytest.raises(ValueError):
        store.collection_for("state")


def test_clusterer_does_not_split_a_topic_when_it_reaches_the_threshold(store):
    config = LayerMemConfig(theta_cluster=0.5, K_count=2)
    clusterer = Clusterer(store, FixedEmbedder(), config)
    first = Entry(entry_type="factual", memory="first", current_topic_id="topic")
    second = Entry(entry_type="factual", memory="second", current_topic_id="topic")
    store.upsert(first, [1, 0, 0, 0])
    store.upsert(second, [1, 0, 0, 0])
    assignment = clusterer.assign(Entry(entry_type="factual", memory="third"), layer="L1")
    assert assignment.topic_id == "topic"


def test_l1_l2_compression_updates_the_same_summary(store):
    config = LayerMemConfig(K_count=2, theta_cluster=0.5)
    embedder = FixedEmbedder()
    llm = FakeLLM()
    compressor = LayerCompressor(store, embedder, llm, config)
    first = Entry(entry_type="factual", memory="first", current_topic_id="topic")
    second = Entry(entry_type="factual", memory="second", current_topic_id="topic")
    store.upsert(first, [1, 0, 0, 0])
    store.upsert(second, [1, 0, 0, 0])
    created = compressor.on_topic_batch("topic", "factual", [first, second])
    assert len(created) == 1
    old = store.scroll(entry_type="factual", layer="L2")[0]
    assert old.source_topic_id == "topic"
    third = Entry(entry_type="factual", memory="third", current_topic_id="topic")
    store.upsert(third, [1, 0, 0, 0])
    compressor.on_topic_batch("topic", "factual", [third])
    updated = store.scroll(entry_type="factual", layer="L2")[0]
    assert updated.id == old.id
    assert len(store.scroll(entry_type="factual", layer="L1")) == 3
    assert "New L1 memories" in llm.calls[-1]


def test_recursive_promotions_keep_source_links(store):
    config = LayerMemConfig(K_count=2, theta_cluster=0.5)
    compressor = LayerCompressor(store, FixedEmbedder(), FakeLLM(), config)
    # Two L2 topics each have two members, producing two L3 nodes that merge
    # into one L3 topic and therefore trigger L4.
    for topic, source_ids in (("l2-a", ("a1", "a2")), ("l2-b", ("b1", "b2"))):
        for source_id in source_ids:
            entry = Entry(
                entry_type="factual", layer="L2", memory=f"{topic} {source_id}",
                current_topic_id=topic, source_topic_id=source_id,
            )
            store.upsert(entry, [1, 0, 0, 0])
        source = store.scroll(entry_type="factual", layer="L2", current_topic_id=topic)[0]
        compressor._promote(source, "L2", "L3", "factual")
    assert store.count(entry_type="factual", layer="L3") == 2
    l3_topic = store.scroll(entry_type="factual", layer="L3")[0].current_topic_id
    source = store.scroll(entry_type="factual", layer="L3", current_topic_id=l3_topic)[0]
    compressor._promote(source, "L3", "L4", "factual")
    l4 = store.scroll(entry_type="factual", layer="L4")[0]
    assert l4.source_topic_id == l3_topic


def test_planner_selects_tracks_and_layers():
    plan = _to_plan(
        {"tracks": ["factual"], "keywords": ["film"], "factual_layers": ["L1"]},
        "what did Alice watch?",
    )
    assert plan.tracks == ["factual"]
    assert plan.factual_layers == ["L1"]
    assert _to_plan({"tracks": ["state"]}, "q").tracks == ["factual", "relational"]


def test_openai_extraction_uses_one_call():
    llm = OpenAILLM(LLMConfig(model="test", api_key="test"))
    response = types.SimpleNamespace(
        status="completed", error=None, output_text='{"factual": ["f"], "relational": ["r"]}',
        usage=types.SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
    )
    with patch.object(llm, "client") as client:
        client.responses.create.return_value = response
        result = llm.extract_memories([{"role": "user", "content": "hello"}])
    assert result["factual"] == ["f"]
    assert result["relational"] == ["r"]
    assert result["meta"]["calls"] == 1
    assert client.responses.create.call_count == 1


def test_retriever_passes_selected_layers_to_both_tracks(store):
    config = LayerMemConfig(theta_retrieval=0.0, top_k=3)
    embedder = FixedEmbedder()
    factual_l1 = Entry(entry_type="factual", memory="film", current_topic_id="f1")
    factual_l2 = Entry(entry_type="factual", layer="L2", memory="film summary", current_topic_id="f2", source_topic_id="f1")
    store.upsert(factual_l1, [1, 0, 0, 0])
    store.upsert(factual_l2, [1, 0, 0, 0])
    retriever = Retriever(store, embedder, config)
    plan = RetrievalPlan(tracks=["factual"], keywords=["film"], factual_layers=["L1"])
    result = retriever.retrieve("film", plan, k=3)
    assert all(entry.layer == "L1" for entry in result.entries)


def test_layer_memory_flushes_two_tracks_and_builds_l2(tmp_path):
    class LLM(FakeLLM):
        def extract_memories(self, batch):
            return {"factual": ["fact one", "fact two"], "relational": []}

    config = LayerMemConfig(
        qdrant_path=str(Path(tmp_path) / "qdrant"),
        collection_name="memory",
        K_count=2,
        buffer_turn_threshold=100,
        buffer_token_threshold=10000,
        embedder=EmbedderConfig(embedding_dims=4),
    )
    memory = LayerMemory(config, embedder=FixedEmbedder(), llm=LLM())
    try:
        memory.add([{"role": "user", "content": "one"}, {"role": "user", "content": "two"}])
        assert memory.flush() == {"factual": 2, "relational": 0}
        assert memory.stats()["by_type"] == {"factual": 3, "relational": 0}
        assert memory.stats()["by_layer"]["L2"] == 1
    finally:
        memory.close()


def test_embedding_factory_supports_only_openai():
    from layermem.memory.embedder import EmbedderFactory, TextEmbedderOpenAI

    with patch('layermem.memory.embedder.openai.OpenAI'):
        backend = EmbedderFactory.from_config({'model_name': 'openai', 'api_key': 'test'})
    assert isinstance(backend, TextEmbedderOpenAI)
    assert set(EmbedderFactory._MODEL_MAPPING) == {'openai'}
    with pytest.raises(ValueError, match='Unsupported embedder model'):
        EmbedderFactory.from_config({'model_name': 'huggingface'})
