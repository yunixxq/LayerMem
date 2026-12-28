from layermem.core.schema import Entry


def test_clustered_entry_serializes_topic_fields():
    entry = Entry(
        entry_type="factual", layer="L2", memory="summary",
        current_topic_id="topic-2", source_topic_id="topic-1",
    )
    assert entry.payload()["current_topic_id"] == "topic-2"
    assert entry.payload()["source_topic_id"] == "topic-1"
