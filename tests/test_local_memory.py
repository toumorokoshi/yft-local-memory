from __future__ import annotations

import json
from pathlib import Path

from local_memory.config import MemorySettings
from local_memory.engine import assert_nlp_enabled
from local_memory.raw_log import RawLogStore


def test_nlp_guardrail_extracts_entities() -> None:
    entities = assert_nlp_enabled()
    entity_texts = {text for _, text in entities}
    assert any("OpenAI" in t or "Alice" in t or "San Francisco" in t for t in entity_texts)


def test_raw_log_store_append_pending_watermark_and_export(tmp_path: Path) -> None:
    store = RawLogStore(tmp_path / "raw_turns.db")
    t1 = store.append_turn(
        user_id="alice",
        run_id="r1",
        role="user",
        content="Second chronologically",
        timestamp="2026-12-19T12:00:00Z",
    )
    t2 = store.append_turn(
        user_id="alice",
        run_id="r1",
        role="user",
        content="First chronologically",
        timestamp="2026-12-18T08:30:00Z",
    )

    pending = store.pending_turns(user_id="alice", run_id="r1")
    assert [t.id for t in pending] == [t2.id, t1.id]
    assert store.pending_count(user_id="alice", run_id="r1") == 2

    store.mark_ingested([t2.id])
    assert store.pending_count(user_id="alice", run_id="r1") == 1

    out = tmp_path / "export.jsonl"
    exported = store.export_jsonl(out)
    assert exported == 2
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [line["id"] for line in lines] == [t2.id, t1.id]

    reset = store.reset_ingestion_state()
    assert reset == 2
    assert store.pending_count(user_id="alice", run_id="r1") == 2


def test_settings_mem0_config(tmp_path: Path) -> None:
    settings = MemorySettings(data_dir=tmp_path)
    cfg = settings.to_mem0_config()
    assert cfg["vector_store"]["config"]["on_disk"] is True
    assert cfg["vector_store"]["config"]["embedding_model_dims"] == 768
    assert cfg["llm"]["config"]["model"] == "gemma4:e4b-it-qat"
    assert cfg["embedder"]["config"]["model"] == "nomic-embed-text"
    assert cfg["history_db_path"] == str(tmp_path / "history.db")
