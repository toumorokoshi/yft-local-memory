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


def test_aep_openapi_schema_matches_checked_in_spec() -> None:
    from local_memory.server import create_app

    generated = create_app().openapi()
    spec_path = Path(__file__).resolve().parent.parent / "openapi.json"
    checked_in = json.loads(spec_path.read_text(encoding="utf-8"))
    assert generated == checked_in

    # Verify x-aep-resource annotations exist on all resources
    schemas = generated["components"]["schemas"]
    for name in ("Turn", "Memory", "Store"):
        assert "x-aep-resource" in schemas[name]
        assert "path" in schemas[name]["properties"]


def test_aep_api_turns_and_error_responses(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from local_memory.server import create_app

    settings = MemorySettings(data_dir=tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        # Health check (excluded from OpenAPI schema, still reachable)
        assert client.get("/health").status_code == 200

        # CreateTurn (POST /turns)
        resp = client.post(
            "/turns",
            json={
                "user_id": "yusuke",
                "run_id": "session-1",
                "role": "user",
                "content": "Testing AEP API",
                "create_time": "2026-12-26T10:00:00Z",
                "auto_flush": False,
            },
        )
        assert resp.status_code == 200
        created = resp.json()
        assert created["path"] == "turns/1"
        assert created["user_id"] == "yusuke"
        assert created["run_id"] == "session-1"
        assert created["content"] == "Testing AEP API"

        # GetTurn (GET /turns/{turn})
        get_resp = client.get("/turns/1")
        assert get_resp.status_code == 200
        assert get_resp.json()["path"] == "turns/1"

        # ListTurns (GET /turns) with filter and pagination
        list_resp = client.get('/turns?max_page_size=10&filter=user_id="yusuke"')
        assert list_resp.status_code == 200
        listed = list_resp.json()
        assert len(listed["results"]) == 1
        assert listed["results"][0]["path"] == "turns/1"
        assert listed["next_page_token"] == ""

        # AEP-193 Problem Details on 404
        not_found = client.get("/turns/9999")
        assert not_found.status_code == 404
        assert not_found.headers["content-type"].startswith("application/problem+json")
        err = not_found.json()
        assert err["status"] == 404
        assert "title" in err and "detail" in err

        # Unknown store returns 404 problem details
        bad_store = client.get("/stores/nonexistent")
        assert bad_store.status_code == 404
        assert bad_store.headers["content-type"].startswith("application/problem+json")
