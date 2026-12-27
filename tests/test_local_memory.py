from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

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


def test_aep_api_list_memories_filter_with_real_mem0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GET /memories?filter=... works against real Mem0 v3 + embedded Qdrant."""
    from fastapi.testclient import TestClient

    from local_memory.engine import LocalMemoryEngine
    from local_memory.server import create_app

    monkeypatch.setattr(
        "mem0.embeddings.ollama.OllamaEmbedding._ensure_model_exists",
        lambda self: None,
    )
    settings = MemorySettings(data_dir=tmp_path, ollama_base_url="http://127.0.0.1:1")
    seed_engine = LocalMemoryEngine(settings=settings)
    try:
        memory = seed_engine._get_memory()
        dims = settings.embed_dims
        memory.vector_store.insert(
            vectors=[[0.1] * dims, [0.2] * dims],
            payloads=[
                {
                    "data": "Memory belonging to yusuke.tsutsumi",
                    "user_id": "yusuke.tsutsumi",
                    "run_id": "session-1",
                    "hash": "h1",
                },
                {
                    "data": "Memory belonging to alice",
                    "user_id": "alice",
                    "run_id": "session-2",
                    "hash": "h2",
                },
            ],
            ids=[str(uuid.uuid4()), str(uuid.uuid4())],
        )
    finally:
        seed_engine.close()

    app = create_app(settings=settings)
    with TestClient(app) as client:
        resp = client.get(
            "/memories",
            params={"filter": 'user_id="yusuke.tsutsumi"', "max_page_size": 5},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["results"]) == 1
        assert body["results"][0]["user_id"] == "yusuke.tsutsumi"
        assert body["results"][0]["run_id"] == "session-1"
        assert body["results"][0]["memory"] == "Memory belonging to yusuke.tsutsumi"

        # Compound filter
        compound = client.get(
            "/memories",
            params={
                "filter": 'user_id="yusuke.tsutsumi" AND run_id="session-1"',
                "max_page_size": 5,
            },
        )
        assert compound.status_code == 200
        assert len(compound.json()["results"]) == 1

        # Unfiltered list
        unfiltered = client.get("/memories", params={"max_page_size": 5})
        assert unfiltered.status_code == 200
        assert len(unfiltered.json()["results"]) == 2

        # Unsupported filter field returns 400 Problem Details
        bad_filter = client.get("/memories", params={"filter": 'unknown_field="foo"'})
        assert bad_filter.status_code == 400
        assert bad_filter.headers["content-type"].startswith("application/problem+json")


def test_aep_api_search_store_unfiltered_and_filtered_with_real_mem0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify POST /stores/default:search works with and without user_id/run_id against real Mem0 v3."""
    from fastapi.testclient import TestClient

    from local_memory.engine import LocalMemoryEngine
    from local_memory.server import create_app

    settings = MemorySettings(data_dir=tmp_path, ollama_base_url="http://127.0.0.1:1")
    dims = settings.embed_dims
    monkeypatch.setattr(
        "mem0.embeddings.ollama.OllamaEmbedding._ensure_model_exists",
        lambda self: None,
    )
    monkeypatch.setattr(
        "mem0.embeddings.ollama.OllamaEmbedding.embed",
        lambda self, text, memory_action=None: [0.1] * dims,
    )
    monkeypatch.setattr(
        "mem0.embeddings.ollama.OllamaEmbedding.embed_batch",
        lambda self, texts, memory_action=None: [[0.1] * dims for _ in texts],
    )

    seed_engine = LocalMemoryEngine(settings=settings)
    try:
        memory = seed_engine._get_memory()
        memory.vector_store.insert(
            vectors=[[0.1] * dims, [0.1] * dims],
            payloads=[
                {
                    "data": "Roadruler evaluates road rules in simulation.",
                    "user_id": "yusuke.tsutsumi",
                    "run_id": "session-1",
                    "hash": "h-rr-1",
                },
                {
                    "data": "Roadruler dashboard tracks scenario regressions.",
                    "user_id": "alice",
                    "run_id": "session-2",
                    "hash": "h-rr-2",
                },
            ],
            ids=[str(uuid.uuid4()), str(uuid.uuid4())],
        )
    finally:
        seed_engine.close()

    app = create_app(settings=settings)
    with TestClient(app) as client:
        # Unfiltered search (default BASIC view) returns compact hits without null/metadata bloat
        unfiltered = client.post(
            "/stores/default:search",
            json={"query": "roadruler"},
        )
        assert unfiltered.status_code == 200
        unfiltered_body = unfiltered.json()
        assert "explanation" not in unfiltered_body
        assert len(unfiltered_body["results"]) == 2
        assert {item["memory"] for item in unfiltered_body["results"]} == {
            "Roadruler evaluates road rules in simulation.",
            "Roadruler dashboard tracks scenario regressions.",
        }
        for item in unfiltered_body["results"]:
            assert "score" in item
            for omitted in ("path", "user_id", "run_id", "update_time", "metadata", "score_details"):
                assert omitted not in item

        # FULL view includes path, user_id, and run_id
        unfiltered_full = client.post(
            "/stores/default:search",
            json={"query": "roadruler", "view": "FULL"},
        )
        assert unfiltered_full.status_code == 200
        assert {item["user_id"] for item in unfiltered_full.json()["results"]} == {
            "yusuke.tsutsumi",
            "alice",
        }
        assert all(item["path"].startswith("memories/") for item in unfiltered_full.json()["results"])

        # Filtered search by user_id (with explain=True attaches score_details per item)
        by_user = client.post(
            "/stores/default:search",
            json={"query": "roadruler", "user_id": "yusuke.tsutsumi", "explain": True},
        )
        assert by_user.status_code == 200
        by_user_body = by_user.json()
        assert len(by_user_body["results"]) == 1
        assert by_user_body["results"][0]["memory"] == "Roadruler evaluates road rules in simulation."
        assert "score_details" in by_user_body["results"][0]

        # Empty query returns AEP-193 400 Problem Details JSON
        empty = client.post("/stores/default:search", json={"query": "   "})
        assert empty.status_code == 400
        assert empty.headers["content-type"].startswith("application/problem+json")
        assert empty.json()["status"] == 400


def test_aep_api_unhandled_exception_returns_problem_json(tmp_path: Path) -> None:
    """Unexpected server errors must return application/problem+json instead of plain text."""
    from fastapi.testclient import TestClient

    from local_memory.engine import LocalMemoryEngine
    from local_memory.server import create_app

    class _ExplodingEngine(LocalMemoryEngine):
        def search(self, *args: object, **kwargs: object) -> dict[str, object]:
            raise RuntimeError("boom from backend")

    app = create_app(
        engine_factory=lambda: _ExplodingEngine(settings=MemorySettings(data_dir=tmp_path))
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/stores/default:search", json={"query": "roadruler"})
        assert resp.status_code == 500
        assert resp.headers["content-type"].startswith("application/problem+json")
        body = resp.json()
        assert body["status"] == 500
        assert "boom from backend" in body["detail"]


def test_get_store_status_does_not_initialize_mem0_or_read_full_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /stores/default must read Qdrant counts from disk without loading vectors or re-running spaCy."""
    from fastapi.testclient import TestClient

    import local_memory.engine as engine_mod
    from local_memory.engine import LocalMemoryEngine
    from local_memory.server import create_app

    monkeypatch.setattr(
        "mem0.embeddings.ollama.OllamaEmbedding._ensure_model_exists",
        lambda self: None,
    )
    settings = MemorySettings(data_dir=tmp_path, ollama_base_url="http://127.0.0.1:1")
    seed_engine = LocalMemoryEngine(settings=settings)
    try:
        seed_engine.raw_log.append_turn(
            user_id="yusuke",
            run_id="r1",
            role="user",
            content="Turn one",
            timestamp="2026-12-27T10:00:00Z",
        )
        memory = seed_engine._get_memory()
        dims = settings.embed_dims
        memory.vector_store.insert(
            vectors=[[0.1] * dims, [0.2] * dims],
            payloads=[
                {"data": "Fact 1", "user_id": "yusuke", "run_id": "r1", "hash": "h1"},
                {"data": "Fact 2", "user_id": "yusuke", "run_id": "r1", "hash": "h2"},
            ],
            ids=[str(uuid.uuid4()), str(uuid.uuid4())],
        )
    finally:
        seed_engine.close()

    def _fail_from_config(*args: object, **kwargs: object) -> object:
        raise AssertionError("status() must not call Memory.from_config()")

    monkeypatch.setattr(engine_mod.Memory, "from_config", _fail_from_config)

    nlp_calls = 0
    real_assert_nlp = engine_mod.assert_nlp_enabled

    def _counting_assert_nlp() -> list[tuple[str, str]]:
        nonlocal nlp_calls
        nlp_calls += 1
        return real_assert_nlp()

    monkeypatch.setattr(engine_mod, "assert_nlp_enabled", _counting_assert_nlp)

    app = create_app(settings=settings)
    with TestClient(app) as client:
        assert nlp_calls == 1
        resp1 = client.get("/stores/default")
        resp2 = client.get("/stores/default")

    assert resp1.status_code == 200
    assert resp2.status_code == 200
    assert nlp_calls == 1  # cached from engine startup, not re-run per request
    body = resp1.json()
    assert body["path"] == "stores/default"
    assert body["nlp_active"] is True
    assert body["raw_log"] == {"total_turns": 1, "pending_turns": 1, "users": 1, "runs": 1}
    assert body["qdrant_collections"][settings.collection_name] == 2


def test_get_store_status_does_not_block_while_engine_lock_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """status() must return promptly even while a slow flush holds engine._lock."""
    import threading

    from local_memory.engine import LocalMemoryEngine

    monkeypatch.setattr(
        "mem0.embeddings.ollama.OllamaEmbedding._ensure_model_exists",
        lambda self: None,
    )
    settings = MemorySettings(data_dir=tmp_path, ollama_base_url="http://127.0.0.1:1")
    engine = LocalMemoryEngine(settings=settings)
    try:
        memory = engine._get_memory()
        dims = settings.embed_dims
        memory.vector_store.insert(
            vectors=[[0.1] * dims],
            payloads=[{"data": "Fact 1", "user_id": "yusuke", "run_id": "r1", "hash": "h1"}],
            ids=[str(uuid.uuid4())],
        )

        lock_acquired = threading.Event()
        release_lock = threading.Event()

        def _hold_lock() -> None:
            with engine._lock:
                lock_acquired.set()
                release_lock.wait(timeout=5.0)

        holder = threading.Thread(target=_hold_lock, daemon=True)
        holder.start()
        assert lock_acquired.wait(timeout=2.0)

        try:
            st = engine.status()
            assert st["qdrant_collections"][settings.collection_name] == 1
        finally:
            release_lock.set()
            holder.join(timeout=2.0)
    finally:
        engine.close()


def test_raw_log_stats_uses_covering_indexes(tmp_path: Path) -> None:
    """RawLogStore.stats() should return exact counts using covering/partial indexes."""
    store = RawLogStore(tmp_path / "raw_turns.db")
    t1 = store.append_turn(
        user_id="alice",
        run_id="r1",
        role="user",
        content="Hello",
        timestamp="2026-12-27T10:00:00Z",
    )
    store.append_turn(
        user_id="bob",
        run_id="r2",
        role="user",
        content="World",
        timestamp="2026-12-27T10:01:00Z",
    )
    store.mark_ingested([t1.id])

    assert store.stats() == {
        "total_turns": 2,
        "pending_turns": 1,
        "users": 2,
        "runs": 2,
    }

    with store._connect() as conn:
        for query in (
            "SELECT COUNT(*) FROM raw_turns",
            "SELECT COUNT(*) FROM raw_turns WHERE ingested_at IS NULL",
            "SELECT COUNT(DISTINCT user_id) FROM raw_turns",
            "SELECT COUNT(DISTINCT run_id) FROM raw_turns",
        ):
            plans = [row["detail"] for row in conn.execute(f"EXPLAIN QUERY PLAN {query}").fetchall()]
            assert any("INDEX" in detail for detail in plans), f"Expected index scan for {query}: {plans}"
