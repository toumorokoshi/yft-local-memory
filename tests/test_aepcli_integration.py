from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from local_memory.config import MemorySettings
from local_memory.engine import LocalMemoryEngine
from local_memory.server import create_app


class _FakeQdrantCollection:
    def __init__(self, name: str, points_count: int) -> None:
        self.name = name
        self.points_count = points_count


class _FakeQdrantClient:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self._items = items

    def get_collections(self) -> Any:
        return type(
            "CollectionsResponse",
            (),
            {"collections": [_FakeQdrantCollection("memories", len(self._items))]},
        )()

    def get_collection(self, name: str) -> _FakeQdrantCollection:
        return _FakeQdrantCollection(name, len(self._items))

    def close(self) -> None:
        return None


class _FakeMem0Memory:
    """In-memory Mem0 stub so integration tests exercise real HTTP + SQLite + aepcli without Ollama."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.vector_store = type("VectorStore", (), {"client": _FakeQdrantClient(self.items)})()

    def add(
        self,
        messages: list[dict[str, str]],
        *,
        user_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        added: list[dict[str, Any]] = []
        for msg in messages:
            item = {
                "id": f"mem-{len(self.items) + 1}",
                "memory": msg["content"],
                "user_id": user_id,
                "run_id": run_id,
                "metadata": metadata or {},
            }
            self.items.append(item)
            added.append(item)
        return {"results": added}

    def _search_vector_store(
        self,
        query: str,
        filters: dict[str, Any],
        limit: int,
        threshold: float = 0.1,
        explain: bool = False,
        show_expired: bool = False,
    ) -> list[dict[str, Any]]:
        _ = (threshold, explain, show_expired)
        query_lower = query.lower()
        matches = []
        for item in self.items:
            if filters:
                if "user_id" in filters and item.get("user_id") != filters["user_id"]:
                    continue
                if "run_id" in filters and item.get("run_id") != filters["run_id"]:
                    continue
            if query_lower in item["memory"].lower():
                matches.append({**item, "score": 0.99})
        return matches[:limit]

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        threshold: float = 0.1,
        explain: bool = False,
    ) -> dict[str, Any]:
        if not filters or not any(k in filters for k in ("user_id", "agent_id", "run_id")):
            raise ValueError("filters must contain at least one of: user_id, agent_id, run_id.")
        return {
            "results": self._search_vector_store(
                query, filters, top_k, threshold, explain=explain
            )
        }

    def get_all(
        self,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 20,
        show_expired: bool = False,
    ) -> dict[str, Any]:
        _ = show_expired
        user_id = filters.get("user_id") if filters else None
        run_id = filters.get("run_id") if filters else None
        results = [
            item
            for item in self.items
            if (user_id is None or item.get("user_id") == user_id)
            and (run_id is None or item.get("run_id") == run_id)
        ]
        return {"results": results[:top_k]}

    def get(self, memory_id: str) -> dict[str, Any] | None:
        for item in self.items:
            if item["id"] == memory_id:
                return item
        return None

    def delete(self, memory_id: str) -> None:
        self.items[:] = [item for item in self.items if item["id"] != memory_id]


def _find_aepcli() -> str | None:
    found = shutil.which("aepcli")
    if found:
        return found
    for candidate in (
        Path.home() / "go" / "bin" / "aepcli",
        Path("/root/go/bin/aepcli"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    go_bin = shutil.which("go")
    if go_bin:
        gopath = subprocess.check_output([go_bin, "env", "GOPATH"], text=True).strip()
        candidate = Path(gopath) / "bin" / "aepcli"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_health(base_url: str, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
            time.sleep(0.05)
    raise RuntimeError(f"Server at {base_url} did not become healthy: {last_err}")


def _run_aepcli(aepcli_bin: str, *args: str) -> dict[str, Any]:
    proc = subprocess.run(
        [aepcli_bin, *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"aepcli failed (exit {proc.returncode}): {' '.join(args)}\n"
        f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
    )
    return json.loads(proc.stdout)


def test_aepcli_create_turn_flush_and_search(tmp_path: Path) -> None:
    aepcli_bin = _find_aepcli()
    if aepcli_bin is None:
        if os.environ.get("CI"):
            pytest.fail("aepcli binary not found in CI environment")
        pytest.skip("aepcli binary not installed locally")

    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    openapi_url = f"{base_url}/openapi.json"
    fake_memory = _FakeMem0Memory()

    def _make_engine() -> LocalMemoryEngine:
        eng = LocalMemoryEngine(settings=MemorySettings(data_dir=tmp_path))
        eng._memory = fake_memory  # type: ignore[assignment]
        return eng

    app = create_app(server_url=base_url, engine_factory=_make_engine)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        _wait_for_health(base_url)

        # 1. Log a turn via aepcli
        created = _run_aepcli(
            aepcli_bin,
            openapi_url,
            "turn",
            "create",
            "t1",
            "--user_id",
            "yusuke",
            "--run_id",
            "integration-session",
            "--role",
            "user",
            "--content",
            "Testing end-to-end aepcli flush against the local-memory server.",
        )
        assert created["path"] == "turns/1"
        assert created["user_id"] == "yusuke"
        assert created["run_id"] == "integration-session"
        assert created.get("ingest_time") is None

        # 2. Verify store reports 1 pending turn before flush
        status_before = _run_aepcli(aepcli_bin, openapi_url, "store", "get", "default")
        assert status_before["raw_log"]["total_turns"] == 1
        assert status_before["raw_log"]["pending_turns"] == 1

        # 3. Flush the session via aepcli
        flushed = _run_aepcli(
            aepcli_bin,
            openapi_url,
            "store",
            ":flush",
            "default",
            "--user_id",
            "yusuke",
            "--run_id",
            "integration-session",
        )
        assert flushed == {
            "flushed_turns": 1,
            "batches": 1,
            "memories_added": 1,
        }

        # 4. Verify the turn is marked ingested and pending_turns dropped to 0
        turn_after = _run_aepcli(aepcli_bin, openapi_url, "turn", "get", "1")
        assert turn_after["ingest_time"] is not None

        status_after = _run_aepcli(aepcli_bin, openapi_url, "store", "get", "default")
        assert status_after["raw_log"]["pending_turns"] == 0
        assert status_after["qdrant_collections"]["memories"] == 1

        # 5. Search the flushed memory via aepcli
        search_res = _run_aepcli(
            aepcli_bin,
            openapi_url,
            "store",
            ":search",
            "default",
            "--query",
            "aepcli flush",
            "--user_id",
            "yusuke",
            "--top_k",
            "5",
        )
        assert len(search_res["results"]) == 1
        assert "aepcli flush" in search_res["results"][0]["memory"]

        # 6. List turns and memories using AEP list query flags via aepcli
        listed_turns = _run_aepcli(
            aepcli_bin,
            openapi_url,
            "turn",
            "list",
            "--max_page_size",
            "5",
            "--filter",
            'user_id="yusuke"',
        )
        assert len(listed_turns["results"]) == 1
        assert listed_turns["results"][0]["path"] == "turns/1"

        listed_memories = _run_aepcli(
            aepcli_bin,
            openapi_url,
            "memory",
            "list",
            "--max_page_size",
            "5",
            "--filter",
            'user_id="yusuke"',
        )
        assert len(listed_memories["results"]) == 1
        assert "aepcli flush" in listed_memories["results"][0]["memory"]
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_aepcli_list_memories_filter_against_real_mem0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise standard AEP-160 --filter queries end-to-end against real Mem0 v3 + embedded Qdrant."""
    aepcli_bin = _find_aepcli()
    if aepcli_bin is None:
        if os.environ.get("CI"):
            pytest.fail("aepcli binary not found in CI environment")
        pytest.skip("aepcli binary not installed locally")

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
            vectors=[[0.1] * dims, [0.2] * dims, [0.3] * dims],
            payloads=[
                {
                    "data": "Yusuke uses local-memory with Mem0 v3.",
                    "user_id": "yusuke.tsutsumi",
                    "run_id": "session-1",
                    "hash": "hash-1",
                },
                {
                    "data": "Yusuke prefers embedded Qdrant on disk.",
                    "user_id": "yusuke.tsutsumi",
                    "run_id": "session-2",
                    "hash": "hash-2",
                },
                {
                    "data": "Alice works on another project.",
                    "user_id": "alice",
                    "run_id": "session-1",
                    "hash": "hash-3",
                },
            ],
            ids=[str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())],
        )
    finally:
        seed_engine.close()

    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    openapi_url = f"{base_url}/openapi.json"
    app = create_app(settings=settings, server_url=base_url)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        _wait_for_health(base_url)

        # Standard AEP-160 equality filter with dotted user_id value
        by_user = _run_aepcli(
            aepcli_bin,
            openapi_url,
            "memory",
            "list",
            "--max_page_size",
            "5",
            "--filter",
            'user_id="yusuke.tsutsumi"',
        )
        assert len(by_user["results"]) == 2
        assert {item["user_id"] for item in by_user["results"]} == {"yusuke.tsutsumi"}

        # Compound AEP-160 AND filter on user_id and run_id
        by_user_and_run = _run_aepcli(
            aepcli_bin,
            openapi_url,
            "memory",
            "list",
            "--max_page_size",
            "5",
            "--filter",
            'user_id="yusuke.tsutsumi" AND run_id="session-1"',
        )
        assert len(by_user_and_run["results"]) == 1
        assert by_user_and_run["results"][0]["user_id"] == "yusuke.tsutsumi"
        assert by_user_and_run["results"][0]["run_id"] == "session-1"
        assert "Mem0 v3" in by_user_and_run["results"][0]["memory"]

        # Unfiltered list returns memories across all users
        all_memories = _run_aepcli(
            aepcli_bin,
            openapi_url,
            "memory",
            "list",
            "--max_page_size",
            "5",
        )
        assert len(all_memories["results"]) == 3
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_aepcli_search_store_unfiltered_against_real_mem0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise `store :search default --query ...` without --user_id against real Mem0 v3 + Qdrant."""
    aepcli_bin = _find_aepcli()
    if aepcli_bin is None:
        if os.environ.get("CI"):
            pytest.fail("aepcli binary not found in CI environment")
        pytest.skip("aepcli binary not installed locally")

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
                    "data": "Roadruler checks traffic rule compliance.",
                    "user_id": "yusuke.tsutsumi",
                    "run_id": "session-1",
                    "hash": "rr-1",
                },
                {
                    "data": "Roadruler CI runs on every PR.",
                    "user_id": "alice",
                    "run_id": "session-2",
                    "hash": "rr-2",
                },
            ],
            ids=[str(uuid.uuid4()), str(uuid.uuid4())],
        )
    finally:
        seed_engine.close()

    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    openapi_url = f"{base_url}/openapi.json"
    app = create_app(settings=settings, server_url=base_url)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        _wait_for_health(base_url)

        # Unfiltered store :search (default BASIC view omits verbose fields)
        unfiltered = _run_aepcli(
            aepcli_bin,
            openapi_url,
            "store",
            ":search",
            "default",
            "--query",
            "roadruler",
        )
        assert "explanation" not in unfiltered
        assert len(unfiltered["results"]) == 2
        assert {item["memory"] for item in unfiltered["results"]} == {
            "Roadruler checks traffic rule compliance.",
            "Roadruler CI runs on every PR.",
        }
        assert all("user_id" not in item and "metadata" not in item for item in unfiltered["results"])

        # Filtered store :search with --user_id and --view FULL
        filtered = _run_aepcli(
            aepcli_bin,
            openapi_url,
            "store",
            ":search",
            "default",
            "--query",
            "roadruler",
            "--user_id",
            "yusuke.tsutsumi",
            "--view",
            "FULL",
        )
        assert len(filtered["results"]) == 1
        assert filtered["results"][0]["user_id"] == "yusuke.tsutsumi"
        assert filtered["results"][0]["memory"] == "Roadruler checks traffic rule compliance."
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
