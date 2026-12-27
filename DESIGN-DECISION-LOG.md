# Design Decision Log

## 2026-12-26 — Standardize Agent Memory Recall on `store :search`

- **Problem:** `skills/yft-local-memory/SKILL.md` instructed agents to use `memory list` / `memory get` / `store get` to inspect stored memories directly, which returns overly verbose payloads and bypasses Mem0 v3's hybrid retrieval (`search`).
- **Decision:** Removed the list/inspect memory commands from `skills/yft-local-memory/SKILL.md` so agents exclusively use `aepcli local-memory store :search default` to retrieve prior context.

## 2026-12-26 — Mem0 v3 `get_all` Filter API and Real-Mem0 Integration Tests

- **Problem:** `GET /memories?filter=user_id="yusuke.tsutsumi"&max_page_size=5` returned HTTP 500 because `LocalMemoryEngine.list_memories` called `memory.get_all(user_id=..., limit=...)` using the legacy Mem0 v2 signature. Mem0 OSS v3 rejects top-level entity parameters (`user_id`, `run_id`) in `get_all()` and requires `filters={...}` and `top_k=...`. The existing `aepcli` integration test did not catch this because `_FakeMem0Memory.get_all` implemented the old v2 signature.
- **Decision:**
  - Updated `LocalMemoryEngine.list_memories` to pass `filters={"user_id": ..., "run_id": ...}` and `top_k=limit` to `memory.get_all(...)`.
  - When no `user_id` or `run_id` filter is provided, fall back to `memory._get_all_from_vector_store({}, fetch_limit, False, limit)` so unfiltered `GET /memories` continues to work without triggering Mem0 v3's required-entity-filter `ValueError`.
  - Updated `_FakeMem0Memory.get_all` to strictly match the Mem0 v3 signature (`filters`, `top_k`, `show_expired`).
  - Updated `LocalMemoryEngine._close_memory` to close `_telemetry_vector_store.client` in addition to `vector_store.client`, preventing Qdrant lock leaks on `~/.mem0/migrations_qdrant` across sequential `LocalMemoryEngine` lifecycles and rebuilds.
  - Added end-to-end integration tests (`test_aepcli_list_memories_filter_against_real_mem0` and `test_aep_api_list_memories_filter_with_real_mem0`) backed by real `mem0.Memory` and embedded on-disk Qdrant so Mem0 API mismatches cannot slip through test doubles.
