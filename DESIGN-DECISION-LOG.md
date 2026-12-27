# Design Decision Log

## 2026-12-27 — Fast Non-Blocking `GET /stores/default` Without Full-Index Reads

- **Problem:** `GET /stores/default` (`LocalMemoryEngine.status()`) could take seconds to minutes because it:
  1. Unconditionally called `self._get_memory()`, which lazily initializes `Memory.from_config(...)`, contacts Ollama (`OllamaEmbedding._ensure_model_exists()`), and loads every embedded Qdrant collection's entire `storage.sqlite` (unpickling every point, 768-d vector, and payload into RAM via `LocalCollection.load_vectors()`).
  2. Acquired `self._lock` unconditionally, blocking completely behind any in-flight background `flush()` or `rebuild()` holding `self._lock` during long-running Ollama LLM calls.
  3. Re-ran `assert_nlp_enabled()` (full spaCy NER inference) on every request even though startup already verified spaCy.
  4. Executed `RawLogStore.stats()` as a single unindexed full-table scan over `raw_turns` (including `content` text blobs) for `COUNT(DISTINCT user_id)` and `COUNT(DISTINCT run_id)`.
- **Decision:**
  - Added `_read_qdrant_collection_counts_from_disk(qdrant_path)` to read collection names from `qdrant/meta.json` and point counts via read-only `SELECT COUNT(*) FROM points` on each collection's `storage.sqlite`, avoiding Mem0/Qdrant full-index deserialization and Ollama probes.
  - Updated `LocalMemoryEngine.status()` to never call `_get_memory()`, use non-blocking `self._lock.acquire(blocking=False)` only when `self._memory` is already initialized (falling back immediately to on-disk SQLite counts when contended), and cache `self._nlp_active` from startup.
  - Added covering indexes `idx_raw_turns_user_id` and `idx_raw_turns_run_id` in `RawLogStore` and split `RawLogStore.stats()` into four index-only queries.
  - Preserved the existing AEP `Store` response schema with no breaking changes to `openapi.json`.

## 2026-12-26 — Compact `SearchMemoryResult` Response and `view` Parameter on `:search`

- **Problem:** `POST /stores/default:search` reused the full CRUD `Memory` resource schema, always serialized `null` fields and empty `metadata`, and included a dead top-level `explanation: null` field (Mem0 OSS v3 attaches `score_details` per item rather than at the root). This made search responses much more verbose than Mem0 v3's search API.
- **Decision:**
  - Introduced a dedicated `SearchMemoryResult` response model and an AEP-157 `view` parameter (`BASIC` default, `FULL` opt-in) on `SearchMemoriesRequest`.
  - Default `BASIC` view returns compact hits (`memory`, `score`, `create_time`, plus `score_details` when `explain=true`), while `FULL` view adds `path`, `user_id`, `run_id`, `update_time`, and `metadata`.
  - Enabled `response_model_exclude_none=True` on `:search` endpoints and removed the dead top-level `explanation` field.

## 2026-12-26 — Unfiltered `store :search` Support and AEP-193 Error Handlers

- **Problem:** Running `aepcli memory store ':search' default --query "roadruler"` (without `--user_id` or `--run_id`) failed with `unable to execute request: failed to format JSON: invalid character 'I' looking for beginning of value`. `LocalMemoryEngine.search` passed `filters=None` to Mem0 v3 `memory.search()`, which raises `ValueError` unless `filters` contains at least one of `user_id`, `agent_id`, or `run_id`. Because `server.py` had no `ValueError` or global `Exception` handler, FastAPI returned plain-text `500 Internal Server Error`, causing `aepcli` to fail parsing `'I'` as JSON.
- **Decision:**
  - Updated `LocalMemoryEngine.search` to fall back to `memory._search_vector_store(query, {}, top_k, threshold, explain=explain)` when no `user_id` or `run_id` filter is provided, matching the pattern already used in `list_memories`.
  - Added `ValueError` (HTTP 400) and catch-all `Exception` (HTTP 500) handlers in `server.py` so every error returns AEP-193 `application/problem+json` instead of plain text.
  - Updated `_FakeMem0Memory.search` to enforce Mem0 v3's required entity filter, and added real-Mem0 + embedded Qdrant tests for unfiltered and filtered `store :search` (both via FastAPI `TestClient` and end-to-end via `aepcli`).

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
