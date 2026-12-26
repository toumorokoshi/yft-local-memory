# local-memory

Lightweight, always-on local long-term memory layer powered by **Mem0 OSS v3** (`mem0ai[nlp]`), embedded on-disk **Qdrant** (`memories` + `memories_entities`), **SQLite** (`raw_turns.db` + `history.db`), and **Ollama** (`nomic-embed-text` + `gemma4:e4b-it-qat`).

## Architecture

- **Authoritative Raw Log:** `~/.local/share/local-memory/raw_turns.db` (SQLite WAL) stores every turn with `user_id`, `run_id`, `role`, `content`, original UTC `timestamp`, and `ingested_at`.
- **Derived Memory Index:** Embedded on-disk Qdrant (`on_disk: True`, `embedding_model_dims: 768`) + `history.db`.
- **NLP Guardrail:** Asserts spaCy `en_core_web_sm` entity extraction is active at startup so hybrid search never silently degrades to semantic-only.
- **Low Idle RAM:** Ollama runs with `OLLAMA_KEEP_ALIVE=30s` so `gemma4:e4b-it-qat` unloads after batch flushes.

## Quickstart

```bash
# Check status (collections, raw log counts, NLP guardrail, RSS)
uv run local-memory status

# Log turns (buffers in raw_turns.db; auto-flushes every 6 turns by default)
uv run local-memory log --user yusuke --run session-1 --role user \
  --timestamp 2026-12-19T10:00:00Z \
  "I am building a local memory layer using Mem0 and Qdrant on my MacBook."

# Flush remaining buffered turns at session end
uv run local-memory flush --user yusuke --run session-1

# Hybrid search (semantic + BM25 + spaCy entities)
uv run local-memory search --user yusuke --explain "What am I building on my MacBook?"

# Rebuild index from raw_turns.db (e.g. after upgrading extractor or embedder)
uv run local-memory rebuild --yes

# Run single-process HTTP server (recommended for concurrent multi-agent access)
uv run local-memory serve --port 8765
```

## Configuration (Environment Variables)

| Variable | Default |
| --- | --- |
| `LOCAL_MEMORY_DATA_DIR` | `~/.local/share/local-memory` |
| `LOCAL_MEMORY_OLLAMA_URL` | `http://localhost:11434` |
| `LOCAL_MEMORY_LLM_MODEL` | `gemma4:e4b-it-qat` |
| `LOCAL_MEMORY_EMBED_MODEL` | `nomic-embed-text` |
| `LOCAL_MEMORY_EMBED_DIMS` | `768` |
| `LOCAL_MEMORY_BATCH_SIZE` | `6` |
| `LOCAL_MEMORY_COLLECTION` | `memories` |
