# local-memory

Lightweight, always-on local long-term memory layer powered by **Mem0 OSS v3** (`mem0ai[nlp]`), embedded on-disk **Qdrant** (`memories` + `memories_entities`), **SQLite** (`raw_turns.db` + `history.db`), and **Ollama** (`nomic-embed-text` + `gemma4:e4b-it-qat`).

## Architecture

- **Authoritative Raw Log:** `~/.local/share/local-memory/raw_turns.db` (SQLite WAL) stores every turn with `user_id`, `run_id`, `role`, `content`, original UTC `timestamp`, and `ingested_at`.
- **Derived Memory Index:** Embedded on-disk Qdrant (`on_disk: True`, `embedding_model_dims: 768`) + `history.db`.
- **NLP Guardrail:** Asserts spaCy `en_core_web_sm` entity extraction is active at startup so hybrid search never silently degrades to semantic-only.
- **Low Idle RAM:** Ollama runs with `OLLAMA_KEEP_ALIVE=30s` so `gemma4:e4b-it-qat` unloads after batch flushes.
- **AEP-Compliant HTTP API:** Exposes an [aep.dev](https://aep.dev)-compliant OpenAPI 3.1 API (`openapi.json`) validated with `aep-openapi-linter`.

## Quickstart

```bash
# Run single-process HTTP server (recommended for concurrent multi-agent access)
uv run local-memory serve --port 8765

# Check status via CLI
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
```

## Using `aepcli` with the Local API

The HTTP server implements the [aep.dev](https://aep.dev) resource-oriented API design (`Turn`, `Memory`, and `Store` resources) with its OpenAPI definition checked in at `openapi.json` and served live at `http://127.0.0.1:8765/openapi.json`.

### 1. Install `aepcli`

Install via Go (Go 1.22+):

```bash
go install github.com/aep-dev/aep-monorepo/aepcli/cmd/aepcli@main
```

Ensure `$(go env GOPATH)/bin` is on your `PATH`, or download a pre-built binary from the [aepcli GitHub Releases](https://github.com/aep-dev/aepcli/releases).

### 2. Register the `local-memory` API in `aepcli`

Start the server (`uv run local-memory serve --port 8765`), then register a named config alias once so you don't have to pass the OpenAPI path on every call:

```bash
aepcli core config add local-memory \
  --openapi-path=http://127.0.0.1:8765/openapi.json \
  --server-url=http://127.0.0.1:8765
```

(You can also point `--openapi-path` at the local `./openapi.json` file or invoke `aepcli ./openapi.json ...` directly without registering an alias.)

### 3. Common `aepcli` Commands

```bash
# Discover available resources (memory, store, turn)
aepcli local-memory --help

# Check store status (Qdrant collections, raw log counts, NLP guardrail, RSS)
aepcli local-memory store get default

# Log a raw turn
aepcli local-memory turn create t1 \
  --user_id yusuke \
  --run_id session-1 \
  --role user \
  --content "I am building a local memory layer using Mem0 and Qdrant on my MacBook."

# List or get raw turns
aepcli local-memory turn list --max_page_size 20
aepcli local-memory turn get 1

# Flush pending turns for a session into Mem0
aepcli local-memory store :flush default --user_id yusuke --run_id session-1

# Search extracted memories (hybrid semantic + BM25 + spaCy entities)
aepcli local-memory store :search default \
  --query "What am I building on my MacBook?" \
  --user_id yusuke \
  --top_k 8

# List, inspect, or delete extracted memories
aepcli local-memory memory list --max_page_size 20
aepcli local-memory memory get <memory-id>
aepcli local-memory memory delete <memory-id>

# Rebuild Qdrant + history.db from raw_turns.db
aepcli local-memory store :rebuild default
```

## Validating the OpenAPI Spec (`aep-openapi-linter`)

```bash
# Regenerate openapi.json from FastAPI
uv run local-memory openapi -o openapi.json

# Lint against aep-dev/aep-openapi-linter via Spectral
npx --yes @stoplight/spectral-cli lint --fail-severity=hint openapi.json
```

## Agent Skill

A concise agent skill for seeding system prompts is provided in `skills/yft-local-memory/SKILL.md`.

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
