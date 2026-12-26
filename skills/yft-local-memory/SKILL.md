---
name: yft-local-memory
description: Use the local long-term memory store via `aepcli local-memory` (AEP HTTP API) to recall prior facts, preferences, and decisions, and to log and flush session turns.
---

# Local Memory (`aepcli local-memory`)

A local long-term memory service is available at `http://127.0.0.1:8765` and interfaced via `aepcli local-memory`. Use it proactively whenever prior context, user preferences, past decisions, projects, or people may be relevant.

## Search Memory (Recall)

```bash
aepcli local-memory store :search default \
  --query "<question or topic>" \
  --user_id "${LOCAL_MEMORY_USER_ID:-$USER}" \
  --top_k 8
```

List or inspect stored memories directly:

```bash
aepcli local-memory memory list --max_page_size 20
aepcli local-memory memory get <memory-id>
aepcli local-memory store get default
```

## Save Turns & Flush (Remember)

Log raw turns verbatim (do not pre-summarize) with a stable `user_id` and per-session `run_id`, then flush at session end:

```bash
aepcli local-memory turn create "<turn-id>" \
  --user_id "${LOCAL_MEMORY_USER_ID:-$USER}" \
  --run_id "<session-id>" \
  --role user \
  --content "<verbatim text>"

aepcli local-memory store :flush default \
  --user_id "${LOCAL_MEMORY_USER_ID:-$USER}" \
  --run_id "<session-id>"
```

## Notes

- Prefer `aepcli local-memory` (HTTP server on `:8765`) over direct CLI access to avoid Qdrant file lock contention.
- If `aepcli` is not yet configured, register it once with:
  `aepcli core config add local-memory --openapi-path=http://127.0.0.1:8765/openapi.json --server-url=http://127.0.0.1:8765`
- If the memory server is unreachable, continue helping the user without blocking.
