---
name: local-memory
description: Use the local Mem0 OSS v3 memory store (`~/workspace/local-memory`) as your primary long-term memory to retrieve prior facts as needed and persist raw session turns at session end.
---

# Local Memory (`local-memory`)

Use `local-memory` as your **primary long-term memory store** across sessions.

- **Server (preferred if running):** `http://127.0.0.1:8765`
- **CLI fallback:** `uv --directory ~/workspace/local-memory run local-memory ...`
- **IDs:** Always pass a stable `user_id` (e.g. `yusuke`) and a per-session `run_id` (e.g. conversation ID or ISO date+slug).

## 1. Retrieve Facts (As Needed)
Query memory whenever prior context, user preferences, past decisions, projects, or people may be relevant—do not wait to be asked.

```bash
# HTTP (if server is up)
curl -s http://127.0.0.1:8765/search -H 'content-type: application/json' \
  -d '{"query": "<question>", "user_id": "yusuke", "top_k": 8}'

# CLI fallback
uv --directory ~/workspace/local-memory run local-memory search \
  --user yusuke --top-k 8 "<question>"
```

## 2. Persist Session Turns (At Session End)
Log **raw turns verbatim**—do not pre-summarize or filter facts yourself; the memory engine handles extraction. Preserve original ISO-8601 UTC timestamps.

At the end of a session (or periodically during long sessions), send the session's `user` and `assistant` turns and flush:

```bash
# HTTP: append each turn, then flush
curl -s http://127.0.0.1:8765/turns -H 'content-type: application/json' \
  -d '{"user_id":"yusuke","run_id":"<run_id>","role":"user","timestamp":"<ISO-8601>","content":"..."}'
curl -s http://127.0.0.1:8765/flush -H 'content-type: application/json' \
  -d '{"user_id":"yusuke","run_id":"<run_id>"}'

# CLI fallback
uv --directory ~/workspace/local-memory run local-memory log \
  --user yusuke --run "<run_id>" --role user --timestamp "<ISO-8601>" --no-auto-flush "<content>"
uv --directory ~/workspace/local-memory run local-memory flush --user yusuke --run "<run_id>"
```

## Rules
- **Single-process lock:** If the HTTP server on `:8765` is running, always use HTTP instead of the CLI so you don't contend on the embedded Qdrant lock.
- **Raw > summarized:** Always log raw turn content so `raw_turns.db` remains a lossless source of truth for future index rebuilds.
- **Never block the user:** If Ollama or the memory server is unreachable, still append to the raw log (`--no-auto-flush`) or note the failure briefly and continue helping the user.
