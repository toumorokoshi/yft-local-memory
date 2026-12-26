# Pi Extension for `local-memory`

Automatically sends a Pi coding agent session's user and assistant conversation turns to the `local-memory` HTTP server (`POST /turns` + `POST /turns:flush`) when a session closes.

## How It Works

1. Subscribes to Pi's `session_shutdown` lifecycle event (fires on quit, `/new`, `/resume`, and `/fork`; skips `/reload`).
2. Reads the active session branch via `ctx.sessionManager.getBranch()` and extracts non-empty `user` and `assistant` text messages (supporting both plain strings and structured `{ type: "text", text }` content blocks), preserving ISO-8601 UTC timestamps.
3. Tracks already-indexed entry IDs per session so repeated triggers never duplicate turns.
4. Posts each new turn to `POST ${LOCAL_MEMORY_URL}/turns` with `auto_flush: false`, then calls `POST ${LOCAL_MEMORY_URL}/turns:flush` with `{ user_id, run_id }`.
5. Fails gracefully with a warning if `local-memory` is unreachable so Pi never crashes on exit.

## Prerequisites

Start the `local-memory` HTTP server:

```bash
uv run local-memory serve --port 8765
```

## Install / Enable in Pi

### Option 1: Install as a local Pi package (recommended)

```bash
pi install /path/to/yft-local-memory/extensions/local-memory
```

### Option 2: Symlink into your Pi extensions directory

```bash
mkdir -p ~/.pi/agent/extensions
ln -s /path/to/yft-local-memory/extensions/local-memory ~/.pi/agent/extensions/local-memory
```

### Option 3: Try for a single Pi invocation

```bash
pi --extension /path/to/yft-local-memory/extensions/local-memory/index.ts
```

## Configuration

| Environment Variable | Default | Description |
| --- | --- | --- |
| `LOCAL_MEMORY_URL` | `http://127.0.0.1:8765` | Base URL of the `local-memory` HTTP server |
| `LOCAL_MEMORY_USER_ID` | `$USER` (or `"default"`) | `user_id` sent with turns and flush requests |
| `LOCAL_MEMORY_TURN_TIMEOUT_MS` | `10000` | Per-turn HTTP timeout in milliseconds |
| `LOCAL_MEMORY_FLUSH_TIMEOUT_MS` | `30000` | Flush HTTP timeout in milliseconds |

## Running Tests

Requires Node.js 22.6+ (native TypeScript execution):

```bash
cd extensions/local-memory
npm test
```
