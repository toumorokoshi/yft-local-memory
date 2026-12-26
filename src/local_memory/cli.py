from __future__ import annotations

import json
from pathlib import Path

import click
import uvicorn

from local_memory.config import MemorySettings
from local_memory.engine import LocalMemoryEngine
from local_memory.server import create_app


def _make_settings(data_dir: str | None) -> MemorySettings:
    if data_dir:
        return MemorySettings(data_dir=Path(data_dir).expanduser())
    return MemorySettings()


@click.group()
@click.option(
    "--data-dir",
    default=None,
    help="Override data directory (default: ~/.local/share/local-memory).",
)
@click.pass_context
def main(ctx: click.Context, data_dir: str | None) -> None:
    """Lightweight local Mem0 OSS v3 memory layer."""
    ctx.ensure_object(dict)
    ctx.obj["settings"] = _make_settings(data_dir)


@main.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show storage stats, Qdrant collections, NLP status, and RSS memory."""
    engine = LocalMemoryEngine(settings=ctx.obj["settings"])
    try:
        click.echo(json.dumps(engine.status(), indent=2))
    finally:
        engine.close()


@main.command("log")
@click.option("--user", "user_id", required=True, help="User ID.")
@click.option("--run", "run_id", required=True, help="Session / run ID.")
@click.option(
    "--role",
    type=click.Choice(["user", "assistant", "system"]),
    default="user",
    show_default=True,
)
@click.option("--timestamp", default=None, help="Original ISO-8601 timestamp (UTC if naive).")
@click.option("--no-auto-flush", is_flag=True, help="Only append to raw log; do not auto-flush.")
@click.argument("content")
@click.pass_context
def log_cmd(
    ctx: click.Context,
    user_id: str,
    run_id: str,
    role: str,
    timestamp: str | None,
    no_auto_flush: bool,
    content: str,
) -> None:
    """Append a raw turn to raw_turns.db (and flush when batch threshold is reached)."""
    engine = LocalMemoryEngine(settings=ctx.obj["settings"])
    try:
        res = engine.log_turn(
            user_id=user_id,
            run_id=run_id,
            role=role,
            content=content,
            timestamp=timestamp,
            auto_flush=not no_auto_flush,
            async_flush=False,
        )
        click.echo(json.dumps(res, indent=2))
    finally:
        engine.close()


@main.command()
@click.option("--user", "user_id", default=None, help="Filter by user ID.")
@click.option("--run", "run_id", default=None, help="Filter by run ID.")
@click.pass_context
def flush(ctx: click.Context, user_id: str | None, run_id: str | None) -> None:
    """Flush pending raw turns into Mem0 in chronological batches."""
    engine = LocalMemoryEngine(settings=ctx.obj["settings"])
    try:
        res = engine.flush(user_id=user_id, run_id=run_id)
        click.echo(json.dumps(res, indent=2))
    finally:
        engine.close()


@main.command()
@click.option("--user", "user_id", default=None, help="Filter by user ID.")
@click.option("--run", "run_id", default=None, help="Filter by run ID.")
@click.option("--top-k", default=10, show_default=True, type=int)
@click.option("--threshold", default=0.1, show_default=True, type=float)
@click.option("--explain", is_flag=True, help="Include hybrid retrieval scoring breakdown.")
@click.argument("query")
@click.pass_context
def search(
    ctx: click.Context,
    user_id: str | None,
    run_id: str | None,
    top_k: int,
    threshold: float,
    explain: bool,
    query: str,
) -> None:
    """Run hybrid semantic + BM25 + spaCy entity search."""
    engine = LocalMemoryEngine(settings=ctx.obj["settings"])
    try:
        res = engine.search(
            query,
            user_id=user_id,
            run_id=run_id,
            top_k=top_k,
            threshold=threshold,
            explain=explain,
        )
        click.echo(json.dumps(res, indent=2, default=str))
    finally:
        engine.close()


@main.command()
@click.option("--yes", is_flag=True, help="Skip confirmation prompt.")
@click.pass_context
def rebuild(ctx: click.Context, yes: bool) -> None:
    """Wipe Qdrant + history.db and replay all raw turns chronologically."""
    if not yes:
        click.confirm(
            "This will wipe Qdrant (memories + memories_entities) and history.db, "
            "then replay raw_turns.db. Continue?",
            abort=True,
        )
    engine = LocalMemoryEngine(settings=ctx.obj["settings"])
    try:
        res = engine.rebuild()
        click.echo(json.dumps(res, indent=2))
    finally:
        engine.close()


@main.command("export-jsonl")
@click.argument("output", type=click.Path(dir_okay=False, path_type=Path))
@click.pass_context
def export_jsonl(ctx: click.Context, output: Path) -> None:
    """Export raw_turns.db to a JSONL file."""
    engine = LocalMemoryEngine(settings=ctx.obj["settings"], verify_nlp=False)
    try:
        count = engine.raw_log.export_jsonl(output)
        click.echo(f"Exported {count} turns to {output}")
    finally:
        engine.close()


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8765, show_default=True, type=int)
@click.pass_context
def serve(ctx: click.Context, host: str, port: int) -> None:
    """Run a single-process local HTTP server owning the embedded Qdrant lock."""
    app = create_app(settings=ctx.obj["settings"])
    uvicorn.run(app, host=host, port=port, log_level="info")


@main.command("openapi")
@click.option(
    "--output",
    "-o",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write OpenAPI JSON to a file instead of stdout.",
)
@click.pass_context
def openapi_cmd(ctx: click.Context, output: Path | None) -> None:
    """Export the AEP-compliant OpenAPI 3.1 schema."""
    app = create_app(settings=ctx.obj["settings"])
    payload = json.dumps(app.openapi(), indent=2) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
        click.echo(f"Wrote OpenAPI schema to {output}")
    else:
        click.echo(payload, nl=False)
