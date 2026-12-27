from __future__ import annotations

import base64
import logging
import re
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Body, FastAPI, HTTPException, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from local_memory.config import MemorySettings
from local_memory.engine import LocalMemoryEngine
from local_memory.raw_log import RawTurn

logger = logging.getLogger(__name__)


class ErrorResponse(BaseModel):
    """AEP-193 / RFC 9457 problem details error response."""

    type: str = Field(
        default="about:blank",
        description="A URI reference that identifies the problem type.",
    )
    title: str = Field(description="A short, human-readable summary of the problem type.")
    status: int = Field(description="The HTTP status code.")
    detail: str = Field(description="A human-readable explanation specific to this occurrence.")
    instance: str | None = Field(
        default=None,
        description="A URI reference that identifies the specific occurrence of the problem.",
    )


class Turn(BaseModel):
    """A raw conversational turn persisted in the authoritative SQLite log."""

    model_config = ConfigDict(
        json_schema_extra={
            "x-aep-resource": {
                "type": "local-memory.aep.dev/turn",
                "singular": "turn",
                "plural": "turns",
                "patterns": ["turns/{turn}"],
            }
        }
    )

    path: str = Field(
        default="",
        description="Resource path in the form `turns/{turn}`.",
        json_schema_extra={"readOnly": True},
    )
    user_id: str = Field(description="Stable identifier for the user.")
    run_id: str = Field(description="Session or run identifier.")
    role: Literal["user", "assistant", "system"] = Field(
        description="Role of the speaker for this turn."
    )
    content: str = Field(description="Raw verbatim turn text.")
    create_time: str | None = Field(
        default=None,
        description="Original UTC ISO-8601 creation timestamp.",
        json_schema_extra={"format": "date-time"},
    )
    ingest_time: str | None = Field(
        default=None,
        description="UTC ISO-8601 timestamp when this turn was ingested into Mem0.",
        json_schema_extra={"readOnly": True, "format": "date-time"},
    )
    auto_flush: bool = Field(
        default=True,
        description="Whether to trigger an asynchronous batch flush when the batch size is reached.",
    )


class ListTurnsResponse(BaseModel):
    """Paginated list of Turn resources."""

    results: list[Turn] = Field(description="Turns in this page.")
    next_page_token: str = Field(
        default="",
        description="Token to retrieve the next page of results, or empty if no more pages.",
    )


class FlushTurnsRequest(BaseModel):
    """Request body for flushing pending raw turns into Mem0."""

    user_id: str | None = Field(default=None, description="Optional user ID filter.")
    run_id: str | None = Field(default=None, description="Optional session / run ID filter.")


class FlushTurnsResponse(BaseModel):
    """Result summary for flushing pending raw turns."""

    flushed_turns: int = Field(description="Number of turns ingested into Mem0.")
    batches: int = Field(description="Number of chronological batches processed.")
    memories_added: int = Field(description="Number of memory items added or updated.")


class Memory(BaseModel):
    """An extracted long-term memory stored in Mem0 / Qdrant."""

    model_config = ConfigDict(
        json_schema_extra={
            "x-aep-resource": {
                "type": "local-memory.aep.dev/memory",
                "singular": "memory",
                "plural": "memories",
                "patterns": ["memories/{memory}"],
            }
        }
    )

    path: str = Field(
        description="Resource path in the form `memories/{memory}`.",
        json_schema_extra={"readOnly": True},
    )
    memory: str = Field(description="Extracted memory text.")
    user_id: str | None = Field(default=None, description="Owning user ID.")
    run_id: str | None = Field(default=None, description="Originating session / run ID.")
    score: float | None = Field(
        default=None,
        description="Relevance score when returned from search.",
        json_schema_extra={"readOnly": True},
    )
    create_time: str | None = Field(
        default=None,
        description="UTC ISO-8601 creation timestamp.",
        json_schema_extra={"readOnly": True, "format": "date-time"},
    )
    update_time: str | None = Field(
        default=None,
        description="UTC ISO-8601 last update timestamp.",
        json_schema_extra={"readOnly": True, "format": "date-time"},
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional structured metadata associated with the memory.",
    )


class ListMemoriesResponse(BaseModel):
    """Paginated list of Memory resources."""

    results: list[Memory] = Field(description="Memories in this page.")
    next_page_token: str = Field(
        default="",
        description="Token to retrieve the next page of results, or empty if no more pages.",
    )


class SearchMemoryResult(BaseModel):
    """A compact memory match returned by search."""

    memory: str = Field(description="Extracted memory text.")
    score: float | None = Field(
        default=None,
        description="Relevance score from hybrid retrieval.",
    )
    create_time: str | None = Field(
        default=None,
        description="UTC ISO-8601 creation timestamp.",
        json_schema_extra={"format": "date-time"},
    )
    score_details: dict[str, Any] | None = Field(
        default=None,
        description="Optional per-result hybrid retrieval scoring breakdown when explain=true.",
    )
    path: str | None = Field(
        default=None,
        description="Resource path in the form `memories/{memory}` (included when view=FULL).",
    )
    user_id: str | None = Field(
        default=None,
        description="Owning user ID (included when view=FULL).",
    )
    run_id: str | None = Field(
        default=None,
        description="Originating session / run ID (included when view=FULL).",
    )
    update_time: str | None = Field(
        default=None,
        description="UTC ISO-8601 last update timestamp (included when view=FULL).",
        json_schema_extra={"format": "date-time"},
    )
    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Additional structured metadata (included when view=FULL).",
    )


class SearchMemoriesRequest(BaseModel):
    """Request body for hybrid semantic + BM25 + entity search over memories."""

    query: str = Field(description="Natural-language search query.")
    user_id: str | None = Field(default=None, description="Optional user ID filter.")
    run_id: str | None = Field(default=None, description="Optional session / run ID filter.")
    top_k: int = Field(default=10, ge=1, le=100, description="Maximum number of results to return.")
    threshold: float = Field(
        default=0.1,
        ge=0.0,
        description="Minimum similarity score threshold.",
    )
    explain: bool = Field(
        default=False,
        description="Whether to include per-result hybrid retrieval scoring diagnostics.",
    )
    view: Literal["BASIC", "FULL"] = Field(
        default="BASIC",
        description=(
            'Response detail level: "BASIC" returns compact hits (memory, score, create_time); '
            '"FULL" also includes path, user_id, run_id, update_time, and metadata.'
        ),
    )


class SearchMemoriesResponse(BaseModel):
    """Search results for a memory query."""

    results: list[SearchMemoryResult] = Field(description="Matched memories ranked by relevance.")


class RawLogStats(BaseModel):
    """Summary counters for the SQLite raw turn log."""

    total_turns: int = Field(description="Total number of stored raw turns.")
    pending_turns: int = Field(description="Number of turns not yet ingested into Mem0.")
    users: int = Field(description="Number of distinct user IDs.")
    runs: int = Field(description="Number of distinct run IDs.")


class Store(BaseModel):
    """Status and configuration of the local memory store."""

    model_config = ConfigDict(
        json_schema_extra={
            "x-aep-resource": {
                "type": "local-memory.aep.dev/store",
                "singular": "store",
                "plural": "stores",
                "patterns": ["stores/{store}"],
            }
        }
    )

    path: str = Field(
        description="Resource path in the form `stores/{store}`.",
        json_schema_extra={"readOnly": True},
    )
    data_dir: str = Field(
        description="Directory containing SQLite and Qdrant storage.",
        json_schema_extra={"readOnly": True},
    )
    llm_model: str = Field(
        description="Configured Ollama LLM model.",
        json_schema_extra={"readOnly": True},
    )
    embed_model: str = Field(
        description="Configured Ollama embedding model.",
        json_schema_extra={"readOnly": True},
    )
    embed_dims: int = Field(
        description="Configured embedding vector dimensions.",
        json_schema_extra={"readOnly": True},
    )
    batch_size: int = Field(
        description="Number of pending turns per automatic flush batch.",
        json_schema_extra={"readOnly": True},
    )
    nlp_active: bool = Field(
        description="Whether spaCy entity extraction is active.",
        json_schema_extra={"readOnly": True},
    )
    raw_log: RawLogStats = Field(
        description="Raw turn log statistics.",
        json_schema_extra={"readOnly": True},
    )
    qdrant_collections: dict[str, int] = Field(
        description="Point counts per embedded Qdrant collection.",
        json_schema_extra={"readOnly": True},
    )
    rss_mb: float = Field(
        description="Peak resident set size of the server process in MiB.",
        json_schema_extra={"readOnly": True},
    )


class RebuildStoreRequest(BaseModel):
    """Request body for rebuilding the derived memory index from raw_turns.db."""


class RebuildStoreResponse(BaseModel):
    """Summary of a full index rebuild."""

    reset_turns: int = Field(description="Number of raw turns reset for replay.")
    flushed_turns: int = Field(description="Number of turns re-ingested into Mem0.")
    batches: int = Field(description="Number of chronological batches replayed.")
    memories_added: int = Field(description="Number of memories extracted during rebuild.")


_FILTER_PAIR_RE = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s]+))""")


def _parse_filter(filter_expr: str | None) -> tuple[str | None, str | None]:
    """Parse simple AEP-160 equality filters for user_id and run_id."""
    if not filter_expr:
        return None, None
    user_id: str | None = None
    run_id: str | None = None
    for match in _FILTER_PAIR_RE.finditer(filter_expr):
        key = match.group(1)
        val = match.group(2) if match.group(2) is not None else (
            match.group(3) if match.group(3) is not None else match.group(4)
        )
        if key == "user_id":
            user_id = val
        elif key == "run_id":
            run_id = val
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported filter field '{key}'. Supported fields: user_id, run_id.",
            )
    return user_id, run_id


def _decode_page_token(page_token: str | None) -> int:
    if not page_token:
        return 0
    try:
        raw = base64.urlsafe_b64decode(page_token.encode("ascii")).decode("ascii")
        offset = int(raw)
        if offset < 0:
            raise ValueError("negative offset")
        return offset
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid page_token.") from exc


def _encode_page_token(offset: int) -> str:
    return base64.urlsafe_b64encode(str(offset).encode("ascii")).decode("ascii")


def _turn_to_resource(turn: RawTurn, *, auto_flush: bool = True) -> Turn:
    return Turn(
        path=f"turns/{turn.id}",
        user_id=turn.user_id,
        run_id=turn.run_id,
        role=turn.role,  # type: ignore[arg-type]
        content=turn.content,
        create_time=turn.timestamp,
        ingest_time=turn.ingested_at,
        auto_flush=auto_flush,
    )


def _mem0_item_to_resource(item: dict[str, Any]) -> Memory:
    mem_id = str(item.get("id", ""))
    return Memory(
        path=f"memories/{mem_id}",
        memory=str(item.get("memory", item.get("text", ""))),
        user_id=item.get("user_id"),
        run_id=item.get("run_id"),
        score=item.get("score"),
        create_time=item.get("created_at"),
        update_time=item.get("updated_at"),
        metadata=item.get("metadata") or {},
    )


def _mem0_item_to_search_result(
    item: dict[str, Any],
    *,
    view: Literal["BASIC", "FULL"] = "BASIC",
) -> SearchMemoryResult:
    base: dict[str, Any] = {
        "memory": str(item.get("memory", item.get("text", ""))),
        "score": item.get("score"),
        "create_time": item.get("created_at"),
        "score_details": item.get("score_details"),
    }
    if view == "FULL":
        mem_id = str(item.get("id", ""))
        metadata = item.get("metadata")
        base.update(
            {
                "path": f"memories/{mem_id}" if mem_id else None,
                "user_id": item.get("user_id"),
                "run_id": item.get("run_id"),
                "update_time": item.get("updated_at"),
                "metadata": metadata if metadata else None,
            }
        )
    return SearchMemoryResult(**base)


def _problem_response(
    status: int,
    title: str,
    detail: str,
    instance: str | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        type="about:blank",
        title=title,
        status=status,
        detail=detail,
        instance=instance,
    )
    return JSONResponse(
        status_code=status,
        content=body.model_dump(exclude_none=True),
        media_type="application/problem+json",
    )


def create_app(
    settings: MemorySettings | None = None,
    *,
    server_url: str = "http://127.0.0.1:8765",
    engine_factory: Callable[[], LocalMemoryEngine] | None = None,
) -> FastAPI:
    engine_holder: dict[str, LocalMemoryEngine] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        engine_holder["engine"] = (
            engine_factory() if engine_factory is not None else LocalMemoryEngine(settings=settings)
        )
        try:
            yield
        finally:
            engine_holder["engine"].close()

    app = FastAPI(
        title="local-memory",
        version="0.1.0",
        description=(
            "AEP-compliant local long-term memory API backed by Mem0 OSS v3, "
            "embedded Qdrant, SQLite, and Ollama."
        ),
        contact={"name": "Yusuke Tsutsumi", "email": "yusuke@tsutsumi.io"},
        servers=[{"url": server_url, "description": "Local memory server"}],
        lifespan=lifespan,
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        return _problem_response(
            status=exc.status_code,
            title="Request Error",
            detail=str(exc.detail),
            instance=str(request.url.path),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _problem_response(
            status=400,
            title="Invalid Request",
            detail=str(exc),
            instance=str(request.url.path),
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        return _problem_response(
            status=400,
            title="Invalid Request",
            detail=str(exc),
            instance=str(request.url.path),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error for %s %s", request.method, request.url.path)
        return _problem_response(
            status=500,
            title="Internal Server Error",
            detail=str(exc) or exc.__class__.__name__,
            instance=str(request.url.path),
        )

    def _engine() -> LocalMemoryEngine:
        eng = engine_holder.get("engine")
        if eng is None:
            raise HTTPException(status_code=503, detail="Memory engine not initialized")
        return eng

    error_responses: dict[int | str, dict[str, Any]] = {
        "default": {
            "description": "Error response.",
            "model": ErrorResponse,
            "content": {
                "application/problem+json": {
                    "schema": {"$ref": "#/components/schemas/ErrorResponse"}
                }
            },
        }
    }

    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # --- Turn resource (turns/{turn}) ---

    @app.post(
        "/turns",
        operation_id="CreateTurn",
        summary="Create a turn",
        description="Append a raw conversational turn to raw_turns.db and optionally schedule an async flush.",
        response_model=Turn,
        responses=error_responses,
    )
    def create_turn(
        turn: Turn = Body(..., description="Turn resource to create."),
        id: str = Query(
            default="",
            description="Optional client-specified turn identifier (ignored; server assigns monotonic IDs).",
        ),
    ) -> Turn:
        _ = id
        res = _engine().log_turn(
            user_id=turn.user_id,
            run_id=turn.run_id,
            role=turn.role,
            content=turn.content,
            timestamp=turn.create_time,
            auto_flush=turn.auto_flush,
            async_flush=True,
        )
        raw = res["turn"]
        return Turn(
            path=f"turns/{raw['id']}",
            user_id=raw["user_id"],
            run_id=raw["run_id"],
            role=raw["role"],
            content=raw["content"],
            create_time=raw["timestamp"],
            ingest_time=raw["ingested_at"],
            auto_flush=turn.auto_flush,
        )

    @app.get(
        "/turns",
        operation_id="ListTurns",
        summary="List turns",
        description="List raw conversational turns ordered chronologically.",
        response_model=ListTurnsResponse,
        responses=error_responses,
    )
    def list_turns(
        max_page_size: int = Query(
            default=50,
            ge=1,
            le=500,
            description="Maximum number of turns to return per page.",
        ),
        page_token: str = Query(
            default="",
            description="Opaque pagination token returned by a previous ListTurns call.",
        ),
        skip: int = Query(
            default=0,
            ge=0,
            description="Number of turns to skip before returning results.",
        ),
        filter: str | None = Query(
            default=None,
            description='Optional filter expression (e.g. `user_id="yusuke" AND run_id="session-1"`).',
        ),
    ) -> ListTurnsResponse:
        user_id, run_id = _parse_filter(filter)
        offset = _decode_page_token(page_token) + skip
        turns, has_more = _engine().list_turns(
            user_id=user_id,
            run_id=run_id,
            limit=max_page_size,
            offset=offset,
        )
        next_token = _encode_page_token(offset + len(turns)) if has_more else ""
        return ListTurnsResponse(
            results=[_turn_to_resource(t) for t in turns],
            next_page_token=next_token,
        )

    @app.get(
        "/turns/{turn}",
        operation_id="GetTurn",
        summary="Get a turn",
        description="Retrieve a single raw conversational turn by ID.",
        response_model=Turn,
        responses=error_responses,
    )
    def get_turn(
        turn: str = Path(..., description="The turn identifier."),
    ) -> Turn:
        try:
            turn_id = int(turn)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=f"Turn '{turn}' not found.") from exc
        raw = _engine().get_turn(turn_id)
        if raw is None:
            raise HTTPException(status_code=404, detail=f"Turn '{turn}' not found.")
        return _turn_to_resource(raw)

    @app.post(
        "/turns:flush",
        include_in_schema=False,
        response_model=FlushTurnsResponse,
    )
    def flush_turns(
        req: FlushTurnsRequest = Body(..., description="Optional user/run filters for flushing."),
    ) -> FlushTurnsResponse:
        res = _engine().flush(user_id=req.user_id, run_id=req.run_id)
        return FlushTurnsResponse(**res)

    # --- Memory resource (memories/{memory}) ---

    @app.get(
        "/memories",
        operation_id="ListMemories",
        summary="List memories",
        description="List extracted long-term memories.",
        response_model=ListMemoriesResponse,
        responses=error_responses,
    )
    def list_memories(
        max_page_size: int = Query(
            default=50,
            ge=1,
            le=500,
            description="Maximum number of memories to return per page.",
        ),
        page_token: str = Query(
            default="",
            description="Opaque pagination token returned by a previous ListMemories call.",
        ),
        skip: int = Query(
            default=0,
            ge=0,
            description="Number of memories to skip before returning results.",
        ),
        filter: str | None = Query(
            default=None,
            description='Optional filter expression (e.g. `user_id="yusuke"`).',
        ),
    ) -> ListMemoriesResponse:
        user_id, run_id = _parse_filter(filter)
        offset = _decode_page_token(page_token) + skip
        all_items = _engine().list_memories(
            user_id=user_id,
            run_id=run_id,
            limit=offset + max_page_size + 1,
        )
        page = all_items[offset : offset + max_page_size]
        has_more = len(all_items) > offset + max_page_size
        next_token = _encode_page_token(offset + len(page)) if has_more else ""
        return ListMemoriesResponse(
            results=[_mem0_item_to_resource(item) for item in page],
            next_page_token=next_token,
        )

    @app.get(
        "/memories/{memory}",
        operation_id="GetMemory",
        summary="Get a memory",
        description="Retrieve a single extracted memory by ID.",
        response_model=Memory,
        responses=error_responses,
    )
    def get_memory(
        memory: str = Path(..., description="The memory identifier."),
    ) -> Memory:
        item = _engine().get_memory(memory)
        if not item:
            raise HTTPException(status_code=404, detail=f"Memory '{memory}' not found.")
        return _mem0_item_to_resource(item)

    @app.delete(
        "/memories/{memory}",
        operation_id="DeleteMemory",
        summary="Delete a memory",
        description="Delete an extracted memory by ID.",
        status_code=204,
        responses=error_responses,
    )
    def delete_memory(
        memory: str = Path(..., description="The memory identifier."),
    ) -> Response:
        _engine().delete_memory(memory)
        return Response(status_code=204)

    @app.post(
        "/memories:search",
        include_in_schema=False,
        response_model=SearchMemoriesResponse,
        response_model_exclude_none=True,
    )
    def search_memories(
        req: SearchMemoriesRequest = Body(..., description="Search parameters."),
    ) -> SearchMemoriesResponse:
        raw = _engine().search(
            req.query,
            user_id=req.user_id,
            run_id=req.run_id,
            top_k=req.top_k,
            threshold=req.threshold,
            explain=req.explain,
        )
        items = raw.get("results", []) if isinstance(raw, dict) else []
        return SearchMemoriesResponse(
            results=[_mem0_item_to_search_result(item, view=req.view) for item in items],
        )

    # --- Store resource (stores/{store}) ---

    @app.get(
        "/stores/{store}",
        operation_id="GetStore",
        summary="Get store status",
        description="Retrieve status, Qdrant collection counts, NLP guardrail state, and RSS memory for the store (`stores/default`).",
        response_model=Store,
        responses=error_responses,
    )
    def get_store(
        store: str = Path(..., description="Store identifier (use `default`)."),
    ) -> Store:
        if store != "default":
            raise HTTPException(status_code=404, detail=f"Store '{store}' not found.")
        st = _engine().status()
        return Store(path=f"stores/{store}", **st)

    @app.post(
        "/stores/{store}:flush",
        operation_id=":FlushStore",
        summary="Flush pending turns",
        description="Flush pending raw turns into Mem0 in chronological batches.",
        response_model=FlushTurnsResponse,
        responses=error_responses,
    )
    def flush_store(
        store: str = Path(..., description="Store identifier (use `default`)."),
        req: FlushTurnsRequest = Body(..., description="Optional user/run filters for flushing."),
    ) -> FlushTurnsResponse:
        if store != "default":
            raise HTTPException(status_code=404, detail=f"Store '{store}' not found.")
        res = _engine().flush(user_id=req.user_id, run_id=req.run_id)
        return FlushTurnsResponse(**res)

    @app.post(
        "/stores/{store}:search",
        operation_id=":SearchStore",
        summary="Search memories",
        description="Run hybrid semantic, BM25, and spaCy entity search over extracted memories.",
        response_model=SearchMemoriesResponse,
        response_model_exclude_none=True,
        responses=error_responses,
    )
    def search_store(
        store: str = Path(..., description="Store identifier (use `default`)."),
        req: SearchMemoriesRequest = Body(..., description="Search parameters."),
    ) -> SearchMemoriesResponse:
        if store != "default":
            raise HTTPException(status_code=404, detail=f"Store '{store}' not found.")
        return search_memories(req)

    @app.post(
        "/stores/{store}:rebuild",
        operation_id=":RebuildStore",
        summary="Rebuild store index",
        description="Wipe Qdrant and history.db, then replay all raw turns chronologically.",
        response_model=RebuildStoreResponse,
        responses=error_responses,
    )
    def rebuild_store(
        store: str = Path(..., description="Store identifier (use `default`)."),
        req: RebuildStoreRequest = Body(
            ...,
            description="Rebuild request payload (empty object).",
        ),
    ) -> RebuildStoreResponse:
        _ = req
        if store != "default":
            raise HTTPException(status_code=404, detail=f"Store '{store}' not found.")
        res = _engine().rebuild()
        return RebuildStoreResponse(**res)

    def custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
            servers=app.servers,
            contact=app.contact,
        )
        # Remove FastAPI's auto-injected 422 HTTPValidationError responses so all errors
        # follow the AEP-193 ErrorResponse schema cleanly.
        for path_item in schema.get("paths", {}).values():
            for op in path_item.values():
                if isinstance(op, dict) and "responses" in op:
                    op["responses"].pop("422", None)
        schemas = schema.get("components", {}).get("schemas", {})
        schemas.pop("HTTPValidationError", None)
        schemas.pop("ValidationError", None)

        # Collapse Pydantic v2's `anyOf: [{type: T, ...}, {type: "null"}]` into
        # clean OpenAPI schemas so AEP linters and aepcli see scalar types directly.
        def _simplify_nullable(node: Any) -> None:
            if isinstance(node, dict):
                any_of = node.get("anyOf")
                if isinstance(any_of, list) and len(any_of) == 2:
                    non_null = [s for s in any_of if s != {"type": "null"}]
                    if len(non_null) == 1 and isinstance(non_null[0], dict):
                        node.pop("anyOf")
                        for k, v in non_null[0].items():
                            node.setdefault(k, v)
                for value in list(node.values()):
                    _simplify_nullable(value)
            elif isinstance(node, list):
                for item in node:
                    _simplify_nullable(item)

        _simplify_nullable(schema)
        app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = custom_openapi  # type: ignore[method-assign]
    return app
