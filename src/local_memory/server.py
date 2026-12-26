from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from local_memory.config import MemorySettings
from local_memory.engine import LocalMemoryEngine


class LogTurnRequest(BaseModel):
    user_id: str
    run_id: str
    role: str = Field(pattern="^(user|assistant|system)$")
    content: str
    timestamp: str | None = None
    auto_flush: bool = True


class FlushRequest(BaseModel):
    user_id: str | None = None
    run_id: str | None = None


class SearchRequest(BaseModel):
    query: str
    user_id: str | None = None
    run_id: str | None = None
    top_k: int = 10
    threshold: float = 0.1
    explain: bool = False


def create_app(settings: MemorySettings | None = None) -> FastAPI:
    engine_holder: dict[str, LocalMemoryEngine] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        engine_holder["engine"] = LocalMemoryEngine(settings=settings)
        try:
            yield
        finally:
            engine_holder["engine"].close()

    app = FastAPI(title="local-memory", version="0.1.0", lifespan=lifespan)

    def _engine() -> LocalMemoryEngine:
        eng = engine_holder.get("engine")
        if eng is None:
            raise HTTPException(status_code=503, detail="Memory engine not initialized")
        return eng

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/status")
    def status() -> dict[str, Any]:
        return _engine().status()

    @app.post("/turns")
    def log_turn(req: LogTurnRequest) -> dict[str, Any]:
        return _engine().log_turn(
            user_id=req.user_id,
            run_id=req.run_id,
            role=req.role,
            content=req.content,
            timestamp=req.timestamp,
            auto_flush=req.auto_flush,
            async_flush=True,
        )

    @app.post("/flush")
    def flush(req: FlushRequest) -> dict[str, Any]:
        return _engine().flush(user_id=req.user_id, run_id=req.run_id)

    @app.post("/search")
    def search(req: SearchRequest) -> dict[str, Any]:
        return _engine().search(
            req.query,
            user_id=req.user_id,
            run_id=req.run_id,
            top_k=req.top_k,
            threshold=req.threshold,
            explain=req.explain,
        )

    @app.post("/rebuild")
    def rebuild() -> dict[str, Any]:
        return _engine().rebuild()

    return app
