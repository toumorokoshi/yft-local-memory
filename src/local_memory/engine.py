from __future__ import annotations

import json
import logging
import resource
import shutil
import sqlite3
import sys
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from mem0 import Memory
from mem0.utils.entity_extraction import extract_entities

from local_memory.config import MemorySettings
from local_memory.raw_log import RawLogStore, RawTurn

logger = logging.getLogger(__name__)


def assert_nlp_enabled() -> list[tuple[str, str]]:
    """Fail fast if spaCy / en_core_web_sm is missing so Mem0 never degrades to semantic-only."""
    probe = "Alice works at OpenAI on Project Apollo in San Francisco."
    entities = extract_entities(probe)
    if not entities:
        raise RuntimeError(
            "Mem0 spaCy entity extraction returned no entities. "
            'Ensure `mem0ai[nlp]` and the spaCy model (`en_core_web_sm`) are installed.'
        )
    return entities


def get_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return round(usage / (1024 * 1024), 2)
    return round(usage / 1024, 2)


def _read_qdrant_collection_counts_from_disk(qdrant_path: Path) -> dict[str, int]:
    """Read embedded Qdrant collection point counts without loading vectors into RAM.

    Embedded QdrantLocal stores collection metadata in ``meta.json`` and points in
    ``collection/<name>/storage.sqlite`` (table ``points``). Opening QdrantLocal via
    ``QdrantClient(path=...)`` unpickles every point and vector from SQLite into memory,
    so reading ``COUNT(*)`` directly from SQLite in read-only mode avoids full-index
    deserialization, Ollama startup probes, and Qdrant lock contention.
    """
    meta_path = qdrant_path / "meta.json"
    if not meta_path.is_file():
        return {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.debug("Could not read Qdrant metadata at %s", meta_path, exc_info=True)
        return {}

    raw_collections = meta.get("collections")
    if not isinstance(raw_collections, dict):
        return {}

    collections: dict[str, int] = {}
    for col_name in raw_collections:
        db_path = qdrant_path / "collection" / str(col_name) / "storage.sqlite"
        if not db_path.is_file():
            collections[str(col_name)] = 0
            continue
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=1.0)
            row = conn.execute("SELECT COUNT(*) FROM points").fetchone()
            collections[str(col_name)] = int(row[0] or 0) if row is not None else 0
        except sqlite3.Error:
            logger.debug("Could not count points for Qdrant collection %s", col_name, exc_info=True)
            collections[str(col_name)] = 0
        finally:
            if conn is not None:
                conn.close()
    return collections


class LocalMemoryEngine:
    """In-process Mem0 OSS v3 engine with SQLite raw log + async batch flushing."""

    def __init__(
        self,
        settings: MemorySettings | None = None,
        *,
        verify_nlp: bool = True,
    ) -> None:
        self.settings = settings or MemorySettings()
        self.settings.ensure_dirs()
        self._nlp_active: bool | None = None
        if verify_nlp:
            self._nlp_active = bool(assert_nlp_enabled())

        self.raw_log = RawLogStore(self.settings.raw_log_path)
        self._lock = threading.RLock()
        self._memory: Memory | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mem0-flush")
        self._inflight: list[Future] = []

    def _get_memory(self) -> Memory:
        with self._lock:
            if self._memory is None:
                self._memory = Memory.from_config(self.settings.to_mem0_config())
            return self._memory

    def _close_memory(self) -> None:
        with self._lock:
            if self._memory is not None:
                for attr in ("vector_store", "_telemetry_vector_store"):
                    store = getattr(self._memory, attr, None)
                    client = getattr(store, "client", None)
                    if client is not None and hasattr(client, "close"):
                        try:
                            client.close()
                        except Exception:
                            logger.debug("Ignoring error while closing Qdrant client", exc_info=True)
                self._memory = None

    def close(self) -> None:
        self.wait_for_background_flushes()
        self._executor.shutdown(wait=True)
        self._close_memory()

    def wait_for_background_flushes(self) -> None:
        futures = list(self._inflight)
        self._inflight.clear()
        for fut in futures:
            fut.result()

    def log_turn(
        self,
        *,
        user_id: str,
        run_id: str,
        role: str,
        content: str,
        timestamp: str | datetime | None = None,
        auto_flush: bool = True,
        async_flush: bool = True,
    ) -> dict[str, Any]:
        turn = self.raw_log.append_turn(
            user_id=user_id,
            run_id=run_id,
            role=role,
            content=content,
            timestamp=timestamp,
        )
        pending = self.raw_log.pending_count(user_id=user_id, run_id=run_id)
        flush_scheduled = False
        flush_result: dict[str, Any] | None = None

        if auto_flush and pending >= self.settings.batch_size:
            if async_flush:
                fut = self._executor.submit(self.flush, user_id=user_id, run_id=run_id)
                self._inflight = [f for f in self._inflight if not f.done()]
                self._inflight.append(fut)
                flush_scheduled = True
            else:
                flush_result = self.flush(user_id=user_id, run_id=run_id)

        return {
            "turn": turn.to_dict(),
            "pending_in_run": pending,
            "flush_scheduled": flush_scheduled,
            "flush_result": flush_result,
        }

    @staticmethod
    def _format_batch_messages(batch: list[RawTurn]) -> list[dict[str, str]]:
        # Prefix each turn with its original UTC timestamp so the extraction LLM
        # preserves temporal anchors even during offline replays.
        return [
            {
                "role": turn.role,
                "content": f"[{turn.timestamp}] {turn.content}",
            }
            for turn in batch
        ]

    def flush(
        self,
        *,
        user_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        turns = self.raw_log.pending_turns(user_id=user_id, run_id=run_id)
        if not turns:
            return {"flushed_turns": 0, "batches": 0, "memories_added": 0}

        grouped: OrderedDict[tuple[str, str], list[RawTurn]] = OrderedDict()
        for t in turns:
            grouped.setdefault((t.user_id, t.run_id), []).append(t)

        total_turns = 0
        total_batches = 0
        total_added = 0
        batch_size = max(1, self.settings.batch_size)

        with self._lock:
            memory = self._get_memory()
            for (u_id, r_id), group_turns in grouped.items():
                for i in range(0, len(group_turns), batch_size):
                    batch = group_turns[i : i + batch_size]
                    messages = self._format_batch_messages(batch)
                    metadata = {
                        "session_start": batch[0].timestamp,
                        "session_end": batch[-1].timestamp,
                        "turn_ids": [t.id for t in batch],
                        "turn_timestamps": [t.timestamp for t in batch],
                    }
                    result = memory.add(
                        messages,
                        user_id=u_id,
                        run_id=r_id,
                        metadata=metadata,
                    )
                    self.raw_log.mark_ingested([t.id for t in batch])
                    total_turns += len(batch)
                    total_batches += 1
                    if isinstance(result, dict):
                        total_added += len(result.get("results", []))

        return {
            "flushed_turns": total_turns,
            "batches": total_batches,
            "memories_added": total_added,
        }

    def search(
        self,
        query: str,
        *,
        user_id: str | None = None,
        run_id: str | None = None,
        top_k: int = 10,
        threshold: float = 0.1,
        explain: bool = False,
    ) -> dict[str, Any]:
        query_trimmed = query.strip()
        if not query_trimmed:
            raise ValueError("query must be a non-empty string")

        filters: dict[str, Any] = {}
        if user_id:
            filters["user_id"] = user_id
        if run_id:
            filters["run_id"] = run_id

        with self._lock:
            memory = self._get_memory()
            if filters:
                return memory.search(
                    query_trimmed,
                    top_k=top_k,
                    filters=filters,
                    threshold=threshold,
                    explain=explain,
                )
            if hasattr(memory, "_search_vector_store"):
                results = memory._search_vector_store(
                    query_trimmed,
                    {},
                    top_k,
                    threshold,
                    explain=explain,
                )
                return {"results": results}
            return memory.search(
                query_trimmed,
                top_k=top_k,
                filters=None,
                threshold=threshold,
                explain=explain,
            )

    def get_turn(self, turn_id: int) -> RawTurn | None:
        return self.raw_log.get_turn(turn_id)

    def list_turns(
        self,
        *,
        user_id: str | None = None,
        run_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[RawTurn], bool]:
        return self.raw_log.list_turns(
            user_id=user_id,
            run_id=run_id,
            limit=limit,
            offset=offset,
        )

    def list_memories(
        self,
        *,
        user_id: str | None = None,
        run_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        filters: dict[str, Any] = {}
        if user_id is not None:
            filters["user_id"] = user_id
        if run_id is not None:
            filters["run_id"] = run_id
        with self._lock:
            memory = self._get_memory()
            if filters:
                raw = memory.get_all(filters=filters, top_k=limit)
            elif hasattr(memory, "_get_all_from_vector_store"):
                fetch_limit = max(limit * 4, 60)
                raw = memory._get_all_from_vector_store({}, fetch_limit, False, limit)
            else:
                raw = memory.get_all(filters=None, top_k=limit)
        if isinstance(raw, dict):
            return list(raw.get("results", []))
        if isinstance(raw, list):
            return list(raw)
        return []

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        with self._lock:
            memory = self._get_memory()
            return memory.get(memory_id)

    def delete_memory(self, memory_id: str) -> None:
        with self._lock:
            memory = self._get_memory()
            memory.delete(memory_id)

    def rebuild(self) -> dict[str, Any]:
        """Wipe derived Qdrant + history.db stores and replay raw_turns.db chronologically."""
        self.wait_for_background_flushes()
        with self._lock:
            self._close_memory()

            if self.settings.qdrant_path.exists():
                shutil.rmtree(self.settings.qdrant_path)
            if self.settings.history_db_path.exists():
                self.settings.history_db_path.unlink()
            self.settings.ensure_dirs()

            reset_count = self.raw_log.reset_ingestion_state()
            flush_summary = self.flush()

        return {
            "reset_turns": reset_count,
            **flush_summary,
        }

    def _qdrant_collection_counts(self) -> dict[str, int]:
        # Avoid lazy-initializing Mem0/Qdrant (which deserializes the full embedded index
        # and contacts Ollama) or blocking behind an in-flight flush/rebuild holding _lock.
        if self._memory is not None and self._lock.acquire(blocking=False):
            try:
                memory = self._memory
                if memory is not None:
                    client = getattr(memory.vector_store, "client", None)
                    if client is not None:
                        collections: dict[str, int] = {}
                        for col in client.get_collections().collections:
                            info = client.get_collection(col.name)
                            collections[col.name] = int(info.points_count or 0)
                        return collections
            finally:
                self._lock.release()
        return _read_qdrant_collection_counts_from_disk(self.settings.qdrant_path)

    def status(self) -> dict[str, Any]:
        if self._nlp_active is None:
            self._nlp_active = bool(assert_nlp_enabled())
        collections = self._qdrant_collection_counts()

        return {
            "data_dir": str(self.settings.data_dir),
            "llm_model": self.settings.llm_model,
            "embed_model": self.settings.embed_model,
            "embed_dims": self.settings.embed_dims,
            "batch_size": self.settings.batch_size,
            "nlp_active": self._nlp_active,
            "raw_log": self.raw_log.stats(),
            "qdrant_collections": collections,
            "rss_mb": get_rss_mb(),
        }
