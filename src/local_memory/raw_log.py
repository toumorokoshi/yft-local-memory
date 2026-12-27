from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_timestamp(ts: str | datetime | None) -> str:
    if ts is None:
        return utc_now_iso()
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone.utc).isoformat()
    parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


@dataclass(frozen=True)
class RawTurn:
    id: int
    user_id: str
    run_id: str
    role: str
    content: str
    timestamp: str
    ingested_at: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class RawLogStore:
    """SQLite (WAL) authoritative raw turn log."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS raw_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    ingested_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_raw_turns_pending
                ON raw_turns (user_id, run_id, timestamp, id)
                WHERE ingested_at IS NULL
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_raw_turns_chrono
                ON raw_turns (timestamp, id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_raw_turns_user_id
                ON raw_turns (user_id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_raw_turns_run_id
                ON raw_turns (run_id)
                """
            )

    def append_turn(
        self,
        *,
        user_id: str,
        run_id: str,
        role: str,
        content: str,
        timestamp: str | datetime | None = None,
    ) -> RawTurn:
        ts = normalize_timestamp(timestamp)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO raw_turns (user_id, run_id, role, content, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, run_id, role, content, ts),
            )
            turn_id = int(cur.lastrowid)
        return RawTurn(
            id=turn_id,
            user_id=user_id,
            run_id=run_id,
            role=role,
            content=content,
            timestamp=ts,
            ingested_at=None,
        )

    def pending_turns(
        self,
        *,
        user_id: str | None = None,
        run_id: str | None = None,
        limit: int | None = None,
    ) -> list[RawTurn]:
        clauses = ["ingested_at IS NULL"]
        params: list[object] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        sql = f"""
            SELECT id, user_id, run_id, role, content, timestamp, ingested_at
            FROM raw_turns
            WHERE {' AND '.join(clauses)}
            ORDER BY timestamp ASC, id ASC
        """
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [RawTurn(**dict(r)) for r in rows]

    def pending_count(self, *, user_id: str | None = None, run_id: str | None = None) -> int:
        clauses = ["ingested_at IS NULL"]
        params: list[object] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        sql = f"SELECT COUNT(*) FROM raw_turns WHERE {' AND '.join(clauses)}"
        with self._connect() as conn:
            return int(conn.execute(sql, params).fetchone()[0])

    def mark_ingested(self, turn_ids: Sequence[int]) -> None:
        if not turn_ids:
            return
        now = utc_now_iso()
        placeholders = ",".join("?" for _ in turn_ids)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE raw_turns SET ingested_at = ? WHERE id IN ({placeholders})",
                [now, *turn_ids],
            )

    def reset_ingestion_state(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("UPDATE raw_turns SET ingested_at = NULL")
            return cur.rowcount

    def get_turn(self, turn_id: int) -> RawTurn | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, user_id, run_id, role, content, timestamp, ingested_at
                FROM raw_turns
                WHERE id = ?
                """,
                (turn_id,),
            ).fetchone()
        return RawTurn(**dict(row)) if row is not None else None

    def list_turns(
        self,
        *,
        user_id: str | None = None,
        run_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[RawTurn], bool]:
        clauses: list[str] = []
        params: list[object] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, user_id, run_id, role, content, timestamp, ingested_at
            FROM raw_turns
            {where}
            ORDER BY timestamp ASC, id ASC
            LIMIT ? OFFSET ?
        """
        params.extend([limit + 1, offset])
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        has_more = len(rows) > limit
        return [RawTurn(**dict(r)) for r in rows[:limit]], has_more

    def iter_all_turns(self) -> list[RawTurn]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, run_id, role, content, timestamp, ingested_at
                FROM raw_turns
                ORDER BY timestamp ASC, id ASC
                """
            ).fetchall()
        return [RawTurn(**dict(r)) for r in rows]

    def export_jsonl(self, output_path: Path) -> int:
        turns = self.iter_all_turns()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for turn in turns:
                f.write(json.dumps(turn.to_dict(), ensure_ascii=False) + "\n")
        return len(turns)

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            total_turns = conn.execute("SELECT COUNT(*) FROM raw_turns").fetchone()[0]
            pending_turns = conn.execute(
                "SELECT COUNT(*) FROM raw_turns WHERE ingested_at IS NULL"
            ).fetchone()[0]
            users = conn.execute("SELECT COUNT(DISTINCT user_id) FROM raw_turns").fetchone()[0]
            runs = conn.execute("SELECT COUNT(DISTINCT run_id) FROM raw_turns").fetchone()[0]
        return {
            "total_turns": int(total_turns or 0),
            "pending_turns": int(pending_turns or 0),
            "users": int(users or 0),
            "runs": int(runs or 0),
        }
