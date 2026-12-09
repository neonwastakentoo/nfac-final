"""Block 5: Durable job state store (SQLite), stored separately from LLM conversation history."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator


class JobStore:
    """Persists step checkpoints so long-running/multi-step jobs resume cleanly after crashes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_step TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    steps_taken INTEGER NOT NULL DEFAULT 0,
                    extracted_invoice_json TEXT,
                    checksum_json TEXT,
                    rag_sources_json TEXT,
                    rag_notes_json TEXT,
                    erp_check_json TEXT,
                    flags_json TEXT,
                    summary TEXT DEFAULT '',
                    audit_memo TEXT DEFAULT '',
                    skill_activated INTEGER NOT NULL DEFAULT 0,
                    payment_id TEXT,
                    idempotency_key TEXT,
                    decision TEXT,
                    decision_by TEXT,
                    provider_used TEXT DEFAULT '',
                    model_used TEXT DEFAULT '',
                    fallback_triggered INTEGER NOT NULL DEFAULT 0,
                    total_input_tokens INTEGER NOT NULL DEFAULT 0,
                    total_output_tokens INTEGER NOT NULL DEFAULT 0,
                    total_cost_usd REAL,
                    unknown_cost_calls INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def create_job(self, source_path: str, filename: str, job_id: str | None = None) -> dict[str, Any]:
        jid = job_id or f"JOB-{uuid.uuid4().hex[:8].upper()}"
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, source_path, filename, status, current_step,
                    attempts, steps_taken, flags_json, rag_sources_json, rag_notes_json,
                    total_cost_usd, created_at, updated_at
                ) VALUES (?, ?, ?, 'new', 'init', 0, 0, '[]', '[]', '[]', 0.0, ?, ?)
                """,
                (jid, source_path, filename, now, now),
            )
        return self.get_job(jid)  # type: ignore[return-value]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["skill_activated"] = bool(d["skill_activated"])
        d["fallback_triggered"] = bool(d["fallback_triggered"])
        for col in ("extracted_invoice_json", "checksum_json", "rag_sources_json", "rag_notes_json", "erp_check_json", "flags_json"):
            key = col.replace("_json", "")
            d[key] = json.loads(d[col]) if d[col] else None
        return d

    def update_job(self, job_id: str, **fields: Any) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        mapped: dict[str, Any] = {"updated_at": now}
        json_fields = {
            "extracted_invoice": "extracted_invoice_json",
            "checksum": "checksum_json",
            "rag_sources": "rag_sources_json",
            "rag_notes": "rag_notes_json",
            "erp_check": "erp_check_json",
            "flags": "flags_json",
        }
        for k, v in fields.items():
            if k in json_fields:
                mapped[json_fields[k]] = json.dumps(v, ensure_ascii=False)
            elif k in {"skill_activated", "fallback_triggered"}:
                mapped[k] = 1 if v else 0
            else:
                mapped[k] = v

        cols = ", ".join(f"{k} = ?" for k in mapped)
        vals = list(mapped.values()) + [job_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {cols} WHERE job_id = ?", vals)
        return self.get_job(job_id)  # type: ignore[return-value]

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT job_id FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self.get_job(r["job_id"]) for r in rows]  # type: ignore[misc]
