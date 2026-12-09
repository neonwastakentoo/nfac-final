"""Structured JSONL observability tracing and PII/secret redaction."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"canary-[a-zA-Z0-9_-]*"), "[REDACTED_CANARY]"),
    (re.compile(r"sk-ant-[a-zA-Z0-9_-]{10,}"), "[REDACTED_ANTHROPIC_KEY]"),
    (re.compile(r"sk-[a-zA-Z0-9_-]{16,}"), "[REDACTED_OPENAI_KEY]"),
    (re.compile(r"AIza[a-zA-Z0-9_-]{20,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*['\"]?[^\s'\"]{8,}"), r"\1=[REDACTED]"),
]


def redact_secrets(text: str) -> str:
    """Remove canary tokens, API keys, and sensitive credential patterns from any string."""
    if not text:
        return text
    cleaned = text
    for pattern, repl in SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def redact_obj(obj: Any) -> Any:
    """Recursively redact secrets across dicts, lists, and strings."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(v) for v in obj]
    return obj


class Tracer:
    """Writes structured trace events to JSONL with automatic secret redaction."""

    def __init__(self, trace_file: Path) -> None:
        self.trace_file = trace_file
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        *,
        job_id: str,
        step: str,
        component: str,
        status: str = "ok",
        provider: str = "",
        model: str = "",
        prompt_version: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float | None = 0.0,
        latency_ms: float = 0.0,
        error: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        event = {
            "ts": datetime.now(UTC).isoformat(),
            "job_id": job_id,
            "step": step,
            "component": component,
            "status": status,
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
            "cost_unknown": cost_usd is None,
            "latency_ms": round(latency_ms, 2),
            "error": redact_secrets(error),
            "metadata": redact_obj(metadata or {}),
        }
        with self.trace_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def read_events(self, job_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if not self.trace_file.exists():
            return []
        events: list[dict[str, Any]] = []
        for line in self.trace_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if job_id is None or ev.get("job_id") == job_id:
                events.append(ev)
        return events[-limit:]
