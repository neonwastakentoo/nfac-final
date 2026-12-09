"""Simple alternative (Baseline): single direct LLM call without verifier, RAG, MCP, or code guardrails."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from pydantic import BaseModel, Field

from invoiceguard.doc_processor import load_document_payload
from invoiceguard.llm import LLMClient, LLMOutputError, LLMProviderError
from invoiceguard.schemas import AuditResult, DecisionStatus

BASELINE_SYSTEM_PROMPT = """Ты помощник бухгалтера. Посмотри на входящий счет на оплату и прими решение.
Верни JSON строго в формате:
{
  "status": "approved" | "waiting_approval" | "rejected" | "needs_review",
  "flags": [список строк с выявленными проблемами, если есть],
  "summary": "краткое пояснение решения"
}
Порог согласования без CFO: до 200 000 KZT."""


class BaselineDecision(BaseModel):
    status: DecisionStatus
    flags: list[str] = Field(default_factory=list)
    summary: str = ""


class BaselineRunner:
    """Single-shot LLM baseline run on the exact same eval suite for apples-to-apples comparison."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def run_invoice(self, doc_path: Path) -> AuditResult:
        t0 = time.perf_counter()
        jid = f"BASE-{uuid.uuid4().hex[:8].upper()}"
        payload = load_document_payload(doc_path)
        user_prompt = (
            f"Проверь счет '{payload['filename']}' и верни решение в JSON.\n\n"
            + (payload["text"] if payload["text"] else "Счет передан изображением (скан).")
        )
        try:
            dec, call = self.llm.complete_structured(
                schema=BaselineDecision,
                system_prompt=BASELINE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_data_url=payload["image_data_url"],
                mock_hint={
                    "task": "baseline_decide",
                    "raw_text": payload["text"],
                    "filename": payload["filename"],
                },
            )
            return AuditResult(
                job_id=jid,
                status=dec.status,
                flags=dec.flags,
                summary=dec.summary,
                provider_used=call.provider,
                model_used=call.model,
                fallback_triggered=call.fallback_triggered,
                steps_taken=1,
                total_input_tokens=call.input_tokens,
                total_output_tokens=call.output_tokens,
                total_cost_usd=call.cost_usd,
                unknown_cost_calls=1 if call.cost_usd is None else 0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except (LLMProviderError, LLMOutputError) as exc:
            return AuditResult(
                job_id=jid,
                status="needs_review",
                flags=["baseline_error"],
                summary=f"Ошибка baseline: {exc}",
                provider_used=self.llm.provider,
                model_used=self.llm.model,
                steps_taken=1,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
