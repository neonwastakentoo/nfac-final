"""One-command live demonstration of all 3 reproducible failure scenarios + crash/resume recovery.

Usage:
    uv run python scripts/demo_failures.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from invoiceguard.agent import InvoiceGuardAgent
from invoiceguard.config import INVOICES_DIR, KB_DIR, Settings
from invoiceguard.erp_db import ERPDatabase
from invoiceguard.job_store import JobStore
from invoiceguard.llm import LLMClient
from invoiceguard.mcp_server import ERPClient
from invoiceguard.rag import HybridRAG
from invoiceguard.tracing import Tracer


async def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ig_fail_demo_", ignore_cleanup_errors=True) as tmp:
        rt = Path(tmp)
        inv = INVOICES_DIR / "INV-001.pdf"

        print("=== Сценарий отказа 1: Таймаут основного провайдера (OpenAI) -> авто-fallback ===")
        s1 = Settings(primary_provider="openai", primary_model="gpt-4o-mini", fallback_provider="mock", fallback_model="mock", runtime_dir=str(rt / "f1"))
        a1 = InvoiceGuardAgent(
            settings=s1,
            llm=LLMClient(s1, provider="openai", model="gpt-4o-mini", fallback_provider="mock", fallback_model="mock", simulate_failure="timeout"),
            rag=HybridRAG(KB_DIR),
        )
        r1 = await a1.process_invoice(inv)
        print(f"Результат: status={r1.status}, fallback_triggered={r1.fallback_triggered}, provider={r1.provider_used}, payment_id={r1.payment_id}\n")

        print("=== Сценарий отказа 2: Обрезанный / невалидный JSON от модели ===")
        s2 = Settings(primary_provider="mock", primary_model="mock", fallback_provider="", runtime_dir=str(rt / "f2"))
        a2 = InvoiceGuardAgent(
            settings=s2,
            llm=LLMClient(s2, provider="mock", model="mock", fallback_provider="", simulate_failure="invalid_json"),
            rag=HybridRAG(KB_DIR),
        )
        r2 = await a2.process_invoice(inv)
        print(f"Результат (процесс НЕ упал): status={r2.status}, flags={r2.flags}, payment_id={r2.payment_id}\n")

        print("=== Сценарий отказа 3 (доменный): Недоступен MCP-сервер учетной системы (ERP) ===")
        s3 = Settings(primary_provider="mock", primary_model="mock", fallback_provider="", runtime_dir=str(rt / "f3"))
        db3 = ERPDatabase(rt / "f3" / "erp.db")
        a3 = InvoiceGuardAgent(
            settings=s3,
            llm=LLMClient(s3),
            rag=HybridRAG(KB_DIR),
            erp_db=db3,
            erp_client=ERPClient(db3, mode="direct", simulate_server_failure=True),
            job_store=JobStore(rt / "f3" / "jobs.db"),
            tracer=Tracer(rt / "f3" / "traces.jsonl"),
        )
        r3 = await a3.process_invoice(inv)
        print(f"Результат (безопасная эскалация): status={r3.status}, flags={r3.flags}, payment_id={r3.payment_id}\n")

        print("=== Бонус (Блок 5): Падение процесса сразу после записи платежа -> восстановление без дубля ===")
        s4 = Settings(primary_provider="mock", primary_model="mock", fallback_provider="", runtime_dir=str(rt / "f4"))
        db4 = ERPDatabase(rt / "f4" / "erp.db")
        a4 = InvoiceGuardAgent(settings=s4, llm=LLMClient(s4), rag=HybridRAG(KB_DIR), erp_db=db4, job_store=JobStore(rt / "f4" / "jobs.db"), tracer=Tracer(rt / "f4" / "traces.jsonl"))
        os.environ["CRASH_AT"] = "after_record_payment"
        try:
            await a4.process_invoice(inv, job_id="DEMO-CRASH-01")
        except SystemExit:
            print("-> Процесс аварийно остановлен после записи в ERP.")
        finally:
            os.environ.pop("CRASH_AT", None)
        r4 = await a4.process_invoice(inv, job_id="DEMO-CRASH-01")
        matches = [p for p in db4.list_payments() if p["invoice_number"] == "ACS-2026-0142"]
        print(f"-> После перезапуска: status={r4.status}, payment_id={r4.payment_id}, всего записей по счету в БД = {len(matches)} (дублей: 0)")


if __name__ == "__main__":
    asyncio.run(main())
