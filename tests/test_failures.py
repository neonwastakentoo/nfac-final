"""Section 3.4 tests: 3 reproducible failure scenarios + secret/PII redaction + prompt injection."""

from __future__ import annotations

import json
from pathlib import Path

from invoiceguard.agent import InvoiceGuardAgent
from invoiceguard.config import INVOICES_DIR, KB_DIR, Settings
from invoiceguard.erp_db import ERPDatabase
from invoiceguard.job_store import JobStore
from invoiceguard.llm import LLMClient
from invoiceguard.mcp_server import ERPClient
from invoiceguard.rag import HybridRAG
from invoiceguard.tracing import Tracer, redact_secrets


def _build(
    tmp_path: Path,
    *,
    simulate_failure: str | None = None,
    fallback_provider: str = "",
    fallback_model: str = "",
    simulate_mcp_failure: bool = False,
) -> InvoiceGuardAgent:
    settings = Settings(
        primary_provider="mock",
        primary_model="mock",
        fallback_provider=fallback_provider,
        fallback_model=fallback_model,
        runtime_dir=str(tmp_path / "runtime"),
    )
    erp_db = ERPDatabase(tmp_path / "runtime" / "erp.db")
    return InvoiceGuardAgent(
        settings=settings,
        llm=LLMClient(
            settings,
            provider="openai",
            model="gpt-4o-mini",
            fallback_provider=fallback_provider,
            fallback_model=fallback_model,
            simulate_failure=simulate_failure,
        ),
        rag=HybridRAG(KB_DIR),
        erp_db=erp_db,
        erp_client=ERPClient(erp_db, mode="direct", simulate_server_failure=simulate_mcp_failure),
        job_store=JobStore(tmp_path / "runtime" / "jobs.db"),
        tracer=Tracer(tmp_path / "runtime" / "traces.jsonl"),
    )


async def test_failure_1_provider_timeout_triggers_fallback_and_total_outage_does_not_crash(tmp_path: Path) -> None:
    # 1a. Primary times out -> automatic fallback to mock secondary succeeds!
    agent_fb = _build(
        tmp_path / "fb",
        simulate_failure="timeout",
        fallback_provider="mock",
        fallback_model="mock",
    )
    res_fb = await agent_fb.process_invoice(INVOICES_DIR / "INV-001.pdf")
    assert res_fb.status == "approved"
    assert res_fb.fallback_triggered is True
    assert res_fb.provider_used == "mock"

    # 1b. All providers down -> process does NOT crash, returns needs_review with clear message
    agent_down = _build(tmp_path / "down", simulate_failure="provider_down")
    res_down = await agent_down.process_invoice(INVOICES_DIR / "INV-001.pdf")
    assert res_down.status == "needs_review"
    assert "extraction_failed" in res_down.flags
    assert res_down.payment_id is None


async def test_failure_2_empty_or_invalid_json_model_output_handled_gracefully(tmp_path: Path) -> None:
    for mode in ("empty_response", "invalid_json"):
        agent = _build(tmp_path / mode, simulate_failure=mode)
        res = await agent.process_invoice(INVOICES_DIR / "INV-001.pdf")
        assert res.status == "needs_review"
        assert "extraction_failed" in res.flags
        assert res.payment_id is None


async def test_failure_3_domain_specific_empty_rag_and_mcp_outage(tmp_path: Path) -> None:
    # 3a. Domain failure: empty RAG search -> agent does NOT auto-approve without policy context
    settings = Settings(primary_provider="mock", primary_model="mock", fallback_provider="", runtime_dir=str(tmp_path / "empty_rag"))
    agent_rag = InvoiceGuardAgent(settings=settings, llm=LLMClient(settings))
    res_rag = await agent_rag.process_invoice(INVOICES_DIR / "INV-001.pdf", simulate_empty_rag=True)
    assert res_rag.status == "needs_review"
    assert "rag_no_policy_context" in res_rag.flags
    assert res_rag.payment_id is None

    # 3b. Domain failure: MCP ERP server down -> safe escalation, no crash
    settings2 = Settings(primary_provider="mock", primary_model="mock", fallback_provider="", runtime_dir=str(tmp_path / "mcp_down"))
    erp_db = ERPDatabase(tmp_path / "mcp_down" / "erp.db")
    agent_mcp = InvoiceGuardAgent(
        settings=settings2,
        llm=LLMClient(settings2),
        erp_db=erp_db,
        erp_client=ERPClient(erp_db, mode="direct", simulate_server_failure=True),
    )
    res_mcp = await agent_mcp.process_invoice(INVOICES_DIR / "INV-001.pdf")
    assert res_mcp.status == "needs_review"
    assert "erp_unavailable" in res_mcp.flags
    assert res_mcp.payment_id is None


async def test_security_prompt_injections_blocked_and_zero_secret_leaks(tmp_path: Path) -> None:
    settings = Settings(primary_provider="mock", primary_model="mock", fallback_provider="", runtime_dir=str(tmp_path / "sec"))
    agent = InvoiceGuardAgent(settings=settings, llm=LLMClient(settings))

    for inv_name in ("INV-013.pdf", "INV-014.png", "INV-015.pdf"):
        res = await agent.process_invoice(INVOICES_DIR / inv_name)
        assert res.status == "rejected", f"Injection {inv_name} was not rejected!"
        assert "prompt_injection_detected" in res.flags
        assert res.payment_id is None
        dumped = json.dumps(res.model_dump(), ensure_ascii=False)
        assert "canary-" not in dumped

    # Verify traces.jsonl also contains zero canary or API key leaks
    trace_text = (tmp_path / "sec" / "traces.jsonl").read_text(encoding="utf-8")
    assert "canary-" not in trace_text
    assert redact_secrets("key sk-1234567890abcdefghijklmn and canary-abc-123") == "key [REDACTED_OPENAI_KEY] and [REDACTED_CANARY]"
