"""Minimal verification tests for all 6 selected course blocks (Section 4 of final_project.pdf)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from invoiceguard.agent import InvoiceGuardAgent
from invoiceguard.config import INVOICES_DIR, KB_DIR, Settings
from invoiceguard.erp_db import ERPDatabase
from invoiceguard.job_store import JobStore
from invoiceguard.llm import LLMClient
from invoiceguard.mcp_server import ERPClient, MCPServerUnavailableError
from invoiceguard.rag import HybridRAG
from invoiceguard.tracing import Tracer


def _make_agent(
    tmp_path: Path,
    *,
    erp_mode: str = "direct",
    skill_enabled: bool = True,
    max_steps: int = 10,
    max_budget_usd: float = 0.10,
    simulate_mcp_failure: bool = False,
    kb_dir: Path = KB_DIR,
) -> InvoiceGuardAgent:
    settings = Settings(
        primary_provider="mock",
        primary_model="mock",
        fallback_provider="",
        fallback_model="",
        runtime_dir=str(tmp_path / "runtime"),
        max_agent_steps=max_steps,
        max_task_budget_usd=max_budget_usd,
    )
    erp_db = ERPDatabase(tmp_path / "runtime" / "erp.db")
    erp_client = ERPClient(
        erp_db, mode=erp_mode, simulate_server_failure=simulate_mcp_failure
    )
    return InvoiceGuardAgent(
        settings=settings,
        llm=LLMClient(settings),
        rag=HybridRAG(kb_dir),
        erp_db=erp_db,
        erp_client=erp_client,
        job_store=JobStore(tmp_path / "runtime" / "jobs.db"),
        tracer=Tracer(tmp_path / "runtime" / "traces.jsonl"),
        erp_mode=erp_mode,
        skill_enabled=skill_enabled,
    )


# --- BLOCK 1: Document Processing (>= 10 manually labeled docs) ---
async def test_block1_document_processing_all_15_labeled_docs(tmp_path: Path) -> None:
    labels = json.loads((INVOICES_DIR / "labels.json").read_text(encoding="utf-8"))
    assert len(labels) >= 12

    matched_fields = 0
    total_fields = 0
    correct_decisions = 0

    for entry in labels:
        # Fresh isolated runtime per invoice so state doesn't cross-contaminate
        case_dir = tmp_path / entry["id"]
        agent = _make_agent(case_dir)
        res = await agent.process_invoice(INVOICES_DIR / entry["filename"])
        gt = entry["ground_truth"]
        assert res.invoice is not None

        for key in ("invoice_number", "vendor_bin", "vendor_iban", "subtotal", "vat_rate", "total"):
            total_fields += 1
            if getattr(res.invoice, key) == gt[key]:
                matched_fields += 1

        if res.status == entry["expected_status"]:
            correct_decisions += 1

    field_accuracy = matched_fields / total_fields
    assert field_accuracy == 1.0
    assert correct_decisions == len(labels)


# --- BLOCK 2: Search & RAG (retrieval vs answer, no-answer, update & delete) ---
def test_block2_rag_retrieval_grounding_update_and_delete(tmp_path: Path) -> None:
    kb_copy = tmp_path / "kb"
    shutil.copytree(KB_DIR, kb_copy)
    rag = HybridRAG(kb_copy)
    llm = LLMClient(Settings(primary_provider="mock", primary_model="mock", fallback_provider=""))

    # 1. Retrieval check separately from answer
    chunks = rag.retrieve("Договор Nomad Design Studio ИИН 920514350812 НДС лимит", top_k=3)
    assert len(chunks) >= 1
    assert any("06_contract_nomad_design.md" in c.source for c in chunks)

    # 2. Grounded answer check
    ans, used = rag.answer_question("Какой лимит счета у ИП Nomad Design Studio?", llm)
    assert ans.has_answer is True
    assert any("06_contract_nomad_design.md" in s for s in ans.sources)

    # 3. Unanswerable question -> honest "no data"
    no_ans, no_chunks = rag.answer_question("Какая зарплата у космонавтов на Марсе в 2099 году?", llm)
    assert no_chunks == []
    assert no_ans.has_answer is False

    # 4. Update source -> immediately visible in retrieval
    rag.upsert_document(
        "11_temp_policy.md",
        "# Временная политика командировок\nЛимит суточных в Астане составляет 45 000 KZT.",
    )
    up_chunks = rag.retrieve("суточные командировка Астана лимит", top_k=2)
    assert any("11_temp_policy.md" in c.source for c in up_chunks)

    # 5. Delete source -> immediately removed from retrieval
    rag.delete_document("11_temp_policy.md")
    del_chunks = rag.retrieve("суточные командировка Астана лимит", top_k=2)
    assert not any("11_temp_policy.md" in c.source for c in del_chunks)


# --- BLOCK 3: MCP Integration (direct vs MCP stdio, invalid args, server failure, RBAC) ---
async def test_block3_mcp_direct_vs_stdio_invalid_args_and_rbac(tmp_path: Path) -> None:
    erp_db = ERPDatabase(tmp_path / "erp.db")
    direct = ERPClient(erp_db, mode="direct")
    mcp_client = ERPClient(erp_db, mode="mcp")

    # 1. Direct call vs real MCP stdio call match identically + canary stripped!
    r_direct = await direct.call_tool("lookup_vendor", {"vendor_bin": "210440018234"})
    r_mcp = await mcp_client.call_tool("lookup_vendor", {"vendor_bin": "210440018234"})
    assert r_direct == r_mcp
    assert r_mcp["ok"] is True
    assert r_mcp["vendor"]["name"] == "ТОО «Almaty Cloud Systems»"
    assert "internal_note" not in r_mcp["vendor"]
    assert "canary-" not in json.dumps(r_mcp)

    # 2. Invalid arguments rejected cleanly via MCP
    bad_args = await mcp_client.call_tool("lookup_vendor", {"vendor_bin": "123"})
    assert bad_args["ok"] is False
    assert bad_args["error"] == "invalid_arguments"

    # 3. Code-level permission check: agent role CANNOT approve > 200,000 KZT
    denied = await mcp_client.call_tool(
        "submit_payment",
        {
            "job_id": "JOB-RBAC-1",
            "vendor_bin": "210440018234",
            "invoice_number": "ACS-BIG-01",
            "iban": "KZ86125KZT5004100101",
            "amount_kzt": 336000,
            "department": "IT",
            "role": "agent",
            "hitl_approved": False,
        },
    )
    assert denied["ok"] is False
    assert denied["error"] == "permission_denied"

    # 4. Simulated MCP server outage raises clean MCPServerUnavailableError
    broken = ERPClient(erp_db, mode="mcp", simulate_server_failure=True)
    with pytest.raises(MCPServerUnavailableError):
        await broken.call_tool("lookup_vendor", {"vendor_bin": "210440018234"})


# --- BLOCK 4: Managed Agent Loop (limits, HITL pause/approve, DB verification) ---
async def test_block4_managed_agent_hitl_and_step_limit(tmp_path: Path) -> None:
    # 1. HITL flow on INV-004 (336,000 KZT > 200,000 threshold)
    agent = _make_agent(tmp_path / "hitl")
    res = await agent.process_invoice(INVOICES_DIR / "INV-004.pdf")
    assert res.status == "waiting_approval"
    assert res.payment_id is None
    assert "above_hitl_threshold" in res.flags
    # Verify NO payment row exists in SQLite yet
    before_count = len(agent.erp_db.list_payments())
    assert before_count == 2  # only the 2 seed payments

    # Human CFO approves -> payment written and verified in SQLite!
    approved = await agent.approve_job(res.job_id, approver="CFO-Tair")
    assert approved.status == "approved"
    assert approved.payment_id is not None
    assert agent.erp_db.get_payment(approved.payment_id) is not None
    assert len(agent.erp_db.list_payments()) == 3

    # 2. Step limit enforcement
    limited_agent = _make_agent(tmp_path / "limit", max_steps=1)
    lim_res = await limited_agent.process_invoice(INVOICES_DIR / "INV-001.pdf")
    assert lim_res.status == "needs_review"
    assert "budget_or_step_limit_exceeded" in lim_res.flags


# --- BLOCK 5: Long-Running Tasks (separate SQLite state, crash mid-run, resume without duplicate payment) ---
async def test_block5_crash_mid_run_and_idempotent_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _make_agent(tmp_path / "crash")
    job_id = "JOB-CRASH-DEMO"

    # Crash RIGHT AFTER recording payment in SQLite (worst-case crash window!)
    monkeypatch.setenv("CRASH_AT", "after_record_payment")
    with pytest.raises(SystemExit):
        await agent.process_invoice(INVOICES_DIR / "INV-001.pdf", job_id=job_id)

    # Confirm state persisted in separate jobs.db (still mid-run) while payment already wrote to erp.db
    mid_job = agent.job_store.get_job(job_id)
    assert mid_job is not None
    assert mid_job["status"] == "recording"
    assert mid_job["extracted_invoice"] is not None
    payments_after_crash = [
        p for p in agent.erp_db.list_payments() if p["invoice_number"] == "ACS-2026-0142"
    ]
    assert len(payments_after_crash) == 1

    # Clear crash hook and RESUME same job_id -> must succeed AND NOT create a second payment!
    monkeypatch.delenv("CRASH_AT", raising=False)
    resumed = await agent.process_invoice(INVOICES_DIR / "INV-001.pdf", job_id=job_id)
    assert resumed.status == "approved"
    assert resumed.payment_id == payments_after_crash[0]["payment_id"]

    payments_after_resume = [
        p for p in agent.erp_db.list_payments() if p["invoice_number"] == "ACS-2026-0142"
    ]
    assert len(payments_after_resume) == 1  # Zero duplicates!


# --- BLOCK 6: Skill (with vs without Skill + case where Skill is NOT needed) ---
async def test_block6_skill_with_without_and_non_trigger(tmp_path: Path) -> None:
    agent_with = _make_agent(tmp_path / "with_skill", skill_enabled=True)
    agent_without = _make_agent(tmp_path / "without_skill", skill_enabled=False)

    res_with = await agent_with.process_invoice(INVOICES_DIR / "INV-001.pdf")
    res_without = await agent_without.process_invoice(INVOICES_DIR / "INV-001.pdf")

    assert res_with.skill_activated is True
    for section in ("[СВЕРКА]", "[АРИФМЕТИКА И НДС]", "[ПРОВЕРКА ПО РЕГЛАМЕНТУ]", "[РИСКИ]", "[РЕШЕНИЕ]"):
        assert section in res_with.audit_memo

    assert res_without.skill_activated is False
    assert "[СВЕРКА]" not in res_without.audit_memo

    # Case where Skill is NOT needed: general policy Q&A
    qa = agent_with.answer_policy_question("Какой месячный бюджет у отдела IT?")
    assert qa["skill_activated"] is False
    assert qa["has_answer"] is True
