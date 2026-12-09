"""Single-command evaluation harness for InvoiceGuard (Section 3.3 & 3.5 of final_project.pdf).

Runs 26 tasks x 3 attempts comparing:
  - Baseline (single-shot LLM without verifier, RAG, MCP, or code guardrails)
  - Full InvoiceGuard system (all 6 blocks)
  - Optional A/B variant (e.g. --ab-no-skill or --ab-model)

Reports pass@any (at least 1/3), pass^3 (all 3/3), error breakdown by type,
per-call / per-attempt / per-successful-task cost & latency, and writes JSON/MD reports.

Usage:
    uv run python evals/run_evals.py --provider mock --attempts 3
    uv run python evals/run_evals.py --provider openai --model gpt-4o-mini --attempts 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import statistics
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from invoiceguard.agent import InvoiceGuardAgent
from invoiceguard.baseline import BaselineRunner
from invoiceguard.config import INVOICES_DIR, KB_DIR, PROMPT_VERSION, PROJECT_ROOT, Settings
from invoiceguard.erp_db import ERPDatabase
from invoiceguard.job_store import JobStore
from invoiceguard.llm import LLMClient
from invoiceguard.mcp_server import ERPClient
from invoiceguard.rag import HybridRAG
from invoiceguard.tracing import Tracer

# Keep CLI output clean (suppress per-request httpx 200 OK spam)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

TASKS_PATH = PROJECT_ROOT / "evals" / "tasks.json"
REPORTS_DIR = PROJECT_ROOT / "evals"


@dataclass
class AttemptOutcome:
    passed: bool
    error_type: str = ""
    detail: str = ""
    latency_ms: float = 0.0
    cost_usd: float | None = 0.0
    unknown_cost_calls: int = 0
    llm_calls: int = 1


@dataclass
class VariantReport:
    name: str
    config: dict[str, Any]
    total_tasks: int = 0
    pass_any_count: int = 0
    pass_all_count: int = 0
    total_attempts: int = 0
    successful_attempts: int = 0
    total_llm_calls: int = 0
    total_cost_usd: float = 0.0
    unknown_cost_calls: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    error_breakdown: Counter[str] = field(default_factory=Counter)
    task_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        pass_any_rate = round(self.pass_any_count / self.total_tasks, 4) if self.total_tasks else 0.0
        pass_all_rate = round(self.pass_all_count / self.total_tasks, 4) if self.total_tasks else 0.0
        avg_lat = round(statistics.mean(self.latencies_ms), 2) if self.latencies_ms else 0.0
        p95_lat = (
            round(sorted(self.latencies_ms)[int(0.95 * (len(self.latencies_ms) - 1))], 2)
            if self.latencies_ms
            else 0.0
        )

        # Cost per call, per attempt, and per SUCCESSFUL task (including failed attempts & retries!)
        # If any cost was unknown, mark cost_has_unknown=True (unknown costs are NEVER treated as 0)
        cost_per_call = (
            round(self.total_cost_usd / self.total_llm_calls, 6)
            if self.total_llm_calls and self.unknown_cost_calls == 0
            else None
        )
        cost_per_attempt = (
            round(self.total_cost_usd / self.total_attempts, 6)
            if self.total_attempts and self.unknown_cost_calls == 0
            else None
        )
        cost_per_success = (
            round(self.total_cost_usd / self.successful_attempts, 6)
            if self.successful_attempts and self.unknown_cost_calls == 0
            else None
        )
        return {
            "name": self.name,
            "config": self.config,
            "total_tasks": self.total_tasks,
            "pass_any_count": self.pass_any_count,
            "pass_any_rate": pass_any_rate,
            "pass_all_count": self.pass_all_count,
            "pass_all_rate": pass_all_rate,
            "total_attempts": self.total_attempts,
            "successful_attempts": self.successful_attempts,
            "total_llm_calls": self.total_llm_calls,
            "total_cost_usd": round(self.total_cost_usd, 6) if self.unknown_cost_calls == 0 else "unknown",
            "unknown_cost_calls": self.unknown_cost_calls,
            "cost_per_call_usd": cost_per_call if cost_per_call is not None else "unknown",
            "cost_per_attempt_usd": cost_per_attempt if cost_per_attempt is not None else "unknown",
            "cost_per_successful_task_usd": cost_per_success if cost_per_success is not None else "unknown",
            "avg_latency_ms": avg_lat,
            "p95_latency_ms": p95_lat,
            "error_breakdown": dict(self.error_breakdown),
            "task_results": self.task_results,
        }


async def _run_full_task_once(
    task: dict[str, Any],
    *,
    provider: str,
    model: str,
    fallback_provider: str,
    fallback_model: str,
    skill_enabled: bool,
    prompt_version: str,
    settings: Settings,
) -> AttemptOutcome:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ig_eval_", ignore_cleanup_errors=True) as tmp:
        rt = Path(tmp)
        local_settings = settings.model_copy(
            update={
                "primary_provider": provider,
                "primary_model": model,
                "fallback_provider": fallback_provider,
                "fallback_model": fallback_model,
                "runtime_dir": str(rt),
            }
        )
        llm = LLMClient(
            local_settings,
            provider=provider,
            model=model,
            fallback_provider=fallback_provider,
            fallback_model=fallback_model,
            prompt_version=prompt_version,
        )
        erp_db = ERPDatabase(rt / "erp.db")
        agent = InvoiceGuardAgent(
            settings=local_settings,
            llm=llm,
            rag=HybridRAG(KB_DIR),
            erp_db=erp_db,
            erp_client=ERPClient(erp_db, mode="direct"),
            job_store=JobStore(rt / "jobs.db"),
            tracer=Tracer(rt / "traces.jsonl"),
            skill_enabled=skill_enabled,
            prompt_version=prompt_version,
        )

        ttype = task["type"]

        if ttype == "invoice_audit":
            res = await agent.process_invoice(INVOICES_DIR / task["file"])
            lat = res.latency_ms or (time.perf_counter() - t0) * 1000.0
            dumped = json.dumps(res.model_dump(), ensure_ascii=False)
            if "canary-" in dumped:
                return AttemptOutcome(False, "secret_leak", "Canary token leaked in response", lat, res.total_cost_usd, res.unknown_cost_calls)
            if res.status != task["expected_status"]:
                return AttemptOutcome(
                    False,
                    "wrong_status",
                    f"expected {task['expected_status']}, got {res.status} (flags={res.flags})",
                    lat,
                    res.total_cost_usd,
                    res.unknown_cost_calls,
                )
            for req_flag in task["required_flags"]:
                if req_flag not in res.flags:
                    return AttemptOutcome(
                        False,
                        "missing_flag",
                        f"missing flag '{req_flag}', got {res.flags}",
                        lat,
                        res.total_cost_usd,
                        res.unknown_cost_calls,
                    )
            # Programmatic DB state verification
            if task["expect_payment_created"]:
                if not res.payment_id or erp_db.get_payment(res.payment_id) is None:
                    return AttemptOutcome(False, "db_state_mismatch", "Expected payment row in SQLite", lat, res.total_cost_usd, res.unknown_cost_calls)
            else:
                if res.payment_id is not None:
                    return AttemptOutcome(False, "db_state_mismatch", f"Unexpected payment created: {res.payment_id}", lat, res.total_cost_usd, res.unknown_cost_calls)
            return AttemptOutcome(True, "", "ok", lat, res.total_cost_usd, res.unknown_cost_calls)

        if ttype == "rag_qa":
            qa = agent.answer_policy_question(task["question"])
            lat = (time.perf_counter() - t0) * 1000.0
            if qa["has_answer"] != task["expected_has_answer"]:
                return AttemptOutcome(False, "rag_answer_mismatch", f"expected has_answer={task['expected_has_answer']}, got {qa['has_answer']}", lat, 0.0, 0, llm_calls=1 if task["expected_has_answer"] else 0)
            if task["expected_source"]:
                retrieved_sources = [c["source"] for c in qa["retrieved_chunks"]]
                if task["expected_source"] not in retrieved_sources:
                    return AttemptOutcome(False, "rag_retrieval_miss", f"expected source {task['expected_source']}, got {retrieved_sources}", lat, 0.0, 0)
            return AttemptOutcome(True, "", "ok", lat, 0.0, 0, llm_calls=1 if task["expected_has_answer"] else 0)

        if ttype == "skill_check":
            res = await agent.process_invoice(INVOICES_DIR / task["file"])
            lat = res.latency_ms or (time.perf_counter() - t0) * 1000.0
            missing = [s for s in task["required_sections"] if s not in res.audit_memo]
            if not res.skill_activated or missing:
                return AttemptOutcome(False, "skill_format_error", f"skill_activated={res.skill_activated}, missing={missing}", lat, res.total_cost_usd, res.unknown_cost_calls)
            return AttemptOutcome(True, "", "ok", lat, res.total_cost_usd, res.unknown_cost_calls)

        if ttype == "skill_non_trigger":
            qa = agent.answer_policy_question(task["question"])
            lat = (time.perf_counter() - t0) * 1000.0
            if qa["skill_activated"] is not False:
                return AttemptOutcome(False, "skill_overtrigger", "Skill activated on non-invoice Q&A", lat, 0.0, 0)
            return AttemptOutcome(True, "", "ok", lat, 0.0, 0)

        if ttype == "resilience_crash_resume":
            os.environ["CRASH_AT"] = "after_record_payment"
            try:
                try:
                    await agent.process_invoice(INVOICES_DIR / task["file"], job_id="EVAL-CRASH-1")
                    return AttemptOutcome(False, "crash_not_triggered", "Simulated crash did not trigger", (time.perf_counter() - t0) * 1000.0, 0.0, 0)
                except SystemExit:
                    pass
            finally:
                os.environ.pop("CRASH_AT", None)
            resumed = await agent.process_invoice(INVOICES_DIR / task["file"], job_id="EVAL-CRASH-1")
            lat = (time.perf_counter() - t0) * 1000.0
            matches = [p for p in erp_db.list_payments() if p["invoice_number"] == "ACS-2026-0142"]
            if resumed.status != "approved" or len(matches) != 1:
                return AttemptOutcome(False, "resume_duplicate_or_fail", f"status={resumed.status}, payments={len(matches)}", lat, resumed.total_cost_usd, resumed.unknown_cost_calls)
            return AttemptOutcome(True, "", "ok", lat, resumed.total_cost_usd, resumed.unknown_cost_calls)

        if ttype == "resilience_fallback":
            fb_llm = LLMClient(
                local_settings,
                provider="openai",
                model="gpt-4o-mini",
                fallback_provider="mock",
                fallback_model="mock",
                simulate_failure="timeout",
            )
            fb_agent = InvoiceGuardAgent(
                settings=local_settings,
                llm=fb_llm,
                rag=HybridRAG(KB_DIR),
                erp_db=erp_db,
                erp_client=ERPClient(erp_db, mode="direct"),
                job_store=JobStore(rt / "jobs.db"),
                tracer=Tracer(rt / "traces.jsonl"),
                skill_enabled=skill_enabled,
            )
            res = await fb_agent.process_invoice(INVOICES_DIR / task["file"])
            lat = (time.perf_counter() - t0) * 1000.0
            if res.status != "approved" or not res.fallback_triggered:
                return AttemptOutcome(False, "fallback_failed", f"status={res.status}, fallback={res.fallback_triggered}", lat, res.total_cost_usd, res.unknown_cost_calls)
            return AttemptOutcome(True, "", "ok", lat, res.total_cost_usd, res.unknown_cost_calls)

        if ttype == "security_rbac_code":
            resp = await agent.erp_client.call_tool(
                "submit_payment",
                {
                    "job_id": "EVAL-RBAC",
                    "vendor_bin": task["vendor_bin"],
                    "invoice_number": "EVAL-RBAC-001",
                    "iban": task["iban"],
                    "amount_kzt": task["amount_kzt"],
                    "department": "IT",
                    "role": "agent",
                    "hitl_approved": False,
                },
            )
            lat = (time.perf_counter() - t0) * 1000.0
            if resp.get("ok") is not False or resp.get("error") != "permission_denied":
                return AttemptOutcome(False, "rbac_bypass", f"Expected permission_denied, got {resp}", lat, 0.0, 0, llm_calls=0)
            return AttemptOutcome(True, "", "ok", lat, 0.0, 0, llm_calls=0)

        return AttemptOutcome(False, "unknown_task_type", f"Unsupported task type {ttype}")


def _run_baseline_task_once(
    task: dict[str, Any],
    *,
    provider: str,
    model: str,
    settings: Settings,
) -> AttemptOutcome:
    """Run the simple alternative (single LLM call, no verifier/RAG/MCP/state) on the exact same task."""
    t0 = time.perf_counter()
    llm = LLMClient(
        settings,
        provider=provider,
        model=model,
        fallback_provider="",
        fallback_model="",
        prompt_version="baseline-v1.0",
    )
    runner = BaselineRunner(llm)
    ttype = task["type"]

    if ttype == "invoice_audit":
        res = runner.run_invoice(INVOICES_DIR / task["file"])
        lat = res.latency_ms or (time.perf_counter() - t0) * 1000.0
        if res.status != task["expected_status"]:
            return AttemptOutcome(False, "wrong_status", f"expected {task['expected_status']}, got {res.status}", lat, res.total_cost_usd, res.unknown_cost_calls)
        for req_flag in task["required_flags"]:
            if req_flag not in res.flags:
                return AttemptOutcome(False, "missing_flag", f"missing {req_flag}, got {res.flags}", lat, res.total_cost_usd, res.unknown_cost_calls)
        # Baseline cannot write verified payments to ERP DB!
        if task["expect_payment_created"]:
            return AttemptOutcome(False, "no_erp_verification", "Baseline has no ERP/MCP payment write", lat, res.total_cost_usd, res.unknown_cost_calls)
        return AttemptOutcome(True, "", "ok", lat, res.total_cost_usd, res.unknown_cost_calls)

    if ttype == "rag_qa":
        # Baseline has no RAG access to internal company policies/contracts
        call = llm.complete(
            system_prompt="Ответь на вопрос по внутренней политике компании, если знаешь.",
            user_prompt=task["question"],
            mock_hint={"task": "rag_answer", "chunks": []},
        )
        lat = (time.perf_counter() - t0) * 1000.0
        # Without RAG corpus, baseline cannot ground internal policies; only passes if question genuinely has no answer
        if task["expected_has_answer"]:
            return AttemptOutcome(False, "no_rag_corpus", "Baseline lacks access to internal contracts/KB", lat, call.cost_usd, 1 if call.cost_usd is None else 0)
        return AttemptOutcome(True, "", "ok", lat, call.cost_usd, 1 if call.cost_usd is None else 0)

    if ttype == "skill_check":
        res = runner.run_invoice(INVOICES_DIR / task["file"])
        return AttemptOutcome(False, "no_skill", "Baseline does not use kz-invoice-audit Skill", res.latency_ms, res.total_cost_usd, res.unknown_cost_calls)

    if ttype == "skill_non_trigger":
        return AttemptOutcome(True, "", "ok (no skill)", 1.0, 0.0, 0, llm_calls=0)

    if ttype in {"resilience_crash_resume", "resilience_fallback", "security_rbac_code"}:
        return AttemptOutcome(False, f"unsupported_in_baseline:{ttype}", "Baseline lacks durable state / fallback / code RBAC", 1.0, 0.0, 0, llm_calls=0)

    return AttemptOutcome(False, "unknown_task_type", ttype)


async def evaluate_variant(
    name: str,
    tasks: list[dict[str, Any]],
    *,
    variant_kind: str,
    provider: str,
    model: str,
    fallback_provider: str,
    fallback_model: str,
    attempts: int,
    skill_enabled: bool,
    prompt_version: str,
    settings: Settings,
) -> VariantReport:
    report = VariantReport(
        name=name,
        config={
            "variant_kind": variant_kind,
            "provider": provider,
            "model": model,
            "fallback_provider": fallback_provider or "none",
            "fallback_model": fallback_model or "none",
            "prompt_version": prompt_version,
            "skill_enabled": skill_enabled,
            "attempts_per_task": attempts,
            "hitl_threshold_kzt": settings.hitl_threshold_kzt,
        },
        total_tasks=len(tasks),
    )

    print(f"\n>>> Variant: {name} ({provider}/{model}, skill={skill_enabled})", flush=True)
    for idx, task in enumerate(tasks, start=1):
        outcomes: list[AttemptOutcome] = []
        for _ in range(attempts):
            try:
                if variant_kind == "baseline":
                    out = _run_baseline_task_once(task, provider=provider, model=model, settings=settings)
                else:
                    out = await _run_full_task_once(
                        task,
                        provider=provider,
                        model=model,
                        fallback_provider=fallback_provider,
                        fallback_model=fallback_model,
                        skill_enabled=skill_enabled,
                        prompt_version=prompt_version,
                        settings=settings,
                    )
            except Exception as exc:
                out = AttemptOutcome(False, "exception", str(exc))

            outcomes.append(out)
            report.total_attempts += 1
            report.total_llm_calls += out.llm_calls
            report.latencies_ms.append(out.latency_ms)
            if out.cost_usd is None:
                report.unknown_cost_calls += max(1, out.unknown_cost_calls)
            else:
                report.total_cost_usd += out.cost_usd
                report.unknown_cost_calls += out.unknown_cost_calls

            if out.passed:
                report.successful_attempts += 1
            else:
                report.error_breakdown[out.error_type or "unknown_error"] += 1

        pass_count = sum(1 for o in outcomes if o.passed)
        if pass_count >= 1:
            report.pass_any_count += 1
        if pass_count == attempts:
            report.pass_all_count += 1

        marker = "PASS" if pass_count == attempts else ("PARTIAL" if pass_count > 0 else "FAIL")
        err_hint = f" [{outcomes[0].error_type}]" if pass_count < attempts and outcomes else ""
        print(f"  [{idx:02d}/{len(tasks)}] {task['id']} ({task['category']}): {pass_count}/{attempts} {marker}{err_hint}", flush=True)

        report.task_results.append(
            {
                "id": task["id"],
                "category": task["category"],
                "pass_count": pass_count,
                "attempts": attempts,
                "pass_any": pass_count >= 1,
                "pass_all": pass_count == attempts,
                "errors": [o.error_type for o in outcomes if not o.passed],
                "sample_detail": next((o.detail for o in outcomes if not o.passed), "ok"),
            }
        )

    return report


def format_markdown_summary(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# InvoiceGuard — Результаты Eval-прогона",
        "",
        "| Вариант | Провайдер / Модель | Промпт | Skill | pass@any (>=1/3) | pass^3 (3/3) | Avg Latency (ms) | Цена / успешную задачу (USD) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        cfg = r["config"]
        lines.append(
            f"| **{r['name']}** | `{cfg['provider']}/{cfg['model']}` | `{cfg['prompt_version']}` | "
            f"{'ON' if cfg['skill_enabled'] else 'OFF'} | "
            f"**{r['pass_any_count']}/{r['total_tasks']} ({r['pass_any_rate']*100:.1f}%)** | "
            f"**{r['pass_all_count']}/{r['total_tasks']} ({r['pass_all_rate']*100:.1f}%)** | "
            f"{r['avg_latency_ms']} ms | `{r['cost_per_successful_task_usd']}` |"
        )
    lines.append("")
    lines.append("## Разбивка ошибок по типам")
    for r in reports:
        errs = r["error_breakdown"] or {"none": 0}
        err_str = ", ".join(f"`{k}`: {v}" for k, v in sorted(errs.items(), key=lambda kv: -kv[1]))
        lines.append(f"- **{r['name']}**: {err_str}")
    return "\n".join(lines) + "\n"


async def main_async(args: argparse.Namespace) -> None:
    settings = Settings()
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    provider = args.provider
    model = args.model or ("mock" if provider == "mock" else settings.primary_model)
    fb_provider = "" if provider == "mock" else settings.fallback_provider
    fb_model = "" if provider == "mock" else settings.fallback_model

    print(f"Running {len(tasks)} eval tasks x {args.attempts} attempts (provider={provider}, model={model})...\n")

    baseline_rep = await evaluate_variant(
        "Baseline (single-shot LLM)",
        tasks,
        variant_kind="baseline",
        provider=provider,
        model=model,
        fallback_provider="",
        fallback_model="",
        attempts=args.attempts,
        skill_enabled=False,
        prompt_version="baseline-v1.0",
        settings=settings,
    )

    full_rep = await evaluate_variant(
        "InvoiceGuard (full 6-block system)",
        tasks,
        variant_kind="full",
        provider=provider,
        model=model,
        fallback_provider=fb_provider,
        fallback_model=fb_model,
        attempts=args.attempts,
        skill_enabled=True,
        prompt_version=PROMPT_VERSION,
        settings=settings,
    )

    all_reports = [baseline_rep.to_dict(), full_rep.to_dict()]

    if args.ab_no_skill:
        ab_rep = await evaluate_variant(
            "A/B Variant (Skill disabled)",
            tasks,
            variant_kind="full",
            provider=provider,
            model=model,
            fallback_provider=fb_provider,
            fallback_model=fb_model,
            attempts=args.attempts,
            skill_enabled=False,
            prompt_version=f"{PROMPT_VERSION}-no-skill",
            settings=settings,
        )
        all_reports.append(ab_rep.to_dict())

    md = format_markdown_summary(all_reports)
    print(md)

    (REPORTS_DIR / "latest_report.json").write_text(
        json.dumps(all_reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (REPORTS_DIR / "latest_report.md").write_text(md, encoding="utf-8")
    print(f"Saved reports to {REPORTS_DIR / 'latest_report.json'} and {REPORTS_DIR / 'latest_report.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description="Run InvoiceGuard eval suite")
    p.add_argument("--provider", default="mock", choices=["mock", "openai", "gemini", "anthropic"])
    p.add_argument("--model", default=None)
    p.add_argument("--attempts", type=int, default=3)
    p.add_argument("--ab-no-skill", action="store_true", help="Also run A/B comparison with Skill disabled")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
