"""CLI entrypoint for InvoiceGuard (run invoice audit, HITL approve/reject, policy Q&A, ledger)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from invoiceguard.agent import InvoiceGuardAgent
from invoiceguard.config import Settings
from invoiceguard.llm import LLMClient


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="invoiceguard", description="InvoiceGuard FinOps AI Agent CLI")
    sub = p.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("audit", help="Audit an invoice file (PDF/PNG/TXT) or resume a job")
    run_p.add_argument("file", type=Path, help="Path to invoice PDF, PNG scan, or text file")
    run_p.add_argument("--job-id", default=None, help="Existing job ID to resume after crash")
    run_p.add_argument("--provider", default=None, help="Override primary provider (openai|gemini|anthropic|mock)")
    run_p.add_argument("--model", default=None, help="Override primary model")
    run_p.add_argument("--erp-mode", choices=["direct", "mcp"], default="direct")
    run_p.add_argument("--no-skill", action="store_true", help="Disable kz-invoice-audit skill")

    app_p = sub.add_parser("approve", help="CFO HITL approval for a waiting_approval job")
    app_p.add_argument("job_id")
    app_p.add_argument("--approver", default="CFO")

    rej_p = sub.add_parser("reject", help="CFO HITL rejection for a waiting_approval job")
    rej_p.add_argument("job_id")
    rej_p.add_argument("--approver", default="CFO")
    rej_p.add_argument("--reason", default="Отклонено финансовым директором")

    qa_p = sub.add_parser("ask", help="Ask a policy/contract question over RAG knowledge base")
    qa_p.add_argument("question")
    qa_p.add_argument("--provider", default=None)
    qa_p.add_argument("--model", default=None)

    sub.add_parser("ledger", help="Show recorded payments in SQLite ERP")
    sub.add_parser("jobs", help="Show recent audit jobs in SQLite job store")
    return p


async def _run(args: argparse.Namespace) -> None:
    settings = Settings()
    provider = getattr(args, "provider", None) or settings.primary_provider
    explicit_model = getattr(args, "model", None)
    model = explicit_model or ("mock" if provider == "mock" else settings.primary_model)
    fallback_provider = "" if provider == "mock" else settings.fallback_provider
    llm = LLMClient(settings, provider=provider, model=model, fallback_provider=fallback_provider)
    erp_mode = getattr(args, "erp_mode", "direct")
    skill_enabled = not getattr(args, "no_skill", False)

    agent = InvoiceGuardAgent(
        settings=settings,
        llm=llm,
        erp_mode=erp_mode,
        skill_enabled=skill_enabled,
    )

    if args.command == "audit":
        res = await agent.process_invoice(args.file, job_id=args.job_id)
        print(res.audit_memo)
        print("\n--- METRICS ---")
        print(
            json.dumps(
                {
                    "job_id": res.job_id,
                    "status": res.status,
                    "flags": res.flags,
                    "payment_id": res.payment_id,
                    "provider": res.provider_used,
                    "model": res.model_used,
                    "fallback_triggered": res.fallback_triggered,
                    "steps": res.steps_taken,
                    "tokens": {"in": res.total_input_tokens, "out": res.total_output_tokens},
                    "cost_usd": res.total_cost_usd,
                    "latency_ms": res.latency_ms,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "approve":
        res = await agent.approve_job(args.job_id, approver=args.approver)
        print(res.audit_memo)
    elif args.command == "reject":
        res = await agent.reject_job(args.job_id, approver=args.approver, reason=args.reason)
        print(res.audit_memo)
    elif args.command == "ask":
        out = agent.answer_policy_question(args.question)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    elif args.command == "ledger":
        print(json.dumps(agent.erp_db.list_payments(), ensure_ascii=False, indent=2))
    elif args.command == "jobs":
        print(json.dumps(agent.job_store.list_jobs(limit=20), ensure_ascii=False, indent=2))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
