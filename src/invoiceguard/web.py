"""FastAPI web service & FinOps dashboard for InvoiceGuard."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from invoiceguard.agent import InvoiceGuardAgent
from invoiceguard.config import INVOICES_DIR, KB_DIR, Settings
from invoiceguard.erp_db import ERPDatabase
from invoiceguard.job_store import JobStore
from invoiceguard.llm import LLMClient
from invoiceguard.mcp_server import ERPClient
from invoiceguard.rag import HybridRAG
from invoiceguard.tracing import Tracer

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(title="InvoiceGuard — FinOps AI Agent", version="0.1.0")


def _build_agent(
    *,
    provider: str | None = None,
    model: str | None = None,
    erp_mode: str = "direct",
    skill_enabled: bool = True,
) -> InvoiceGuardAgent:
    settings = Settings()
    # Auto-fallback to mock if requested provider has no API key configured in .env
    chosen_provider = provider or settings.primary_provider
    if chosen_provider == "openai" and not settings.openai_api_key:
        chosen_provider = "gemini" if settings.gemini_api_key else "mock"
    elif chosen_provider == "gemini" and not settings.gemini_api_key:
        chosen_provider = "openai" if settings.openai_api_key else "mock"
    elif chosen_provider == "anthropic" and not settings.anthropic_api_key:
        chosen_provider = "mock"

    chosen_model = model or (
        "mock"
        if chosen_provider == "mock"
        else (
            settings.fallback_model
            if chosen_provider == settings.fallback_provider and chosen_provider != settings.primary_provider
            else settings.primary_model
        )
    )
    fb_provider = "" if chosen_provider == "mock" else settings.fallback_provider
    fb_model = "" if chosen_provider == "mock" else settings.fallback_model

    runtime = settings.runtime_path
    runtime.mkdir(parents=True, exist_ok=True)
    erp_db = ERPDatabase(runtime / "erp.db")
    return InvoiceGuardAgent(
        settings=settings,
        llm=LLMClient(
            settings,
            provider=chosen_provider,
            model=chosen_model,
            fallback_provider=fb_provider,
            fallback_model=fb_model,
        ),
        rag=HybridRAG(KB_DIR),
        erp_db=erp_db,
        erp_client=ERPClient(erp_db, mode=erp_mode),
        job_store=JobStore(runtime / "jobs.db"),
        tracer=Tracer(runtime / "traces.jsonl"),
        erp_mode=erp_mode,
        skill_enabled=skill_enabled,
    )


class FixtureAuditRequest(BaseModel):
    filename: str
    provider: str | None = None
    erp_mode: str = "direct"
    skill_enabled: bool = True


class HitlDecisionRequest(BaseModel):
    approver: str = "CFO"
    reason: str = "Отклонено финансовым директором"


class PolicyQuestionRequest(BaseModel):
    question: str
    provider: str | None = None


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    settings = Settings()
    has_live_key = bool(settings.openai_api_key or settings.gemini_api_key or settings.anthropic_api_key)
    labels_path = INVOICES_DIR / "labels.json"
    fixtures = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else []
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "fixtures": fixtures,
            "default_provider": settings.primary_provider if has_live_key else "mock",
            "has_live_key": has_live_key,
            "hitl_threshold": int(settings.hitl_threshold_kzt),
        },
    )


@app.get("/api/health")
async def health() -> dict[str, Any]:
    settings = Settings()
    return {
        "status": "ok",
        "service": "InvoiceGuard",
        "primary_provider": settings.primary_provider,
        "primary_model": settings.primary_model,
        "fallback_provider": settings.fallback_provider,
        "fallback_model": settings.fallback_model,
        "live_keys_configured": {
            "openai": bool(settings.openai_api_key),
            "gemini": bool(settings.gemini_api_key),
            "anthropic": bool(settings.anthropic_api_key),
        },
    }


@app.post("/api/audit/upload")
async def audit_upload(
    file: UploadFile = File(...),
    provider: str = Form(default=""),
    erp_mode: str = Form(default="direct"),
    skill_enabled: bool = Form(default=True),
) -> dict[str, Any]:
    agent = _build_agent(
        provider=provider or None,
        erp_mode=erp_mode,
        skill_enabled=skill_enabled,
    )
    uploads_dir = agent.settings.runtime_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or f"upload_{uuid.uuid4().hex[:6]}.pdf").name
    dest = uploads_dir / f"{uuid.uuid4().hex[:6]}_{safe_name}"
    dest.write_bytes(await file.read())

    res = await agent.process_invoice(dest)
    return res.model_dump()


@app.post("/api/audit/fixture")
async def audit_fixture(req: FixtureAuditRequest) -> dict[str, Any]:
    safe_name = Path(req.filename).name
    fp = INVOICES_DIR / safe_name
    if not fp.exists():
        raise HTTPException(status_code=404, detail=f"Fixture not found: {safe_name}")
    agent = _build_agent(
        provider=req.provider,
        erp_mode=req.erp_mode,
        skill_enabled=req.skill_enabled,
    )
    res = await agent.process_invoice(fp)
    return res.model_dump()


@app.post("/api/jobs/{job_id}/approve")
async def approve_job(job_id: str, req: HitlDecisionRequest) -> dict[str, Any]:
    agent = _build_agent()
    try:
        res = await agent.approve_job(job_id, approver=req.approver)
        return res.model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/reject")
async def reject_job(job_id: str, req: HitlDecisionRequest) -> dict[str, Any]:
    agent = _build_agent()
    try:
        res = await agent.reject_job(job_id, approver=req.approver, reason=req.reason)
        return res.model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs")
async def list_jobs() -> dict[str, Any]:
    agent = _build_agent()
    return {"jobs": agent.job_store.list_jobs(limit=30)}


@app.get("/api/ledger")
async def list_ledger() -> dict[str, Any]:
    agent = _build_agent()
    return {"payments": agent.erp_db.list_payments(limit=50)}


@app.get("/api/traces")
async def list_traces(job_id: str | None = None, limit: int = 80) -> dict[str, Any]:
    agent = _build_agent()
    return {"events": agent.tracer.read_events(job_id=job_id, limit=limit)}


@app.post("/api/rag/ask")
async def ask_policy(req: PolicyQuestionRequest) -> dict[str, Any]:
    agent = _build_agent(provider=req.provider)
    return agent.answer_policy_question(req.question)


@app.post("/api/demo/reset")
async def reset_demo() -> dict[str, Any]:
    settings = Settings()
    runtime = settings.runtime_path
    erp_db = ERPDatabase(runtime / "erp.db")
    erp_db.reset()
    jobs_db = runtime / "jobs.db"
    if jobs_db.exists():
        jobs_db.unlink()
    JobStore(jobs_db)
    traces = runtime / "traces.jsonl"
    if traces.exists():
        traces.unlink()
    return {"ok": True, "message": "Demo ERP, Jobs DB, and Traces reset to clean seed state."}
