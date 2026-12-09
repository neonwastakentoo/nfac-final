"""End-to-end API tests for the FastAPI web service."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from invoiceguard.config import INVOICES_DIR
from invoiceguard.web import app


def test_web_service_end_to_end_flow(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RUNTIME_DIR", str(tmp_path / "web_runtime"))
    monkeypatch.setenv("PRIMARY_PROVIDER", "mock")
    monkeypatch.setenv("PRIMARY_MODEL", "mock")
    monkeypatch.setenv("FALLBACK_PROVIDER", "")

    client = TestClient(app)

    # 1. Health & HTML dashboard
    assert client.get("/api/health").status_code == 200
    html = client.get("/")
    assert html.status_code == 200
    assert "InvoiceGuard" in html.text

    # 2. Clean invoice auto-approved + written to ledger
    r1 = client.post("/api/audit/fixture", json={"filename": "INV-001.pdf", "provider": "mock"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "approved"
    assert d1["payment_id"] is not None

    # 3. High-value invoice pauses for HITL, then CFO approves via API
    r2 = client.post("/api/audit/fixture", json={"filename": "INV-004.pdf", "provider": "mock"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "waiting_approval"
    assert d2["payment_id"] is None

    r2_app = client.post(f"/api/jobs/{d2['job_id']}/approve", json={"approver": "CFO-Test"})
    assert r2_app.status_code == 200
    assert r2_app.json()["status"] == "approved"
    assert r2_app.json()["payment_id"] is not None

    # 4. Upload endpoint works on real scanned PNG
    with (INVOICES_DIR / "INV-003.png").open("rb") as f:
        r3 = client.post(
            "/api/audit/upload",
            files={"file": ("INV-003.png", f, "image/png")},
            data={"provider": "mock", "erp_mode": "direct", "skill_enabled": "true"},
        )
    # Uploaded renamed file falls back cleanly without crashing
    assert r3.status_code == 200

    # 5. RAG Q&A endpoint confirms skill_activated=False
    qa = client.post("/api/rag/ask", json={"question": "Какой лимит счета у ИП Nomad Design Studio?", "provider": "mock"})
    assert qa.status_code == 200
    assert qa.json()["has_answer"] is True
    assert qa.json()["skill_activated"] is False

    # 6. Traces & ledger populated
    assert len(client.get("/api/ledger").json()["payments"]) >= 4
    assert len(client.get("/api/traces").json()["events"]) >= 5
