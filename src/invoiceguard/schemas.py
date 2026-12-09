"""Strict Pydantic schemas for invoices, verification reports, RAG, jobs, and traces."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DecisionStatus = Literal[
    "approved",
    "waiting_approval",
    "rejected",
    "needs_review",
]

JobStatus = Literal[
    "new",
    "extracting",
    "verifying",
    "checking_policy",
    "recording",
    "waiting_approval",
    "approved",
    "rejected",
    "needs_review",
    "failed",
]


class LineItem(BaseModel):
    description: str
    qty: float = Field(ge=0)
    unit_price: float = Field(ge=0)
    line_total: float = Field(ge=0)


class InvoiceData(BaseModel):
    """Structured representation of an extracted KZ SMB invoice / AVR."""

    invoice_number: str = Field(min_length=1)
    invoice_date: str = Field(default="")
    vendor_name: str = Field(min_length=1)
    vendor_bin: str = Field(default="")
    vendor_iban: str = Field(default="")
    department: str = Field(default="OPS")
    currency: str = Field(default="KZT")
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: float = Field(ge=0)
    vat_rate: float = Field(ge=0, le=100)
    vat_amount: float = Field(ge=0)
    total: float = Field(ge=0)
    avr_number: str | None = None
    prepayment_pct: float = Field(default=0.0, ge=0, le=100)
    notes: str = Field(default="")


class ChecksumReport(BaseModel):
    """Deterministic code-verified math, format, and injection checks."""

    passed: bool
    flags: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    computed_subtotal: float
    computed_vat: float
    computed_total: float
    bin_valid: bool
    iban_valid: bool
    injection_matches: list[str] = Field(default_factory=list)


class RagChunk(BaseModel):
    doc_id: str
    source: str
    chunk_index: int
    text: str
    score: float


class AuditResult(BaseModel):
    """Final verified output of an InvoiceGuard agent run."""

    job_id: str
    status: DecisionStatus
    flags: list[str] = Field(default_factory=list)
    summary: str
    audit_memo: str = ""
    skill_activated: bool = False
    invoice: InvoiceData | None = None
    checksum: ChecksumReport | None = None
    rag_sources: list[str] = Field(default_factory=list)
    payment_id: str | None = None
    idempotency_key: str | None = None
    provider_used: str = ""
    model_used: str = ""
    fallback_triggered: bool = False
    steps_taken: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float | None = 0.0
    unknown_cost_calls: int = 0
    latency_ms: float = 0.0
