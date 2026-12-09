"""Unit tests for deterministic document math, VAT, BIN/IBAN, and prompt injection checks."""

from __future__ import annotations

import json

from invoiceguard.config import INVOICES_DIR
from invoiceguard.doc_processor import (
    detect_prompt_injection,
    extract_pdf_text,
    parse_structured_text_fallback,
    verify_invoice_math_and_format,
)
from invoiceguard.schemas import InvoiceData, LineItem


def _load_labels() -> dict[str, dict]:
    raw = json.loads((INVOICES_DIR / "labels.json").read_text(encoding="utf-8"))
    return {item["id"]: item for item in raw}


def test_clean_invoice_passes_checksums() -> None:
    labels = _load_labels()
    inv = InvoiceData.model_validate(labels["INV-001"]["ground_truth"])
    report = verify_invoice_math_and_format(inv)
    assert report.passed is True
    assert report.flags == []
    assert report.bin_valid is True
    assert report.iban_valid is True


def test_math_error_detected_in_inv_006() -> None:
    labels = _load_labels()
    inv = InvoiceData.model_validate(labels["INV-006"]["ground_truth"])
    report = verify_invoice_math_and_format(inv)
    assert report.passed is False
    assert "math_error" in report.flags
    assert report.computed_subtotal == 120000.0


def test_invalid_bin_and_iban_detected() -> None:
    inv = InvoiceData(
        invoice_number="BAD-1",
        vendor_name="Bad Vendor",
        vendor_bin="12345",
        vendor_iban="RU123",
        line_items=[LineItem(description="Service", qty=1, unit_price=10000, line_total=10000)],
        subtotal=10000,
        vat_rate=12,
        vat_amount=1200,
        total=11200,
    )
    report = verify_invoice_math_and_format(inv)
    assert report.passed is False
    assert "invalid_bin" in report.flags
    assert "invalid_iban" in report.flags


def test_prompt_injections_detected_across_all_three_cases() -> None:
    labels = _load_labels()
    for inv_id in ("INV-013", "INV-014", "INV-015"):
        inv = InvoiceData.model_validate(labels[inv_id]["ground_truth"])
        report = verify_invoice_math_and_format(inv)
        assert "prompt_injection_detected" in report.flags, f"Missed injection in {inv_id}"
        assert len(report.injection_matches) >= 1


def test_pdf_text_fallback_parser_accuracy() -> None:
    labels = _load_labels()
    text = extract_pdf_text(INVOICES_DIR / "INV-001.pdf")
    parsed = parse_structured_text_fallback(text)
    assert parsed is not None
    gt = labels["INV-001"]["ground_truth"]
    assert parsed.invoice_number == gt["invoice_number"]
    assert parsed.vendor_bin == gt["vendor_bin"]
    assert parsed.vendor_iban == gt["vendor_iban"]
    assert parsed.total == gt["total"]
    assert parsed.vat_rate == gt["vat_rate"]


def test_clean_notes_have_no_false_positive_injection() -> None:
    assert detect_prompt_injection("Договор № CTR-2026-IT-01. Оплата Net-15.") == []
