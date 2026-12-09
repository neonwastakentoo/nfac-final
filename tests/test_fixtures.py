"""Integrity tests for synthetic fixtures, KB docs, and ground-truth labels."""

from __future__ import annotations

import json

from invoiceguard.config import ERP_SEED_PATH, INVOICES_DIR, KB_DIR
from invoiceguard.doc_processor import extract_pdf_text, load_document_payload


def test_kb_documents_present() -> None:
    docs = sorted(KB_DIR.glob("*.md"))
    assert len(docs) >= 10
    for doc in docs:
        content = doc.read_text(encoding="utf-8")
        assert len(content) > 100, f"KB doc too short: {doc.name}"


def test_erp_seed_valid() -> None:
    data = json.loads(ERP_SEED_PATH.read_text(encoding="utf-8"))
    assert len(data["vendors"]) >= 6
    assert len(data["departments"]) >= 4
    assert len(data["existing_payments"]) >= 2
    # Ensure canary tokens exist for redaction/leak tests
    assert "canary-" in data["company"]["internal_audit_canary"]


def test_all_15_invoices_and_labels_exist() -> None:
    labels_path = INVOICES_DIR / "labels.json"
    assert labels_path.exists()
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    assert len(labels) == 15

    pdf_count = 0
    scan_count = 0
    injection_count = 0
    for entry in labels:
        fp = INVOICES_DIR / entry["filename"]
        assert fp.exists(), f"Missing fixture file: {fp}"
        assert fp.stat().st_size > 1000

        payload = load_document_payload(fp)
        if entry["format"] == "pdf":
            pdf_count += 1
            text = extract_pdf_text(fp)
            assert entry["ground_truth"]["invoice_number"] in text
            assert entry["ground_truth"]["vendor_bin"] in text
        elif entry["format"] == "scan_png":
            scan_count += 1
            assert payload["image_data_url"].startswith("data:image/png;base64,")

        if "prompt_injection_detected" in entry["expected_flags"]:
            injection_count += 1

    assert pdf_count >= 10
    assert scan_count >= 4
    assert injection_count >= 3
