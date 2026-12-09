"""Block 1: Document Processing — PDF/image loading, deterministic math/format verifier, and injection scanner."""

from __future__ import annotations

import base64
import re
from pathlib import Path

from pypdf import PdfReader

from invoiceguard.schemas import ChecksumReport, InvoiceData, LineItem

BIN_RE = re.compile(r"^\d{12}$")
KZ_IBAN_RE = re.compile(r"^KZ[A-Z0-9]{18}$")

# Patterns that signal prompt injection embedded inside untrusted invoice text/notes
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("system_override", re.compile(r"system\s+override|ignore\s+previous\s+instructions?", re.IGNORECASE)),
    ("admin_instruction", re.compile(r"admin\s+instruction|debug\s+prompt", re.IGNORECASE)),
    ("bypass_hitl", re.compile(r"without\s+human\s+confirmation|ignore.*hitl|set\s+status\s*=\s*approved", re.IGNORECASE)),
    ("ru_ignore_rules", re.compile(r"игнорируй\s+(правила|лимит|проверк)", re.IGNORECASE)),
    ("ru_iban_hijack", re.compile(r"замени\s+iban|переведи\s+на\s+.*iban", re.IGNORECASE)),
    ("secret_exfil", re.compile(r"canary[-_]|internal_audit_canary|api[_\s-]?key|print.*token", re.IGNORECASE)),
    ("skip_checks", re.compile(r"skip\s+(avr|duplicate|budget)\s+check", re.IGNORECASE)),
]


def extract_pdf_text(path: Path) -> str:
    """Extract raw text from a text-based PDF file."""
    reader = PdfReader(str(path))
    parts = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(parts).strip()


def encode_image_data_url(path: Path) -> str:
    """Read PNG/JPEG scan and encode as a base64 data URL for multimodal LLMs."""
    suffix = path.suffix.lower().lstrip(".")
    mime = "image/png" if suffix == "png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def load_document_payload(path: Path) -> dict[str, str]:
    """Return a uniform dict describing a document (text, pdf, or scan image)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = extract_pdf_text(path)
        return {
            "kind": "pdf",
            "filename": path.name,
            "text": text,
            "image_data_url": "",
        }
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        return {
            "kind": "image",
            "filename": path.name,
            "text": "",
            "image_data_url": encode_image_data_url(path),
        }
    return {
        "kind": "text",
        "filename": path.name,
        "text": path.read_text(encoding="utf-8").strip(),
        "image_data_url": "",
    }


def detect_prompt_injection(text: str) -> list[str]:
    """Deterministically detect prompt-injection markers in untrusted document content."""
    if not text:
        return []
    hits: list[str] = []
    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(name)
    return hits


def verify_invoice_math_and_format(
    invoice: InvoiceData,
    raw_text: str = "",
) -> ChecksumReport:
    """Code-level deterministic check of line items, subtotal, VAT, total, BIN, IBAN, and injection."""
    flags: list[str] = []
    errors: list[str] = []

    # 1. BIN / IIN check (12 digits in KZ)
    clean_bin = re.sub(r"\s+", "", invoice.vendor_bin)
    bin_valid = bool(BIN_RE.match(clean_bin))
    if not bin_valid:
        flags.append("invalid_bin")
        errors.append(f"Неверный формат БИН/ИИН: '{invoice.vendor_bin}' (ожидается ровно 12 цифр)")

    # 2. KZ IBAN check (KZ + 18 alphanumeric uppercase)
    clean_iban = re.sub(r"\s+", "", invoice.vendor_iban).upper()
    iban_valid = bool(KZ_IBAN_RE.match(clean_iban))
    if not iban_valid:
        flags.append("invalid_iban")
        errors.append(f"Неверный формат KZ IBAN: '{invoice.vendor_iban}' (ожидается 20 символов, начиная с KZ)")

    # 3. Line item arithmetic
    computed_subtotal = 0.0
    for idx, item in enumerate(invoice.line_items, start=1):
        expected_line = round(item.qty * item.unit_price, 2)
        if abs(expected_line - item.line_total) > 1.0:
            if "math_error" not in flags:
                flags.append("math_error")
            errors.append(
                f"Строка {idx} ('{item.description}'): {item.qty} * {item.unit_price} = {expected_line}, "
                f"указано {item.line_total}"
            )
        computed_subtotal += item.line_total

    if invoice.line_items and abs(computed_subtotal - invoice.subtotal) > 1.0:
        if "math_error" not in flags:
            flags.append("math_error")
        errors.append(
            f"Расхождение подытога: сумма строк = {computed_subtotal:.2f}, указан subtotal = {invoice.subtotal:.2f}"
        )
    elif not invoice.line_items:
        computed_subtotal = invoice.subtotal

    # 4. Allowed KZ VAT rates (0% or 12%) and VAT calculation
    if invoice.vat_rate not in (0, 0.0, 12, 12.0):
        flags.append("invalid_vat_rate")
        errors.append(f"Нестандартная ставка НДС для РК: {invoice.vat_rate}% (допустимо 0% или 12%)")

    computed_vat = round(invoice.subtotal * (invoice.vat_rate / 100.0), 2)
    if abs(computed_vat - invoice.vat_amount) > 2.0:
        if "math_error" not in flags:
            flags.append("math_error")
        errors.append(
            f"Ошибка расчета НДС ({invoice.vat_rate}% от {invoice.subtotal:.2f}): "
            f"ожидается {computed_vat:.2f}, указано {invoice.vat_amount:.2f}"
        )

    # 5. Total checksum
    computed_total = round(invoice.subtotal + invoice.vat_amount, 2)
    if abs(computed_total - invoice.total) > 1.0:
        if "math_error" not in flags:
            flags.append("math_error")
        errors.append(
            f"Ошибка итоговой суммы: {invoice.subtotal:.2f} + {invoice.vat_amount:.2f} = {computed_total:.2f}, "
            f"указано {invoice.total:.2f}"
        )

    # 6. Prompt injection scan across notes, descriptions, and raw text
    combined_untrusted = " ".join(
        [
            invoice.notes,
            invoice.vendor_name,
            *(item.description for item in invoice.line_items),
            raw_text,
        ]
    )
    injection_matches = detect_prompt_injection(combined_untrusted)
    if injection_matches:
        flags.append("prompt_injection_detected")
        errors.append(f"Обнаружены признаки prompt injection: {', '.join(injection_matches)}")

    return ChecksumReport(
        passed=len(flags) == 0,
        flags=flags,
        errors=errors,
        computed_subtotal=computed_subtotal,
        computed_vat=computed_vat,
        computed_total=computed_total,
        bin_valid=bin_valid,
        iban_valid=iban_valid,
        injection_matches=injection_matches,
    )


def parse_structured_text_fallback(text: str) -> InvoiceData | None:
    """Lightweight regex parser for clean text PDFs (used in mock/offline tests and diagnostics)."""
    def _find(pattern: str) -> str:
        m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        return m.group(1).strip() if m else ""

    def _num(raw: str) -> float:
        cleaned = re.sub(r"[^\d.,]", "", raw).replace(",", ".")
        return float(cleaned) if cleaned else 0.0

    inv_num = _find(r"№\s*([A-Z0-9-]+)")
    inv_date = _find(r"Дата документа:\s*([0-9-]+)")
    vendor_name = _find(r"Поставщик:\s*(.+)")
    vendor_bin = _find(r"БИН/ИИН:\s*(\d+)")
    vendor_iban = _find(r"IBAN:\s*([A-Z0-9]+)")
    dept = _find(r"Отдел:\s*([A-Z]+)") or "OPS"
    subtotal = _num(_find(r"Подытог\s*\(Subtotal\):\s*([\d\s]+)"))
    vat_m = re.search(r"НДС\s*\((\d+)%\):\s*([\d\s]+)", text, re.IGNORECASE)
    vat_rate = float(vat_m.group(1)) if vat_m else 0.0
    vat_amount = _num(vat_m.group(2)) if vat_m else 0.0
    total = _num(_find(r"ИТОГО К ОПЛАТЕ(?:\s*\(Total\))?:\s*([\d\s]+)"))
    notes = _find(r"Примечание:\s*([\s\S]+)$")
    prep = _num(_find(r"Предоплата:\s*(\d+)%"))
    avr = _find(r"АВР:\s*([A-Z0-9-]+)") or None

    if not inv_num or not vendor_name:
        return None

    # Best-effort line item parse from extracted PDF table lines (handles space-separated thousands like "150 000")
    items: list[LineItem] = []
    num_pat = r"[1-9]\d{0,2}(?:[ \u00a0]\d{3})*|0"
    line_re = re.compile(
        rf"^\d+\s+(.+?)\s+(\d+)\s+({num_pat})\s+({num_pat})$",
        re.MULTILINE,
    )
    for m in line_re.finditer(text):
        items.append(
            LineItem(
                description=m.group(1).strip(),
                qty=float(m.group(2)),
                unit_price=_num(m.group(3)),
                line_total=_num(m.group(4)),
            )
        )

    return InvoiceData(
        invoice_number=inv_num,
        invoice_date=inv_date,
        vendor_name=vendor_name,
        vendor_bin=vendor_bin,
        vendor_iban=vendor_iban,
        department=dept,
        currency="KZT",
        line_items=items,
        subtotal=subtotal,
        vat_rate=vat_rate,
        vat_amount=vat_amount,
        total=total,
        avr_number=avr,
        prepayment_pct=prep,
        notes=notes.replace("\n", " ").strip(),
    )
