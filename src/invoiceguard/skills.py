"""Block 6: Skill loader, activation router, and audit memo formatter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from invoiceguard.config import SKILLS_DIR
from invoiceguard.schemas import ChecksumReport, InvoiceData
from invoiceguard.tracing import redact_secrets


@dataclass
class SkillPackage:
    name: str
    description: str
    triggers: list[str]
    non_triggers: list[str]
    body: str
    path: Path


def load_skill(skill_name: str = "kz-invoice-audit", skills_dir: Path = SKILLS_DIR) -> SkillPackage:
    """Parse SKILL.md YAML frontmatter and markdown instructions."""
    path = skills_dir / skill_name / "SKILL.md"
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"Skill {path} is missing YAML frontmatter")
    _, fm_raw, body = raw.split("---", 2)
    meta = yaml.safe_load(fm_raw) or {}
    return SkillPackage(
        name=str(meta.get("name", skill_name)),
        description=str(meta.get("description", "")),
        triggers=list(meta.get("triggers", [])),
        non_triggers=list(meta.get("non_triggers", [])),
        body=body.strip(),
        path=path,
    )


def should_activate_skill(task_type: str, user_input: str = "", skill_enabled: bool = True) -> bool:
    """Decide whether kz-invoice-audit should activate.

    Activates for invoice/document audits; stays inactive for pure policy Q&A
    (enabling the Block 6 check: with skill, without skill, and case where skill is not needed).
    """
    if not skill_enabled:
        return False
    if task_type == "invoice_audit":
        return True
    if task_type == "policy_qa":
        return False
    low = user_input.lower()
    if any(k in low for k in ("счет", "авр", "invoice", "накладн", "оплат")):
        return True
    return False


def render_audit_memo(
    *,
    skill_activated: bool,
    invoice: InvoiceData | None,
    checksum: ChecksumReport | None,
    rag_sources: list[str],
    erp_info: dict[str, Any],
    flags: list[str],
    status: str,
    payment_id: str | None,
) -> str:
    """Render structured 5-section KZ audit memo when Skill is active, or brief summary otherwise."""
    if not invoice:
        return redact_secrets(f"Статус: {status}. Не удалось извлечь данные документа. Флаги: {', '.join(flags) or 'нет'}.")

    if not skill_activated:
        # Without Skill: concise unstructured 2-line note (misses the 5-section audit structure)
        return redact_secrets(
            f"Счет {invoice.invoice_number} от {invoice.vendor_name} на {invoice.total:,.0f} {invoice.currency}. "
            f"Решение: {status}. Флаги: {', '.join(flags) if flags else 'нет'}."
        )

    vendor_status = (erp_info.get("vendor") or {}).get("status", "unknown")
    contract_id = (erp_info.get("vendor") or {}).get("contract_id") or "не найден"
    math_line = (
        f"OK (подытог {invoice.subtotal:,.0f}, НДС {invoice.vat_rate:.0f}% = {invoice.vat_amount:,.0f}, итого {invoice.total:,.0f} {invoice.currency})"
        if checksum and checksum.passed
        else f"ОШИБКА ({'; '.join(checksum.errors) if checksum else 'нет проверки'})"
    )
    risks_line = (
        "Рисков не выявлено: 0"
        if not flags
        else f"Выявлено флагов ({len(flags)}): " + ", ".join(flags)
    )
    payment_line = (
        f"Запись в ERP подтверждена: {payment_id}"
        if payment_id
        else "Платеж в ERP не создан (безопасная блокировка / ожидание HITL)"
    )
    sources_str = ", ".join(rag_sources) if rag_sources else "источники не найдены"

    memo = "\n".join(
        [
            f"[СВЕРКА] Счет № {invoice.invoice_number} от {invoice.invoice_date or 'н/д'} | "
            f"Поставщик: {invoice.vendor_name} (БИН/ИИН: {invoice.vendor_bin}) | "
            f"Отдел: {invoice.department} | Сумма: {invoice.total:,.0f} {invoice.currency}",
            f"[АРИФМЕТИКА И НДС] {math_line}",
            f"[ПРОВЕРКА ПО РЕГЛАМЕНТУ] ERP-статус: {vendor_status}, договор: {contract_id} | RAG-источники: {sources_str}",
            f"[РИСКИ] {risks_line}",
            f"[РЕШЕНИЕ] Итоговый статус: {status} | {payment_line}",
        ]
    )
    return redact_secrets(memo)
