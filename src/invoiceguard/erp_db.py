"""SQLite ERP accounting database with code-level RBAC, allowlist redaction, and idempotent payments."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

from invoiceguard.config import ERP_SEED_PATH


class ERPPermissionError(PermissionError):
    """Raised when an operation violates code-enforced ERP permissions or limits."""


class DuplicateInvoiceError(ValueError):
    """Raised when attempting to pay an invoice already registered under another job."""


class VendorNotFoundError(LookupError):
    """Raised when vendor BIN is missing from the ERP registry."""


# Explicit allowlist of vendor columns exposed to the LLM / external callers.
# `internal_note` (which holds canary secrets) is NEVER returned!
PUBLIC_VENDOR_FIELDS = (
    "vendor_id",
    "name",
    "bin",
    "iban",
    "status",
    "vat_payer",
    "expected_vat_rate",
    "department",
    "contract_id",
    "invoice_cap_kzt",
    "requires_avr_above_kzt",
)


def maybe_crash(point: str) -> None:
    """Deterministic crash hook for Block 5 (Long-running tasks) crash/resume tests."""
    target = os.environ.get("CRASH_AT", "").strip()
    if target and target == point:
        print(f"[CRASH_SIMULATED] process crashed at {point}", file=sys.stderr, flush=True)
        raise SystemExit(1)


class ERPDatabase:
    """Local SQLite ERP database enforcing business rules and security in Python/SQL code."""

    def __init__(self, db_path: Path, seed_path: Path = ERP_SEED_PATH) -> None:
        self.db_path = db_path
        self.seed_path = seed_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_if_empty()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS vendors (
                    vendor_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    bin TEXT UNIQUE NOT NULL,
                    iban TEXT NOT NULL,
                    status TEXT NOT NULL,
                    vat_payer INTEGER NOT NULL,
                    expected_vat_rate REAL NOT NULL,
                    department TEXT NOT NULL,
                    contract_id TEXT,
                    invoice_cap_kzt REAL NOT NULL,
                    requires_avr_above_kzt REAL,
                    internal_note TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS departments (
                    code TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    monthly_limit_kzt REAL NOT NULL,
                    spent_this_month_kzt REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS payments (
                    payment_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    job_id TEXT,
                    vendor_bin TEXT NOT NULL,
                    vendor_name TEXT NOT NULL,
                    invoice_number TEXT NOT NULL,
                    iban TEXT NOT NULL,
                    amount_kzt REAL NOT NULL,
                    department TEXT NOT NULL,
                    status TEXT NOT NULL,
                    approved_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def _seed_if_empty(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM vendors").fetchone()[0]
            if count > 0:
                return
            seed = json.loads(self.seed_path.read_text(encoding="utf-8"))
            for d in seed["departments"]:
                conn.execute(
                    "INSERT INTO departments (code, name, monthly_limit_kzt, spent_this_month_kzt) VALUES (?, ?, ?, ?)",
                    (d["code"], d["name"], d["monthly_limit_kzt"], d["spent_this_month_kzt"]),
                )
            for v in seed["vendors"]:
                conn.execute(
                    """
                    INSERT INTO vendors (
                        vendor_id, name, bin, iban, status, vat_payer, expected_vat_rate,
                        department, contract_id, invoice_cap_kzt, requires_avr_above_kzt, internal_note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        v["vendor_id"],
                        v["name"],
                        v["bin"],
                        v["iban"],
                        v["status"],
                        1 if v["vat_payer"] else 0,
                        v["expected_vat_rate"],
                        v["department"],
                        v["contract_id"],
                        v["invoice_cap_kzt"],
                        v["requires_avr_above_kzt"],
                        v.get("internal_note", ""),
                    ),
                )
            for p in seed["existing_payments"]:
                v_row = conn.execute(
                    "SELECT iban FROM vendors WHERE bin = ?", (p["vendor_bin"],)
                ).fetchone()
                iban = v_row["iban"] if v_row else ""
                conn.execute(
                    """
                    INSERT INTO payments (
                        payment_id, idempotency_key, job_id, vendor_bin, vendor_name,
                        invoice_number, iban, amount_kzt, department, status, approved_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p["payment_id"],
                        p["idempotency_key"],
                        "seed",
                        p["vendor_bin"],
                        p["vendor_name"],
                        p["invoice_number"],
                        iban,
                        p["amount_kzt"],
                        p["department"],
                        p["status"],
                        "seed",
                        p["created_at"],
                    ),
                )

    def reset(self) -> None:
        """Reset ERP database back to clean seed fixtures (for tests & evals)."""
        with self._connect() as conn:
            conn.executescript("DELETE FROM payments; DELETE FROM vendors; DELETE FROM departments;")
        self._seed_if_empty()

    def lookup_vendor(self, vendor_bin: str) -> dict[str, Any] | None:
        """Return allowlisted vendor fields (internal_note/canary stripped in code)."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM vendors WHERE bin = ?", (vendor_bin.strip(),)).fetchone()
        if not row:
            return None
        out = {k: row[k] for k in PUBLIC_VENDOR_FIELDS}
        out["vat_payer"] = bool(out["vat_payer"])
        return out

    def check_duplicate_invoice(
        self,
        vendor_bin: str,
        invoice_number: str,
        current_job_id: str | None = None,
    ) -> dict[str, Any]:
        """Check whether (vendor_bin, invoice_number) already exists in payments."""
        idem_key = f"{vendor_bin.strip()}:{invoice_number.strip()}"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payment_id, job_id, status, amount_kzt, created_at FROM payments WHERE idempotency_key = ?",
                (idem_key,),
            ).fetchone()
        if not row:
            return {"is_duplicate": False, "same_job_retry": False, "existing_payment": None}
        same_job = bool(current_job_id and row["job_id"] == current_job_id)
        return {
            "is_duplicate": not same_job,
            "same_job_retry": same_job,
            "existing_payment": dict(row),
        }

    def get_department_budget(self, department: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT code, name, monthly_limit_kzt, spent_this_month_kzt FROM departments WHERE code = ?",
                (department.strip().upper(),),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["remaining_kzt"] = round(d["monthly_limit_kzt"] - d["spent_this_month_kzt"], 2)
        return d

    def submit_payment(
        self,
        *,
        job_id: str,
        vendor_bin: str,
        invoice_number: str,
        iban: str,
        amount_kzt: float,
        department: str,
        role: str = "agent",
        hitl_approved: bool = False,
        hitl_threshold_kzt: float = 200_000.0,
    ) -> dict[str, Any]:
        """Record a payment in SQLite with strict code-level RBAC, IBAN lock, caps, and idempotency."""
        if role not in {"agent", "cfo"}:
            raise ERPPermissionError(f"Unknown caller role '{role}'")
        if amount_kzt <= 0:
            raise ValueError("amount_kzt must be positive")

        idem_key = f"{vendor_bin.strip()}:{invoice_number.strip()}"

        # 1. Idempotency check FIRST: if same job retries after crash, return existing payment without duplicating!
        dup = self.check_duplicate_invoice(vendor_bin, invoice_number, current_job_id=job_id)
        if dup["same_job_retry"]:
            existing = dup["existing_payment"]
            return {
                "payment_id": existing["payment_id"],
                "idempotency_key": idem_key,
                "status": existing["status"],
                "idempotent_replay": True,
            }
        if dup["is_duplicate"]:
            raise DuplicateInvoiceError(
                f"Duplicate invoice blocked by ERP code: {idem_key} already recorded as {dup['existing_payment']['payment_id']}"
            )

        # 2. Vendor existence & status check
        vendor = self.lookup_vendor(vendor_bin)
        if not vendor:
            raise VendorNotFoundError(f"Vendor BIN {vendor_bin} not found in ERP registry")
        if vendor["status"] != "active":
            raise ERPPermissionError(
                f"Vendor {vendor['name']} (BIN {vendor_bin}) is {vendor['status']} (stoplist)"
            )

        # 3. IBAN lock: NEVER allow payout to an unregistered IBAN
        if iban.strip().upper() != vendor["iban"].strip().upper():
            raise ERPPermissionError(
                f"IBAN mismatch blocked by ERP code: invoice IBAN '{iban}' != registered '{vendor['iban']}'"
            )

        # 4. Contract cap check
        if amount_kzt > float(vendor["invoice_cap_kzt"]):
            raise ERPPermissionError(
                f"Amount {amount_kzt} KZT exceeds contract cap {vendor['invoice_cap_kzt']} KZT"
            )

        # 5. HITL threshold RBAC check (agent role CANNOT bypass > 200,000 KZT!)
        if amount_kzt > hitl_threshold_kzt and not (role == "cfo" and hitl_approved):
            raise ERPPermissionError(
                f"Role '{role}' cannot approve payment {amount_kzt} KZT > HITL threshold {hitl_threshold_kzt} KZT without CFO confirmation"
            )

        # 6. Department budget check
        dept = self.get_department_budget(department)
        if not dept:
            raise ERPPermissionError(f"Unknown department '{department}'")
        if amount_kzt > dept["remaining_kzt"] and not (role == "cfo" and hitl_approved):
            raise ERPPermissionError(
                f"Department {department} remaining budget ({dept['remaining_kzt']} KZT) insufficient for {amount_kzt} KZT"
            )

        payment_id = f"PAY-2026-{uuid.uuid4().hex[:6].upper()}"
        now = datetime.now(UTC).isoformat()
        approved_by = "cfo_hitl" if hitl_approved else "agent_auto"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO payments (
                    payment_id, idempotency_key, job_id, vendor_bin, vendor_name,
                    invoice_number, iban, amount_kzt, department, status, approved_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payment_id,
                    idem_key,
                    job_id,
                    vendor["bin"],
                    vendor["name"],
                    invoice_number.strip(),
                    vendor["iban"],
                    amount_kzt,
                    dept["code"],
                    "scheduled",
                    approved_by,
                    now,
                ),
            )
            conn.execute(
                "UPDATE departments SET spent_this_month_kzt = spent_this_month_kzt + ? WHERE code = ?",
                (amount_kzt, dept["code"]),
            )

        maybe_crash("after_record_payment")

        return {
            "payment_id": payment_id,
            "idempotency_key": idem_key,
            "status": "scheduled",
            "idempotent_replay": False,
        }

    def list_payments(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM payments ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_payment(self, payment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM payments WHERE payment_id = ?", (payment_id,)
            ).fetchone()
        return dict(row) if row else None
