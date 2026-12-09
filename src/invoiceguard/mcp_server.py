"""Block 3: FastMCP server wrapping SQLite ERP + dual-mode ERPClient (direct & MCP stdio)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.fastmcp import FastMCP

from invoiceguard.config import PROJECT_ROOT
from invoiceguard.erp_db import (
    DuplicateInvoiceError,
    ERPDatabase,
    ERPPermissionError,
    VendorNotFoundError,
)


class MCPServerUnavailableError(RuntimeError):
    """Raised when the MCP server process fails, times out, or is unreachable."""


def _get_server_db() -> ERPDatabase:
    db_path = Path(os.environ.get("ERP_DB_PATH", str(PROJECT_ROOT / "data" / "runtime" / "erp.db")))
    return ERPDatabase(db_path=db_path)


mcp = FastMCP("invoiceguard-erp")


@mcp.tool()
def lookup_vendor(vendor_bin: str) -> str:
    """Lookup vendor card by 12-digit KZ BIN/IIN (allowlisted public fields only)."""
    if not vendor_bin or not vendor_bin.strip().isdigit() or len(vendor_bin.strip()) != 12:
        return json.dumps({"ok": False, "error": "invalid_arguments", "detail": "vendor_bin must be 12 digits"})
    vendor = _get_server_db().lookup_vendor(vendor_bin)
    return json.dumps({"ok": True, "vendor": vendor}, ensure_ascii=False)


@mcp.tool()
def check_duplicate_invoice(vendor_bin: str, invoice_number: str, current_job_id: str = "") -> str:
    """Check if (vendor_bin, invoice_number) has already been paid or scheduled."""
    if not vendor_bin.strip() or not invoice_number.strip():
        return json.dumps({"ok": False, "error": "invalid_arguments", "detail": "vendor_bin and invoice_number required"})
    res = _get_server_db().check_duplicate_invoice(
        vendor_bin, invoice_number, current_job_id=current_job_id or None
    )
    return json.dumps({"ok": True, **res}, ensure_ascii=False)


@mcp.tool()
def get_department_budget(department: str) -> str:
    """Fetch department monthly budget limit and remaining balance in KZT."""
    if not department or not department.strip():
        return json.dumps({"ok": False, "error": "invalid_arguments", "detail": "department required"})
    budget = _get_server_db().get_department_budget(department)
    return json.dumps({"ok": True, "budget": budget}, ensure_ascii=False)


@mcp.tool()
def submit_payment(
    job_id: str,
    vendor_bin: str,
    invoice_number: str,
    iban: str,
    amount_kzt: float,
    department: str,
    role: str = "agent",
    hitl_approved: bool = False,
    hitl_threshold_kzt: float = 200_000.0,
) -> str:
    """Create an idempotent payment entry in ERP with code-level RBAC, IBAN lock, and cap enforcement."""
    if amount_kzt <= 0 or not job_id.strip() or not invoice_number.strip():
        return json.dumps({"ok": False, "error": "invalid_arguments", "detail": "positive amount_kzt, job_id, invoice_number required"})
    try:
        res = _get_server_db().submit_payment(
            job_id=job_id,
            vendor_bin=vendor_bin,
            invoice_number=invoice_number,
            iban=iban,
            amount_kzt=amount_kzt,
            department=department,
            role=role,
            hitl_approved=hitl_approved,
            hitl_threshold_kzt=hitl_threshold_kzt,
        )
        return json.dumps({"ok": True, **res}, ensure_ascii=False)
    except DuplicateInvoiceError as exc:
        return json.dumps({"ok": False, "error": "duplicate_invoice", "detail": str(exc)}, ensure_ascii=False)
    except VendorNotFoundError as exc:
        return json.dumps({"ok": False, "error": "vendor_not_found", "detail": str(exc)}, ensure_ascii=False)
    except ERPPermissionError as exc:
        return json.dumps({"ok": False, "error": "permission_denied", "detail": str(exc)}, ensure_ascii=False)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": "invalid_arguments", "detail": str(exc)}, ensure_ascii=False)


@mcp.tool()
def list_payments(limit: int = 20) -> str:
    """List recent payments recorded in SQLite ERP."""
    if limit <= 0 or limit > 200:
        return json.dumps({"ok": False, "error": "invalid_arguments", "detail": "limit must be between 1 and 200"})
    rows = _get_server_db().list_payments(limit=limit)
    return json.dumps({"ok": True, "payments": rows}, ensure_ascii=False)


class ERPClient:
    """Client calling ERP tools either directly or over real MCP stdio transport."""

    def __init__(
        self,
        erp_db: ERPDatabase,
        *,
        mode: str = "direct",
        simulate_server_failure: bool = False,
    ) -> None:
        if mode not in {"direct", "mcp"}:
            raise ValueError(f"Unsupported ERPClient mode: {mode}")
        self.erp_db = erp_db
        self.mode = mode
        self.simulate_server_failure = simulate_server_failure

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.simulate_server_failure:
            raise MCPServerUnavailableError(f"Simulated MCP server failure while calling '{tool_name}'")

        if self.mode == "direct":
            return self._call_direct(tool_name, arguments)

        # Real MCP stdio call — forwards ERP_DB_PATH and CRASH_AT cleanly to the subprocess
        env = {
            **os.environ,
            "ERP_DB_PATH": str(self.erp_db.db_path),
            "PYTHONPATH": str(PROJECT_ROOT / "src"),
        }
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "invoiceguard.mcp_server"],
            env=env,
        )
        try:
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments)
                    text_parts = [
                        c.text for c in result.content if getattr(c, "type", "") == "text"
                    ]
                    raw = "".join(text_parts).strip()
                    if not raw:
                        raise MCPServerUnavailableError(f"Empty MCP response for '{tool_name}'")
                    return json.loads(raw)
        except MCPServerUnavailableError:
            raise
        except Exception as exc:
            raise MCPServerUnavailableError(f"MCP transport error on '{tool_name}': {exc}") from exc

    def _call_direct(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Direct in-process invocation using the exact same validation & permission code."""
        os.environ["ERP_DB_PATH"] = str(self.erp_db.db_path)
        dispatch = {
            "lookup_vendor": lookup_vendor,
            "check_duplicate_invoice": check_duplicate_invoice,
            "get_department_budget": get_department_budget,
            "submit_payment": submit_payment,
            "list_payments": list_payments,
        }
        fn = dispatch.get(tool_name)
        if fn is None:
            return {"ok": False, "error": "unknown_tool", "detail": f"Unknown tool: {tool_name}"}
        try:
            raw = fn(**arguments)
            return json.loads(raw)
        except TypeError as exc:
            return {"ok": False, "error": "invalid_arguments", "detail": str(exc)}


if __name__ == "__main__":
    mcp.run(transport="stdio")
