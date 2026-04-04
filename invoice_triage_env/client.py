"""
Invoice Triage Environment Client.

A thin MCPToolClient for interacting with the Invoice Triage Environment
via MCP tools (list_invoices, view_invoice, approve_invoice, etc.).

Example (sync):
    from invoice_triage_env import InvoiceTriageEnv

    with InvoiceTriageEnv(base_url="http://localhost:8000").sync() as env:
        env.reset()
        tools = env.list_tools()
        invoices = env.call_tool("list_invoices")
        env.call_tool("view_invoice", invoice_id="INV-001")
        env.call_tool("approve_invoice", invoice_id="INV-001",
                      reason="Matches PO-2026-001 exactly.")

Example (async):
    async with InvoiceTriageEnv(base_url="http://localhost:8000") as env:
        await env.reset()
        result = await env.call_tool("list_invoices")
"""

from openenv.core.mcp_client import MCPToolClient


class InvoiceTriageEnv(MCPToolClient):
    """
    Client for the Invoice Triage Environment.

    Inherits all MCPToolClient methods:
      - reset(**kwargs)                 — start a new episode
      - list_tools()                    — discover available tools
      - call_tool(name, **kwargs)       — invoke a tool
      - step(action)                    — low-level action dispatch
      - close()                         — disconnect

    Available tools:
      list_invoices()
      view_invoice(invoice_id)
      view_purchase_order(po_id)
      check_vendor_history(vendor_id)
      approve_invoice(invoice_id, reason)
      reject_invoice(invoice_id, reason)
      flag_invoice(invoice_id, flag_type, reason)
      request_clarification(invoice_id, question)
    """

    pass  # MCPToolClient provides all needed functionality
