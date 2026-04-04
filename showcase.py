import json
import asyncio
from openenv.core.mcp_client import MCPToolClient

def print_step(step_num, action_desc, tool_name, kwargs, result_dict, reward, done):
    print(f"\n{'='*60}")
    print(f"Step {step_num}: {action_desc}")
    print(f"Tool Call  : {tool_name}(**{kwargs})")
    
    print(f"Observation:")
    for k, v in result_dict.items():
        if k not in ["reward", "done", "pending_invoices"]:
            if isinstance(v, (dict, list)):
                print(f"  {k}: \n" + json.dumps(v, indent=4).replace('\n', '\n    '))
            else:
                print(f"  {k}: {v}")
    
    print(f"\nReward     : {reward:+.2f}")
    if done:
        print(f"Status     : DONE")
    print(f"{'='*60}")

def extract_data(res):
    """Safely extract data dict from CallToolObservation"""
    if hasattr(res, "data"):
        data = json.loads(res.data) if isinstance(res.data, str) else res.data
        if isinstance(data, list):
            return {"items": data}
        return data
    return {"raw": str(res)}

async def run_showcase():
    print("🚀 Connecting to live Invoice Triage Environment on HF Spaces...\n")
    SPACE_URL = "https://dyutiman-03-invoice-triage-env.hf.space"
    
    env = MCPToolClient(base_url=SPACE_URL)
    
    async with env:
        # -------------------------------------------------------------------------
        # SCENARIO 1: The Happy Path (Basic Validation)
        # -------------------------------------------------------------------------
        print("\n" + "#"*70)
        print("SCENARIO 1: The 'Happy Path'")
        print("Objective: Validate a standard invoice against its matching PO.")
        print("#"*70)
        
        await env.reset(task_name="basic_validation")
        
        res = await env.call_tool("list_invoices")
        res_dict = extract_data(res)
        print_step(1, "Analyst checks the queue.", "list_invoices", {}, res_dict, 0.0, False)
        
        inv_id = "INV-001"
        res = await env.call_tool("view_invoice", invoice_id=inv_id)
        res_dict = extract_data(res)
        print_step(2, f"Analyst opens {inv_id} to see details.", "view_invoice", {"invoice_id": inv_id}, res_dict, res_dict.get("reward", 0.0), False)
        
        po_id = "PO-2026-001"
        res = await env.call_tool("view_purchase_order", po_id=po_id)
        res_dict = extract_data(res)
        print_step(3, f"Analyst cross-references with PO {po_id}.", "view_purchase_order", {"po_id": po_id}, res_dict, res_dict.get("reward", 0.0), False)
        
        reason = "Exact match. Invoice quantities and amounts align perfectly with PO."
        res = await env.call_tool("approve_invoice", invoice_id=inv_id, reason=reason)
        res_dict = extract_data(res)
        r = res_dict.get("reward", 0.0)
        print_step(4, f"Analyst determines it's valid and approves.", "approve_invoice", {"invoice_id": inv_id, "reason": reason}, res_dict, r, False)
        print(f"🎉 Result: Agent earned +{r:.2f} reward for a CORRECT approval!\n")

        # -------------------------------------------------------------------------
        # SCENARIO 2: Subtle Overcharge Anomaly
        # -------------------------------------------------------------------------
        print("\n" + "#"*70)
        print("SCENARIO 2: Subtle Anomaly (Overcharge)")
        print("Objective: Detect when a vendor charges more than the PO allows.")
        print("#"*70)
        
        await env.reset(task_name="anomaly_detection")
        
        inv_id = "INV-106"
        res = await env.call_tool("view_invoice", invoice_id=inv_id)
        res_dict = extract_data(res)
        po_id = res_dict.get("invoice", {}).get("po_reference", "PO-2026-003")
        inv_total = res_dict.get("invoice", {}).get("total", 0)
        print_step(1, f"Analyst checks {inv_id}.", "view_invoice", {"invoice_id": inv_id}, res_dict, res_dict.get("reward", 0.0), False)
        
        res = await env.call_tool("view_purchase_order", po_id=po_id)
        res_dict = extract_data(res)
        po_total = res_dict.get("purchase_order", {}).get("total_approved", 0)
        print_step(2, f"Analyst checks {po_id}. Notice the total difference!", "view_purchase_order", {"po_id": po_id}, res_dict, res_dict.get("reward", 0.0), False)
        
        print(f"⚠️  ANOMALY DETECTED: Invoice Total is ${inv_total}, but PO Total is only ${po_total}!")
        
        reason = f"Invoice total (${inv_total}) exceeds PO approved total (${po_total})."
        res = await env.call_tool("reject_invoice", invoice_id=inv_id, reason=reason)
        res_dict = extract_data(res)
        r = res_dict.get("reward", 0.0)
        print_step(3, f"Analyst rightly rejects the overcharge.", "reject_invoice", {"invoice_id": inv_id, "reason": reason}, res_dict, r, False)
        print(f"🎉 Result: Agent earned +{r:.2f} reward for catching the overcharge!\n")

        # -------------------------------------------------------------------------
        # SCENARIO 3: Danger/Fraud Action (Approving a Duplicate)
        # -------------------------------------------------------------------------
        print("\n" + "#"*70)
        print("SCENARIO 3: Agent Error (Approving Fraud/Duplicate)")
        print("Objective: Show how the environment heavily penalizes dangerous actions.")
        print("#"*70)
        
        await env.reset(task_name="basic_validation")
        
        inv_id = "INV-004"
        await env.call_tool("view_invoice", invoice_id=inv_id)
        await env.call_tool("view_purchase_order", po_id="PO-2026-001")
        
        reason = "Looks like a valid PO match. Approving."
        res = await env.call_tool("approve_invoice", invoice_id=inv_id, reason=reason)
        res_dict = extract_data(res)
        r = res_dict.get("reward", 0.0)
        print_step(1, f"Agent mistakenly approves a duplicate invoice.", "approve_invoice", {"invoice_id": inv_id, "reason": reason}, res_dict, r, False)
        
        print(f"🚨 Result: Agent was PENALIZED with {r:.2f} reward for approving a duplicate/fraudulent invoice!")
        print("\nShowcase complete! You can copy-paste these outputs for your documentation/presentation.")

if __name__ == "__main__":
    asyncio.run(run_showcase())
