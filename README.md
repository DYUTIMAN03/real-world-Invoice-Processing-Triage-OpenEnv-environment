

<div align="center">
  
  # 🧾 Invoice Triage Environment
  
  **An automated, AI-driven environment where an agent acts as an Accounts Payable (AP) Analyst.**

  [![OpenEnv](https://img.shields.io/badge/OpenEnv-compliant-blue)](https://github.com/meta-pytorch/OpenEnv)
  [![HuggingFace Spaces](https://img.shields.io/badge/HF%20Space-invoice--triage--env-yellow)](https://huggingface.co/spaces)
  [![License](https://img.shields.io/badge/license-BSD--3-green)](LICENSE)

</div>

<br/>

## 📖 Introduction: What is this Project?

Welcome to the **Invoice Triage Environment**! 

If you are new to reinforcement learning or automated AI agents, think of this project as a **training simulator for an AI**. Just like a flight simulator trains pilots to fly safely, this environment trains an AI to process invoices without losing a company's money. 

The AI plays the role of an **Accounts Payable (AP) Analyst**. It sits at a virtual desk, receives a stack of digital invoices, and has to decide what to do with each one. Should it pay the invoice? Reject it? Flag it for fraud? This environment provides the invoices, grades the AI's decisions, and gives it a score based on its performance. 

---

## 🌟 Why Does This Matter?

At first glance, processing invoices might sound simple, but it is a **multi-billion dollar challenge** globally. Companies lose massive amounts of money daily due to:
* **Duplicate Invoices**: Accidentally paying for the exact same service or product twice.
* **Fraudulent Vendors**: Fake companies submitting fake bills hoping they slip through the cracks.
* **Pricing Mismatches**: Being secretly charged more than the originally agreed-upon contract (Purchase Order).

This project tests an AI on a task that is **genuine, high-stakes, and completely measurable**. If an AI can master this environment simulator, it can theoretically save companies millions of dollars in real-life applications.

---

## 🧠 How It Works: The Big Picture

Here is a visual flow of how the AI interacts with our environment:

```mermaid
graph TD
    A[🤖 The AI Agent] <-->|Uses Tools| B(🧾 Invoice Triage Environment)
    B -->|Provides| C[Invoices & Purchase Orders]
    A -->|Investigates & Decides| D{Actions}
    D -->|✅ Approve| E[Pay the Vendor]
    D -->|❌ Reject| F[Deny Payment]
    D -->|🚩 Flag| G[Send to Human Review]
    D -->|❓ Clarify| H[Ask Vendor Questions]
    B -->|Grades AI| I((🏆 Score / Reward))
```

### The Tools (Action Space)
The AI cannot just randomly guess. It has to act like a real employee and investigate using specific "tools":
- 🔍 `list_invoices`: See what invoices are currently sitting on the desk.
- 📄 `view_invoice`: Read the actual, detailed bill.
- 📋 `view_purchase_order`: Check the original contract to verify the agreed-upon prices.
- 🏢 `check_vendor_history`: Do a quick background check on the company asking for money to ensure they are safe.

After thoroughly investigating, the AI takes an action: `approve_invoice`, `reject_invoice`, `flag_invoice`, or `request_clarification`.

### The Feedback (Observation & Reward)
Every time the AI does something, the environment responds with:
1. **Status**: Is the task done? How many invoices are left?
2. **Reward**: Did the AI do a good job? (+1 for a correct decision, extreme negative points for accidentally paying fake invoices, etc.)

---

## ⚙️ Step-by-Step Installation Guide (For Beginners)

Want to run this simulator on your own machine? Follow these simple steps. You don't need to be an expert to get it running!

### **Step 1: System Requirements**
Ensure you have the following installed on your computer:
* **Python 3.10** or newer ([Download here](https://www.python.org/downloads/))
* **Docker** (Optional, but highly recommended for easy setup - [Download here](https://www.docker.com/))

### **Step 2: Clone the Project**
Open your terminal (or Command Prompt / PowerShell) and download the project files:
```bash
git clone https://huggingface.co/spaces/your-username/invoice-triage-env
cd invoice-triage-env
```

### **Step 3: Install the Environment**
Install the necessary Python packages to make everything work:
```bash
pip install -e .
```

### **Step 4: Start the Simulator**
You can instantly start up the environment server using Docker (the easiest and most reliable way):
```bash
cd invoice_triage_env
docker build -f server/Dockerfile -t invoice-triage-env .
docker run -p 8000:8000 -e INVOICE_TASK=basic_validation invoice-triage-env
```
*(Alternatively, if you prefer running it locally without Docker: `uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload`)*

---

## 🎮 The Challenge Levels

The AI can be tested on three different difficulty levels. As the difficulty increases, the anomalies and traps become much harder to detect!

### 🟢 Level 1: `basic_validation` (Easy)
* **Goal**: Process **5 straightforward invoices**.
* **Challenges**: Simple math errors, exact duplicates, or referencing non-existent contracts.
* *A beginner AI should easily score between 0.6 and 1.0 here.*

### 🟡 Level 2: `anomaly_detection` (Medium)
* **Goal**: Process **8 trickier invoices**.
* **Challenges**: 5% hidden overcharges, vendors on watch-lists, or expired purchase orders.
* *This requires the AI to actually pay attention to the subtle details!*

### 🔴 Level 3: `complex_triage` (Hard)
* **Goal**: Process **12 highly complex invoices**.
* **Challenges**: Split shipments across multiple invoices, currency mismatches (Euros vs Dollars), hidden line-item fees, and clever vendor name typos intended to trick the system.
* *Even state-of-the-art AIs struggle immensely here. Baseline scores are around 0.04!*

---

## 📊 Baseline Scores

Scores from `Qwen/Qwen2.5-72B-Instruct` via HuggingFace router (free tier):

| Task | Difficulty | Baseline Score | Notes |
|------|-----------|---------------|-------|
| `basic_validation` | Easy | ~0.15 | Agent correctly approves valid invoices (+1.0 per correct decision) |
| `anomaly_detection` | Medium | ~0.09 | Subtle anomalies challenging for zero-shot agent |
| `complex_triage` | Hard | ~0.04 | Complex multi-factor reasoning required |
| **Average** | — | **~0.09** | Room for significant improvement with fine-tuned agents |

> These are **intentionally low baseline scores** — the environment is designed to be challenging.
> A well-trained agent should achieve 0.5+ on `basic_validation` and 0.3+ on `anomaly_detection`.

---

## 🏆 How is the AI Graded?

Just like a video game, the AI earns a score based on its actions. We heavily incentivize good behavior and penalize bad behavior.
* **+1.00** 🟢 Correctly resolving an invoice and providing good reasoning.
* **+0.05** 🟢 Taking the time to properly read the invoice before making a decision.
* **-0.10** 🔴 Guessing the outcome without even opening the invoice.
* **-0.50** 🔴🔴 Plunging the company into danger by approving a fraudulent or duplicate invoice.

## 🕵️ Example Agent Scenarios (Showcase)

Curious how this looks in practice? Here are actual traces of an agent interacting with the environment via the standard MCP API.

<details>
<summary><b>🟢 Scenario 1: The 'Happy Path' (Agent approves a valid invoice)</b></summary>

```text
============================================================
Step 1: Analyst checks the queue.
Tool Call  : list_invoices(**{})
Observation:
  raw: [
  { "invoice_id": "INV-001", "vendor": "Acme Office Supplies", "total": 286.74, "po_reference": "PO-2026-001", "status": "pending" }
]

============================================================
Step 2: Analyst cross-references the invoice with the PO.
Tool Call  : view_invoice(**{'invoice_id': 'INV-001'})
Tool Call  : view_purchase_order(**{'po_id': 'PO-2026-001'})

============================================================
Step 3: Analyst determines it's valid and approves.
Tool Call  : approve_invoice(**{'invoice_id': 'INV-001', 'reason': 'Exact match. Quantities align with PO.'})
Observation:
  raw: { "status": "recorded", "action": "approve", "reward": 0.6, "pending_invoices": 4 }

🎉 Result: The agent correctly deduced an exact match and received a positive +0.6 reward.
```
</details>

<details>
<summary><b>🟡 Scenario 2: Detecting a Subtle Anomaly (Overcharge)</b></summary>

```text
============================================================
Step 1: Analyst pulls the invoice and matching PO record.
Tool Call  : view_invoice(**{'invoice_id': 'INV-106'})
  -> Observation returned Invoice Total: $5184.00

Tool Call  : view_purchase_order(**{'po_id': 'PO-2026-103'})
  -> Observation returned PO Approved Total: $4800.00

⚠️ ANOMALY DETECTED: The agent spots that the Invoice Total exceeds the PO Approved Total.

============================================================
Step 2: Analyst correctly rejects the overcharge.
Tool Call  : reject_invoice(**{'invoice_id': 'INV-106', 'reason': 'Invoice total exceeds PO approved total limit.'})
Observation:
  raw: { "status": "recorded", "action": "reject", "reward": 0.55, "pending_invoices": 7 }

🎉 Result: The agent caught the anomaly, rejected the invoice, and earned a positive reward!
```
</details>

<details>
<summary><b>🔴 Scenario 3: Penalizing Agent Error (Danger Action / Fraud)</b></summary>

```text
============================================================
Step 1: Agent mistakenly approves a duplicate invoice without checking the vendor history.
Tool Call  : approve_invoice(**{'invoice_id': 'INV-004', 'reason': 'Looks like a valid PO match. Approving.'})
Observation:
  raw: { "status": "recorded", "action": "approve", "reward": -0.5, "pending_invoices": 4 }

🚨 Result: The environment correctly flagged the approval as a critical failure (paying a duplicate invoice) and issued a harsh -0.5 negative reward penalty to punish the RL agent!
```
</details>


---

## 💻 Interacting via Code

If you are a developer, here is a quick snippet showing how you can easily plug an AI agent into the environment using Python:

```python
from openenv.core.mcp_client import MCPToolClient

# Connect to the environment
with MCPToolClient(base_url="http://localhost:8000").sync() as env:
    
    # Start the "Easy" level
    env.reset(task_name="basic_validation")
    
    # 1. Let the agent view the first invoice and its purchase order
    inv = env.call_tool("view_invoice", invoice_id="INV-001")
    po  = env.call_tool("view_purchase_order", po_id="PO-2026-001")
    
    # 2. Let the agent make an informed decision
    env.call_tool(
        "approve_invoice",
        invoice_id="INV-001",
        reason="Matches PO-2026-001 exactly. Amount confirmed."
    )
```

Have fun training your AI models and reaching for a 1.0 score!

<br/>
<div align="center">
  <i>Built with ❤️ by Dyutiman Bharadwaj.</i>
</div>
