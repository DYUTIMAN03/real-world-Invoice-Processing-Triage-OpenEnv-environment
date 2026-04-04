# 🧾 Invoice Triage Environment

[![OpenEnv](https://img.shields.io/badge/OpenEnv-compliant-blue)](https://github.com/meta-pytorch/OpenEnv)
[![HuggingFace Spaces](https://img.shields.io/badge/HF%20Space-invoice--triage--env-yellow)](https://huggingface.co/spaces)
[![License](https://img.shields.io/badge/license-BSD--3-green)](LICENSE)

An **OpenEnv-compliant** reinforcement learning environment where an AI agent acts as an **Accounts Payable (AP) Analyst**, processing a queue of invoices by validating them against purchase orders and taking appropriate dispositions.

---

## 🌍 Why Invoice Triage?

Invoice processing is a multi-billion dollar industry. Companies spend enormous resources on:
- Detecting **duplicate invoices** (cost companies ~0.5% of revenue annually)
- Catching **fraudulent vendor invoices** (avg. $1M+ per incident)
- Validating **amount mismatches** against purchase orders
- Routing **edge cases** for human review efficiently

This environment trains agents on a task that is:
- **Genuinely performed daily** by AP teams worldwide
- **Measurably graded** — ground truth is unambiguous
- **Progressively challenging** — subtler anomalies at each difficulty level
- **High-stakes** — bad decisions have clear real-world consequences

---

## 📐 Action Space (MCP Tools)

The agent interacts via **MCP tools**:

| Tool | Arguments | Description |
|------|-----------|-------------|
| `list_invoices` | — | List all queued invoices with status |
| `view_invoice` | `invoice_id` | View full invoice details + line items |
| `view_purchase_order` | `po_id` | View PO details, amounts, expiry, status |
| `check_vendor_history` | `vendor_id` | Vendor risk level, watch-list status |
| `approve_invoice` | `invoice_id`, `reason` | Approve for payment |
| `reject_invoice` | `invoice_id`, `reason` | Reject the invoice |
| `flag_invoice` | `invoice_id`, `flag_type`, `reason` | Flag for human review |
| `request_clarification` | `invoice_id`, `question` | Request info from vendor/team |

**Flag types**: `duplicate` · `amount_mismatch` · `suspicious_vendor` · `line_item_mismatch` · `currency_mismatch` · `line_item_padding` · `other`

---

## 👁 Observation Space

Each step returns an `Observation` with:

```json
{
  "done": false,
  "reward": 0.05,
  "metadata": {
    "status": "ready",
    "pending_invoices": 5,
    "processed_count": 0,
    "cumulative_reward": 0.0,
    "step": 1
  }
}
```

After `approve/reject/flag/clarify` tool calls, the result JSON also includes:
- `reward` — immediate reward signal
- `pending_invoices` — how many left to process
- `done` — `true` when all invoices are processed

---

## 🎯 Tasks

### Task 1: `basic_validation` — Easy
**5 invoices** with clear-cut decisions:

| Invoice | Issue | Correct Action |
|---------|-------|---------------|
| INV-001 | None — matches PO exactly | ✅ Approve |
| INV-002 | None — matches PO exactly | ✅ Approve |
| INV-003 | Charges $200 more than PO | ❌ Reject |
| INV-004 | Exact duplicate of INV-001 | 🚩 Flag (duplicate) |
| INV-005 | References non-existent PO | ❌ Reject |

**Expected agent score: 0.6–1.0**

---

### Task 2: `anomaly_detection` — Medium
**8 invoices** with subtler anomalies:

| Invoice | Issue | Correct Action |
|---------|-------|---------------|
| INV-101 | None | ✅ Approve |
| INV-102 | None | ✅ Approve |
| INV-103 | None | ✅ Approve |
| INV-104 | 5% overcharge on all items | 🚩 Flag (amount_mismatch) |
| INV-105 | Vendor is on watch-list | 🚩 Flag (suspicious_vendor) |
| INV-106 | PO expired 5 days ago | ❌ Reject |
| INV-107 | Same total, different line items | 🚩 Flag (line_item_mismatch) |
| INV-108 | No PO — emergency service | ❓ Clarify |

**Expected agent score: 0.3–0.7**

---

### Task 3: `complex_triage` — Hard
**12 invoices** with cascading dependencies:

| Invoice | Issue | Correct Action |
|---------|-------|---------------|
| INV-201 | None | ✅ Approve |
| INV-202 | Valid — includes credit note | ✅ Approve |
| INV-203 | None | ✅ Approve |
| INV-204 | Legitimate volume discount | ✅ Approve |
| INV-205 | Duplicate of INV-203 | 🚩 Flag (duplicate) |
| INV-206 | Split invoice, Shipment 1/2 | ✅ Approve (partial) |
| INV-207 | Split invoice, Shipment 2/2 | ✅ Approve (partial) |
| INV-208 | Currency mismatch USD vs EUR PO | 🚩 Flag (currency_mismatch) |
| INV-209 | Vendor name typo — spoofing | 🚩 Flag (suspicious_vendor) |
| INV-210 | Exceeds remaining PO balance | ❌ Reject |
| INV-211 | Line-item padding (hidden fee) | 🚩 Flag (line_item_padding) |
| INV-212 | No PO — emergency repair | ❓ Clarify |

**Expected agent score: 0.1–0.5**

---

## 🏆 Reward Function

Rewards provide **dense signals throughout** the trajectory:

```
Per decision:
  +1.00  Correct action with good reasoning (keyword-matched)
  +0.60  Correct action with weak/missing reasoning
  +0.20  Partial match (e.g., flagged instead of rejected — caught the issue)
  -0.30  Wrong action
  -0.50  Dangerous approval (approved a duplicate/fraudulent invoice)

Investigation bonuses:
  +0.05  Viewed invoice before deciding
  +0.05  Viewed the referenced PO before deciding
  +0.03  Checked vendor history when relevant

Penalties:
  -0.10  Made decision without viewing the invoice
  -0.05  Repeat action on already-processed invoice
  -0.05  Step-efficiency penalty (scales with how far over optimal step count)
```

**Final score** = `clamp(base_score + efficiency_bonus, 0.0, 1.0)`

---

## 🚀 Setup & Usage

### Prerequisites
- Python 3.10+
- Docker (for containerised runs)
- `pip install openenv-core`

### Install the environment

```bash
git clone https://huggingface.co/spaces/your-username/invoice-triage-env
cd invoice-triage-env
pip install -e .
```

### Run the server locally (no Docker)

```bash
cd invoice_triage_env
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

### Run with Docker

```bash
cd invoice_triage_env
docker build -f server/Dockerfile -t invoice-triage-env .
docker run -p 8000:8000 -e INVOICE_TASK=basic_validation invoice-triage-env
```

### Interact with the environment (Python)

```python
from openenv.core.mcp_client import MCPToolClient

with MCPToolClient(base_url="http://localhost:8000").sync() as env:
    env.reset(task_name="basic_validation")
    
    # List invoices
    invoices = env.call_tool("list_invoices")
    print(invoices)
    
    # Investigate
    inv = env.call_tool("view_invoice", invoice_id="INV-001")
    po  = env.call_tool("view_purchase_order", po_id="PO-2026-001")
    
    # Decide
    env.call_tool("approve_invoice",
                  invoice_id="INV-001",
                  reason="Matches PO-2026-001 exactly. Amount confirmed.")
```

### Run the baseline inference script

```bash
export HF_TOKEN=your_hf_token
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
export SPACE_URL=http://localhost:8000  # or your HF Space URL

python inference.py
```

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
> A well-trained agent should achieve 0.5+ on basic_validation and 0.3+ on anomaly_detection.

---

## 🗂 Project Structure

```
invoice_triage_env/
├── __init__.py                          # Package exports
├── client.py                            # MCPToolClient subclass
├── models.py                            # Pydantic Action/Observation models
├── openenv.yaml                         # OpenEnv manifest
├── pyproject.toml                       # Dependencies
├── README.md                            # This file
├── data/
│   ├── __init__.py
│   ├── generators.py                    # Deterministic scenario generators
│   └── tasks.py                         # Task configs and graders
└── server/
    ├── __init__.py
    ├── invoice_triage_environment.py    # Core MCPEnvironment
    ├── app.py                           # FastAPI app
    ├── Dockerfile                       # Container definition
    └── requirements.txt                 # Docker deps (auto-generated)
inference.py                             # Baseline inference script (root)
```

---

## 📋 OpenEnv Compliance

- ✅ `openenv.yaml` with `spec_version: 1`
- ✅ `reset()` → clean episode state
- ✅ `step()` / `step_async()` → returns `Observation` with `done`, `reward`, `metadata`
- ✅ `state` property → `State` with `episode_id`, `step_count`, task metadata
- ✅ MCP-compatible via `MCPEnvironment` base class
- ✅ FastAPI server via `create_app()`
- ✅ Web interface at `/web` (enabled by `ENABLE_WEB_INTERFACE=true`)
- ✅ Docker build + health check
- ✅ 3 tasks with deterministic graders, scores in `[0.0, 1.0]`

---

## License

BSD 3-Clause. See `LICENSE` file.
