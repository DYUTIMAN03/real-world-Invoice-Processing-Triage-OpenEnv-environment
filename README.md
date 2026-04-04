---
title: Invoice Triage Env
emoji: 🧾
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
tags:
  - openenv
  - reinforcement-learning
  - accounts-payable
  - invoice-processing
  - agent-evaluation
license: bsd-3-clause
short_description: OpenEnv AI agent for invoice triage & AP workflows
---

# Invoice Triage Environment

See [`invoice_triage_env/README.md`](./invoice_triage_env/README.md) for full documentation.

This is an **OpenEnv-compliant** reinforcement learning environment where an AI agent
acts as an Accounts Payable analyst processing a queue of invoices.

## Quick Start

```bash
pip install openenv-core

# Interact with this Space
from openenv.core.mcp_client import MCPToolClient

with MCPToolClient(base_url="https://YOUR-SPACE-URL.hf.space").sync() as env:
    env.reset(task_name="basic_validation")
    invoices = env.call_tool("list_invoices")
```
