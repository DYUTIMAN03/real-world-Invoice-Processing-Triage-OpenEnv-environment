"""
inference.py — Baseline Inference Script for Invoice Triage Environment
=========================================================================

MANDATORY ENVIRONMENT VARIABLES:
  API_BASE_URL   The API endpoint for the LLM.
  MODEL_NAME     The model identifier to use for inference.
  HF_TOKEN       Your Hugging Face / API key.
  LOCAL_IMAGE_NAME  Docker image name (if using from_docker_image).

STDOUT FORMAT (strictly followed):
  [START] task=<task_name> env=invoice_triage_env model=<model_name>
  [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...,rn>

Usage:
  # Against a running local server:
  python inference.py

  # Override task:
  INVOICE_TASK=anomaly_detection python inference.py

  # Against HF Space:
  SPACE_URL=https://your-space.hf.space python inference.py
"""

import asyncio
import json
import os
import textwrap
from typing import Optional

from openai import OpenAI

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

# Use the injected variables from the validator: require API_BASE_URL and API_KEY
try:
    API_KEY = os.environ["API_KEY"]
    API_BASE_URL = os.environ["API_BASE_URL"]
except KeyError as e:
    raise RuntimeError(
        "Environment variables API_BASE_URL and API_KEY must be set. "
        "The evaluation injects these — do not hardcode credentials or use alternate vars."
    )
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")             # default allowed
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")                               # optional — for from_docker_image()
SPACE_URL = os.getenv("SPACE_URL", "http://localhost:8000")

BENCHMARK = "invoice_triage_env"
# Step budgets per task (3 steps per invoice: view + check + decide)
MAX_STEPS_PER_TASK = {
    "basic_validation": 20,   # 5 invoices × 4 steps
    "anomaly_detection": 32,  # 8 invoices × 4 steps
    "complex_triage": 48,     # 12 invoices × 4 steps
}
MAX_STEPS = 48          # hard cap
TEMPERATURE = 0.2
MAX_TOKENS = 400
SUCCESS_SCORE_THRESHOLD = 0.5
TASKS = ["basic_validation", "anomaly_detection", "complex_triage"]

# ─────────────────────────────────────────────────────────────────────────────
# Logging helpers (mandatory format)
# ─────────────────────────────────────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool,
             error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    # Sanitise action string — no newlines allowed on a single line
    action_clean = action.replace("\n", " ").replace("\r", "")
    print(
        f"[STEP] step={step} action={action_clean!r} "
        f"reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float,
            rewards: list[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
You are an expert Accounts Payable (AP) analyst. Process ALL invoices in the queue efficiently.

TOOLS (call one at a time, JSON only):
  list_invoices()                                   — see the full queue (call ONCE at start)
  view_invoice(invoice_id)                          — view invoice details
  view_purchase_order(po_id)                        — check a PO
  check_vendor_history(vendor_id)                   — check vendor risk
  approve_invoice(invoice_id, reason)               — approve for payment
  reject_invoice(invoice_id, reason)                — reject  
  flag_invoice(invoice_id, flag_type, reason)       — flag for review
  request_clarification(invoice_id, question)       — request more info

flag_type: duplicate | amount_mismatch | suspicious_vendor | line_item_mismatch | currency_mismatch | line_item_padding | other

RULES:
  APPROVE — matches PO exactly, vendor OK
  REJECT  — wrong amount (exceeds PO), expired PO, PO not found
  FLAG    — subtle issues: slight overcharge, suspicious vendor, duplicate, item mismatch, currency mismatch, hidden fees
  CLARIFY — no PO at all (emergency/rush)

EFFICIENCY: Do NOT repeat list_invoices(). Process invoices one by one:
  view_invoice → view_purchase_order → decide (3 steps per invoice).
  Only call check_vendor_history if you suspect a vendor issue.

Respond ONLY with JSON:
{"tool": "<name>", "args": {<key>: <value>}}

Examples:
{"tool": "view_invoice", "args": {"invoice_id": "INV-001"}}
{"tool": "approve_invoice", "args": {"invoice_id": "INV-001", "reason": "Matches PO-2026-001. Amount $286.74 confirmed. Vendor low-risk."}}
{"tool": "flag_invoice", "args": {"invoice_id": "INV-003", "flag_type": "amount_mismatch", "reason": "Invoice $1566 exceeds PO approved $1350 by $216."}}
""").strip()

# ─────────────────────────────────────────────────────────────────────────────
# LLM interaction
# ─────────────────────────────────────────────────────────────────────────────

def build_user_prompt(step: int, last_result: str, history: list[str], pending: int) -> str:
    hist = "\n".join(history[-4:]) if history else "None"
    return textwrap.dedent(f"""
        Step {step}. Invoices still pending: {pending}.
        Last result: {last_result[:800]}
        Recent: {hist}
        Next JSON tool call:
    """).strip()


def get_model_action(
    client: OpenAI,
    step: int,
    last_result: str,
    history: list[str],
    pending: int = 0,
) -> dict:
    user_prompt = build_user_prompt(step, last_result, history, pending)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        text = (completion.choices[0].message.content or "").strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"[DEBUG] JSON parse error: {e} | raw: {text!r}", flush=True)
        return {"tool": "list_invoices", "args": {}}
    except Exception as e:
        print(f"[DEBUG] Model error: {e}", flush=True)
        return {"tool": "list_invoices", "args": {}}


# ─────────────────────────────────────────────────────────────────────────────
# Main episode runner
# ─────────────────────────────────────────────────────────────────────────────

async def run_task(task_name: str, client: OpenAI) -> tuple[float, bool, int, list[float]]:
    """Run one task episode. Returns (score, success, steps, rewards)."""
    from openenv.core.mcp_client import MCPToolClient
    from openenv.core.env_server.mcp_types import CallToolAction

    rewards: list[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    last_result = "Environment ready. Start by calling list_invoices()."
    history: list[str] = []

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    # Connect — use LOCAL_IMAGE_NAME for Docker, or SPACE_URL for remote
    if LOCAL_IMAGE_NAME:
        env = await MCPToolClient.from_docker_image(LOCAL_IMAGE_NAME)
    else:
        env = MCPToolClient(base_url=SPACE_URL)

    try:
        async with env:
            # Reset with task selection
            reset_result = await env.reset(task_name=task_name)
            last_result = json.dumps(
                reset_result.metadata if hasattr(reset_result, "metadata") else {},
                indent=2,
            )

            # Step budget for this task
            task_max_steps = MAX_STEPS_PER_TASK.get(task_name, MAX_STEPS)
            pending_count = {"basic_validation": 5, "anomaly_detection": 8,
                             "complex_triage": 12}.get(task_name, 5)

            for step in range(1, task_max_steps + 1):
                # Get model decision — pass pending count so model stays on task
                tool_call = get_model_action(client, step, last_result, history,
                                             pending=pending_count)
                tool_name = tool_call.get("tool", "list_invoices")
                tool_args = tool_call.get("args", {})

                action_str = f"{tool_name}({', '.join(f'{k}={v!r}' for k, v in tool_args.items())})"

                error_str = None
                reward = 0.0
                done = False

                try:
                    result = await env.call_tool(tool_name, **tool_args)

                    # Parse result — it may be a string (JSON), dict, or list
                    if isinstance(result, str):
                        try:
                            result_data = json.loads(result)
                        except json.JSONDecodeError:
                            result_data = {"raw": result}
                    elif isinstance(result, dict):
                        result_data = result
                    elif isinstance(result, list):
                        result_data = {"items": result}
                    else:
                        result_data = {"raw": str(result)}

                    # Normalise: result_data must be a dict for .get() calls
                    if not isinstance(result_data, dict):
                        result_data = {"raw": result_data}

                    last_result = json.dumps(result_data, indent=2)[:2000]
                    reward = float(result_data.get("reward", 0.0))
                    done = bool(result_data.get("done", False))

                    # Track pending count from result
                    if "pending_invoices" in result_data:
                        pending_count = int(result_data["pending_invoices"])

                    # Check if episode is done via state
                    if not done:
                        try:
                            state_resp = await env.get_state()
                            if hasattr(state_resp, "data"):
                                pending_count = state_resp.data.get("pending_invoices", pending_count)
                                done = pending_count == 0
                        except Exception:
                            pass

                except Exception as e:
                    error_str = str(e)[:200]
                    last_result = f"Error: {error_str}"

                rewards.append(reward)
                steps_taken = step
                history.append(f"Step {step}: {action_str} → reward={reward:+.2f}")

                log_step(step=step, action=action_str, reward=reward,
                         done=done, error=error_str)

                if done:
                    # Extract final score from last result if available
                    try:
                        d = json.loads(last_result)
                        score = float(d.get("final_score", 0.0))
                    except Exception:
                        pass
                    break

            # If loop ended without done, try to get final score from state
            if score == 0.0 and rewards:
                try:
                    state_resp = await env.get_state()
                    if hasattr(state_resp, "data"):
                        score = float(state_resp.data.get("final_score", 0.0))
                except Exception:
                    # Estimate from rewards
                    pos_rewards = [r for r in rewards if r > 0]
                    score = min(1.0, sum(pos_rewards) / max(1, steps_taken * 1.0))

        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", flush=True)
        success = False

    log_end(success=success, steps=steps_taken, score=score, rewards=rewards)
    return score, success, steps_taken, rewards


async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    overall_scores = []
    for task in TASKS:
        print(f"\n{'='*60}", flush=True)
        print(f"Running task: {task}", flush=True)
        print(f"{'='*60}", flush=True)
        score, success, steps, rewards = await run_task(task, client)
        overall_scores.append(score)
        print(f"[RESULT] task={task} score={score:.3f} success={str(success).lower()} steps={steps}", flush=True)

    avg_score = sum(overall_scores) / len(overall_scores) if overall_scores else 0.0
    print(f"\n[OVERALL] avg_score={avg_score:.3f} tasks={len(overall_scores)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
