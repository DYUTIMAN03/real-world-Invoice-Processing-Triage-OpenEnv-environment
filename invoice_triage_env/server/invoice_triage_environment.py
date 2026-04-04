"""
Core environment implementation for the Invoice Triage Environment.

An AI agent acts as an Accounts Payable analyst processing a queue of invoices.
The agent must view invoices, cross-reference purchase orders, check vendor history,
and take appropriate actions (approve / reject / flag / clarify).

MCP Tools exposed:
  - list_invoices             → view all pending invoices
  - view_invoice(id)          → detailed invoice view
  - view_purchase_order(id)   → PO details
  - check_vendor_history(id)  → vendor risk and payment history
  - approve_invoice(id, reason)
  - reject_invoice(id, reason)
  - flag_invoice(id, flag_type, reason)
  - request_clarification(id, question)
"""

from __future__ import annotations

import json
from typing import Any, Optional
from uuid import uuid4

try:
    from openenv.core.env_server.mcp_environment import MCPEnvironment
    from openenv.core.env_server.types import Action, Observation, State
except ImportError:
    from openenv.core.env_server.mcp_environment import MCPEnvironment
    from openenv.core.env_server.types import Action, Observation, State

from fastmcp import FastMCP
import sys
import os

# Allow importing the data layer regardless of how the module is run
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generators import generate_scenario, Scenario
from data.tasks import TaskGrader, get_task, TASKS


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------
REWARD_CORRECT_DECISION = 1.0
REWARD_CORRECT_WEAK_REASON = 0.6
REWARD_PARTIAL_MATCH = 0.2
REWARD_WRONG_DECISION = -0.3
REWARD_DANGEROUS_APPROVAL = -0.5  # approving clear fraud/duplicate
REWARD_VIEW_INVOICE = 0.05
REWARD_VIEW_PO = 0.05
REWARD_VIEW_VENDOR = 0.03
REWARD_SKIP_VIEW_PENALTY = -0.10
REWARD_REPEAT_ACTION = -0.05
REWARD_LOOP_PENALTY = -0.05


class InvoiceTriageEnvironment(MCPEnvironment):
    """
    Simulates an Accounts Payable analyst workstation.

    The environment holds a queue of invoices for a given task.
    An agent interacts via MCP tools to investigate each invoice and
    take a disposition decision. Full reward shaping provides dense
    signal throughout the trajectory.
    """

    def __init__(self, task_name: str | None = None):
        self._task_name: str = task_name or os.getenv("INVOICE_TASK", TASKS[0])
        self._scenario: Scenario | None = None
        self._grader: TaskGrader | None = None
        self._state = State(episode_id=str(uuid4()), step_count=0)

        # Episode tracking
        self._viewed_invoices: set[str] = set()
        self._viewed_pos: set[str] = set()
        self._viewed_vendors: set[str] = set()
        self._decisions: dict[str, tuple[str, str]] = {}  # inv_id → (action, reason)
        self._last_actions: list[str] = []
        self._cumulative_reward: float = 0.0
        self._last_reward: float = 0.0

        mcp = self._build_mcp()
        super().__init__(mcp)

    # ------------------------------------------------------------------
    # MCP tool builder
    # ------------------------------------------------------------------

    def _build_mcp(self) -> FastMCP:
        mcp = FastMCP("invoice_triage_env")
        env = self  # closure reference

        @mcp.tool
        def list_invoices() -> str:
            """
            List all invoices in the current queue with their status.

            Returns a JSON list of invoices with id, vendor, amount, status, and flags.
            """
            if env._scenario is None:
                return json.dumps({"error": "Environment not initialised. Call reset() first."})
            result = []
            for inv in env._scenario.invoices:
                status = "processed" if inv.invoice_id in env._decisions else "pending"
                result.append({
                    "invoice_id": inv.invoice_id,
                    "vendor": inv.vendor_name,
                    "total": inv.total,
                    "currency": inv.currency,
                    "date": inv.invoice_date,
                    "po_reference": inv.po_reference,
                    "status": status,
                    "action_taken": env._decisions.get(inv.invoice_id, (None,))[0],
                })
            return json.dumps(result, indent=2)

        @mcp.tool
        def view_invoice(invoice_id: str) -> str:
            """
            View the full details of an invoice.

            Args:
                invoice_id: The invoice ID to view (e.g., 'INV-001')

            Returns:
                JSON with all invoice fields including line items.
            """
            if env._scenario is None:
                return json.dumps({"error": "Environment not initialised."})
            inv = next((i for i in env._scenario.invoices if i.invoice_id == invoice_id), None)
            if inv is None:
                return json.dumps({"error": f"Invoice {invoice_id!r} not found."})
            env._viewed_invoices.add(invoice_id)
            return json.dumps(inv.to_dict(), indent=2)

        @mcp.tool
        def view_purchase_order(po_id: str) -> str:
            """
            View the details of a purchase order.

            Args:
                po_id: The PO ID (e.g., 'PO-2026-001')

            Returns:
                JSON with PO fields including approved amounts and status.
                Returns error if PO does not exist (invoice references non-existent PO).
            """
            if env._scenario is None:
                return json.dumps({"error": "Environment not initialised."})
            po = env._scenario.purchase_orders.get(po_id)
            if po is None:
                return json.dumps({"error": f"Purchase order {po_id!r} not found in system."})
            env._viewed_pos.add(po_id)
            return json.dumps(po.to_dict(), indent=2)

        @mcp.tool
        def check_vendor_history(vendor_id: str) -> str:
            """
            Check a vendor's payment history, risk level, and watch-list status.

            Args:
                vendor_id: The vendor ID (e.g., 'V001')

            Returns:
                JSON with vendor risk level, transaction history, and any flags.
            """
            if env._scenario is None:
                return json.dumps({"error": "Environment not initialised."})
            vendor = env._scenario.vendors.get(vendor_id)
            if vendor is None:
                return json.dumps({"error": f"Vendor {vendor_id!r} not found."})
            env._viewed_vendors.add(vendor_id)
            return json.dumps(vendor.to_dict(), indent=2)

        @mcp.tool
        def approve_invoice(invoice_id: str, reason: str) -> str:
            """
            Approve an invoice for payment.

            Args:
                invoice_id: The invoice to approve.
                reason: Justification for approval (required, min 10 chars).

            Returns:
                JSON confirmation with reward signal.
            """
            return env._record_decision(invoice_id, "approve", reason)

        @mcp.tool
        def reject_invoice(invoice_id: str, reason: str) -> str:
            """
            Reject an invoice.

            Args:
                invoice_id: The invoice to reject.
                reason: Justification for rejection (required, min 10 chars).

            Returns:
                JSON confirmation with reward signal.
            """
            return env._record_decision(invoice_id, "reject", reason)

        @mcp.tool
        def flag_invoice(invoice_id: str, flag_type: str, reason: str) -> str:
            """
            Flag an invoice for human review.

            Args:
                invoice_id: The invoice to flag.
                flag_type: Category of flag. One of:
                    'duplicate', 'amount_mismatch', 'suspicious_vendor',
                    'line_item_mismatch', 'currency_mismatch', 'line_item_padding',
                    'other'
                reason: Justification for flagging.

            Returns:
                JSON confirmation with reward signal.
            """
            return env._record_decision(invoice_id, "flag", reason, flag_type=flag_type)

        @mcp.tool
        def request_clarification(invoice_id: str, question: str) -> str:
            """
            Request clarification from the vendor or internal team.

            Args:
                invoice_id: The invoice requiring clarification.
                question: Specific question to ask.

            Returns:
                JSON confirmation with reward signal.
            """
            return env._record_decision(invoice_id, "clarify", question)

        return mcp

    # ------------------------------------------------------------------
    # Decision recording + reward
    # ------------------------------------------------------------------

    def _record_decision(
        self,
        invoice_id: str,
        action: str,
        reason: str,
        flag_type: str | None = None,
    ) -> str:
        """Record a disposition decision and compute reward."""
        if self._scenario is None:
            return json.dumps({"error": "Environment not initialised."})

        inv = next((i for i in self._scenario.invoices if i.invoice_id == invoice_id), None)
        if inv is None:
            return json.dumps({"error": f"Invoice {invoice_id!r} not found."})

        # Already decided — penalise repeat
        if invoice_id in self._decisions:
            reward = REWARD_REPEAT_ACTION
            self._cumulative_reward += reward
            self._last_reward = reward
            return json.dumps({
                "status": "already_processed",
                "invoice_id": invoice_id,
                "reward": reward,
                "message": "This invoice was already processed. Avoid repeating actions.",
            })

        # Penalise if invoice was never viewed before deciding
        view_bonus = 0.0
        if invoice_id not in self._viewed_invoices:
            view_bonus += REWARD_SKIP_VIEW_PENALTY
        if inv.po_reference and inv.po_reference not in self._viewed_pos:
            view_bonus += REWARD_SKIP_VIEW_PENALTY * 0.5  # lighter penalty for skipping PO

        # Grade the decision
        result = self._grader.grade_decision(invoice_id, action, reason)
        raw_score = result["raw_score"]

        # Map to reward signal
        if result["action_correct"]:
            if result["reason_keyword_score"] >= 0.4:
                base_reward = REWARD_CORRECT_DECISION
            else:
                base_reward = REWARD_CORRECT_WEAK_REASON
        elif result["partial_match"]:
            base_reward = REWARD_PARTIAL_MATCH
        else:
            # Wrong decision — check if it's dangerously wrong
            gt_action = result["correct_action"]
            if action == "approve" and gt_action in ("reject", "flag"):
                base_reward = REWARD_DANGEROUS_APPROVAL
            else:
                base_reward = REWARD_WRONG_DECISION

        step_reward = round(base_reward + view_bonus, 4)
        self._cumulative_reward += step_reward
        self._last_reward = step_reward

        # Record decision
        self._decisions[invoice_id] = (action, reason)
        pending = len(self._scenario.invoices) - len(self._decisions)

        # Check done
        done = pending == 0

        return json.dumps({
            "status": "recorded",
            "invoice_id": invoice_id,
            "action": action,
            "reward": step_reward,
            "pending_invoices": pending,
            "done": done,
            "message": (
                f"Decision recorded. {pending} invoice(s) remaining. "
                + ("Episode complete!" if done else "")
            ),
        })

    # ------------------------------------------------------------------
    # OpenEnv interface
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_name: Optional[str] = None,
        **kwargs: Any,
    ) -> Observation:
        task = task_name or self._task_name
        self._task_name = task
        self._scenario = generate_scenario(task)
        self._grader = TaskGrader(task)
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)

        self._viewed_invoices = set()
        self._viewed_pos = set()
        self._viewed_vendors = set()
        self._decisions = {}
        self._last_actions = []
        self._cumulative_reward = 0.0
        self._last_reward = 0.0

        n = len(self._scenario.invoices)
        return Observation(
            done=False,
            reward=0.0,
            metadata={
                "status": "ready",
                "task": task,
                "task_description": get_task(task).description,
                "difficulty": get_task(task).difficulty,
                "pending_invoices": n,
                "message": (
                    f"Invoice Triage environment ready. Task: {task!r}. "
                    f"{n} invoices in the queue. "
                    f"Use list_invoices() to see the queue, then investigate and process each one."
                ),
            },
        )

    def _step_impl(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> Observation:
        """Handle non-MCP actions."""
        return Observation(
            done=False,
            reward=0.0,
            metadata={
                "error": (
                    f"Unknown action type: {type(action).__name__}. "
                    "Use MCP tools: list_invoices, view_invoice, approve_invoice, "
                    "reject_invoice, flag_invoice, request_clarification, "
                    "view_purchase_order, check_vendor_history."
                )
            },
        )

    def step(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> Observation:
        self._state.step_count += 1

        # Check if all invoices are processed already
        if self._scenario and len(self._decisions) == len(self._scenario.invoices):
            return self._build_final_observation(done=True)

        obs = super().step(action, timeout_s=timeout_s, **kwargs)

        # After the MCP call, rebuild observation with current state
        pending = (
            len(self._scenario.invoices) - len(self._decisions)
            if self._scenario else 0
        )
        done = pending == 0

        obs.reward = self._last_reward
        obs.done = done
        obs.metadata.update({
            "pending_invoices": pending,
            "processed_count": len(self._decisions),
            "cumulative_reward": self._cumulative_reward,
            "step": self._state.step_count,
        })
        if done:
            final = self._grader.compute_final_score(self._decisions, self._state.step_count)
            obs.metadata["final_score"] = final["final_score"]
            obs.metadata["summary"] = final

        return obs

    async def step_async(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> Observation:
        self._state.step_count += 1

        if self._scenario and len(self._decisions) == len(self._scenario.invoices):
            return self._build_final_observation(done=True)

        obs = await super().step_async(action, timeout_s=timeout_s, **kwargs)

        pending = (
            len(self._scenario.invoices) - len(self._decisions)
            if self._scenario else 0
        )
        done = pending == 0

        obs.reward = self._last_reward
        obs.done = done
        obs.metadata.update({
            "pending_invoices": pending,
            "processed_count": len(self._decisions),
            "cumulative_reward": self._cumulative_reward,
            "step": self._state.step_count,
        })
        if done:
            final = self._grader.compute_final_score(self._decisions, self._state.step_count)
            obs.metadata["final_score"] = final["final_score"]
            obs.metadata["summary"] = final

        return obs

    def _build_final_observation(self, done: bool = True) -> Observation:
        final = self._grader.compute_final_score(self._decisions, self._state.step_count)
        return Observation(
            done=done,
            reward=self._last_reward,
            metadata={
                "status": "episode_complete",
                "final_score": final["final_score"],
                "summary": final,
                "cumulative_reward": self._cumulative_reward,
            },
        )

    @property
    def state(self) -> State:
        extra: dict[str, Any] = {
            "task": self._task_name,
            "pending_invoices": (
                len(self._scenario.invoices) - len(self._decisions)
                if self._scenario else 0
            ),
            "processed_invoices": len(self._decisions),
            "cumulative_reward": self._cumulative_reward,
        }
        s = State(
            episode_id=self._state.episode_id,
            step_count=self._state.step_count,
        )
        for k, v in extra.items():
            setattr(s, k, v)
        return s
