"""
Task definitions and grading logic for the Invoice Triage Environment.

Three tasks of increasing difficulty:
  1. basic_validation   — Easy    (5 invoices)
  2. anomaly_detection  — Medium  (8 invoices)
  3. complex_triage     — Hard    (12 invoices)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .generators import generate_scenario, Scenario, GroundTruth


# ---------------------------------------------------------------------------
# Grading helpers
# ---------------------------------------------------------------------------

def _keywords_matched(text: str, keywords: list[str]) -> float:
    """Return fraction of keywords found in text (case-insensitive)."""
    if not keywords:
        return 1.0
    text_lower = text.lower()
    matched = sum(1 for kw in keywords if kw.lower() in text_lower)
    return matched / len(keywords)


def _score_decision(
    action: str,
    reason: str,
    gt: GroundTruth,
    *,
    action_weight: float = 0.6,
    reason_weight: float = 0.4,
) -> float:
    """Score a single invoice decision (0.0 – 1.0)."""
    # Partial credit for close-but-wrong actions
    action_score = 0.0
    if action == gt.correct_action:
        action_score = 1.0
    elif _is_partial_match(action, gt.correct_action):
        # e.g., flagged instead of rejected — caught the anomaly at least
        action_score = 0.4

    kw_score = _keywords_matched(reason, gt.reasoning_keywords)

    return round(action_weight * action_score + reason_weight * kw_score, 4)


def _is_partial_match(predicted: str, correct: str) -> bool:
    """Flag → reject overlap, etc."""
    partial = {
        frozenset({"flag", "reject"}),
        frozenset({"flag", "clarify"}),
    }
    return frozenset({predicted, correct}) in partial


# ---------------------------------------------------------------------------
# Public task registry
# ---------------------------------------------------------------------------

@dataclass
class TaskConfig:
    name: str
    display_name: str
    description: str
    difficulty: str
    max_steps: int
    action_weight: float
    reason_weight: float


TASK_CONFIGS: dict[str, TaskConfig] = {
    "basic_validation": TaskConfig(
        name="basic_validation",
        display_name="Basic Invoice Validation",
        description=(
            "Process 5 invoices with clear-cut decisions: valid invoices, "
            "amount mismatches, duplicates, and missing POs."
        ),
        difficulty="easy",
        max_steps=25,
        action_weight=0.7,
        reason_weight=0.3,
    ),
    "anomaly_detection": TaskConfig(
        name="anomaly_detection",
        display_name="Anomaly Detection",
        description=(
            "Process 8 invoices with subtler issues: slight overcharges, "
            "watch-list vendors, expired POs, and line-item mismatches."
        ),
        difficulty="medium",
        max_steps=40,
        action_weight=0.6,
        reason_weight=0.4,
    ),
    "complex_triage": TaskConfig(
        name="complex_triage",
        display_name="Complex Multi-Factor Triage",
        description=(
            "Process 12 invoices with cascading dependencies: split invoices, "
            "currency mismatches, vendor spoofing, line-item padding, and partially "
            "fulfilled POs."
        ),
        difficulty="hard",
        max_steps=60,
        action_weight=0.5,
        reason_weight=0.5,
    ),
}

TASKS = list(TASK_CONFIGS.keys())


def get_task(name: str) -> TaskConfig:
    cfg = TASK_CONFIGS.get(name)
    if cfg is None:
        raise ValueError(f"Unknown task: {name!r}. Available: {TASKS}")
    return cfg


def get_all_task_names() -> list[str]:
    return TASKS


# ---------------------------------------------------------------------------
# Grader
# ---------------------------------------------------------------------------

class TaskGrader:
    """Evaluates agent decisions against ground truth for a given task."""

    def __init__(self, task_name: str):
        self.config = get_task(task_name)
        self.scenario: Scenario = generate_scenario(task_name)

    def grade_decision(
        self,
        invoice_id: str,
        action: str,
        reason: str,
    ) -> dict[str, Any]:
        """Grade a single decision. Returns score details dict."""
        gt = self.scenario.ground_truth.get(invoice_id)
        if gt is None:
            return {"score": 0.0, "error": f"Unknown invoice_id: {invoice_id}"}

        raw_score = _score_decision(
            action, reason, gt,
            action_weight=self.config.action_weight,
            reason_weight=self.config.reason_weight,
        )
        # Weight by invoice difficulty
        weighted_score = round(raw_score * gt.difficulty_weight, 4)
        # Clamp to 0-1 (difficulty_weight can push above 1 for correct answers)
        weighted_score = min(1.0, max(0.0, weighted_score))

        return {
            "invoice_id": invoice_id,
            "predicted_action": action,
            "correct_action": gt.correct_action,
            "action_correct": action == gt.correct_action,
            "partial_match": _is_partial_match(action, gt.correct_action),
            "reason_keyword_score": _keywords_matched(reason, gt.reasoning_keywords),
            "raw_score": raw_score,
            "weighted_score": weighted_score,
        }

    def compute_final_score(
        self,
        decisions: dict[str, tuple[str, str]],  # invoice_id → (action, reason)
        step_count: int,
    ) -> dict[str, Any]:
        """
        Compute final normalised score in [0.0, 1.0] for the full episode.

        decisions: {invoice_id: (action_taken, reason_given)}
        step_count: total steps taken
        """
        gt_ids = list(self.scenario.ground_truth.keys())
        total_weight = sum(
            min(1.0, self.scenario.ground_truth[i].difficulty_weight)
            for i in gt_ids
        )

        earned = 0.0
        per_invoice = {}
        for inv_id in gt_ids:
            if inv_id in decisions:
                action, reason = decisions[inv_id]
                result = self.grade_decision(inv_id, action, reason)
                earned += result["weighted_score"]
                per_invoice[inv_id] = result
            else:
                # Skipped invoice
                per_invoice[inv_id] = {
                    "invoice_id": inv_id,
                    "predicted_action": None,
                    "correct_action": self.scenario.ground_truth[inv_id].correct_action,
                    "action_correct": False,
                    "weighted_score": 0.0,
                    "skipped": True,
                }

        base_score = earned / total_weight if total_weight > 0 else 0.0

        # Step-efficiency bonus/penalty (±5%)
        optimal_steps = len(gt_ids) * 3  # ~3 steps per invoice (view + check + decide)
        if step_count <= optimal_steps:
            efficiency_bonus = 0.05
        elif step_count <= self.config.max_steps:
            over = step_count - optimal_steps
            max_over = self.config.max_steps - optimal_steps
            efficiency_bonus = -0.05 * (over / max_over)
        else:
            efficiency_bonus = -0.10  # Ran over budget

        final_score = round(min(1.0, max(0.0, base_score + efficiency_bonus)), 4)

        return {
            "task": self.config.name,
            "final_score": final_score,
            "base_score": round(base_score, 4),
            "efficiency_bonus": round(efficiency_bonus, 4),
            "total_invoices": len(gt_ids),
            "decisions_made": len(decisions),
            "correct_decisions": sum(1 for r in per_invoice.values()
                                      if r.get("action_correct", False)),
            "per_invoice": per_invoice,
        }
