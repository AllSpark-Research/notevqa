"""
Rerank reward for MMSearch rerank subtask.

The model outputs a JSON with keys valid/not_sure/invalid (lists of indices 0-7).
We compare against ground truth labels and compute a weighted accuracy score,
matching the original MMSearch scoring logic.
"""

from __future__ import annotations

import json
import re
from typing import Any

from rllm.rewards.reward_types import RewardOutput

# Weights: valid websites matter most
_LABEL_WEIGHTS = {"valid": 1.0, "not_sure": 0.5, "invalid": 0.0}


def _extract_prediction(action: Any) -> str:
    from rllm.agents.agent import Action
    if isinstance(action, Action):
        raw = action.action if isinstance(action.action, str) else str(action.action)
    else:
        raw = str(action) if action is not None else ""
    if "<answer>" in raw and "</answer>" in raw:
        raw = raw.split("<answer>")[1].split("</answer>")[0]
    return raw.strip()


def _parse_rerank_output(text: str) -> dict[str, list[int]]:
    """Try to parse JSON from model output. Returns {valid, not_sure, invalid}."""
    empty = {"valid": [], "not_sure": [], "invalid": []}
    if not text:
        return empty

    # try to find JSON block
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return empty

    try:
        parsed = json.loads(match.group())
        result = {}
        for key in ("valid", "not_sure", "invalid"):
            val = parsed.get(key, [])
            result[key] = [int(x) for x in val if str(x).isdigit() or isinstance(x, int)]
        return result
    except Exception:
        return empty


def _rerank_score(pred: dict, gt_valid: list, gt_not_sure: list, gt_invalid: list) -> float:
    """
    For each of the 8 websites, assign a score based on whether the model
    correctly classified it. Valid=1.0, not_sure=0.5, invalid=0.0.
    Score = mean absolute difference from ground truth weight.
    """
    gt_map = {}
    for i in gt_valid:
        gt_map[i] = 1.0
    for i in gt_not_sure:
        gt_map[i] = 0.5
    for i in gt_invalid:
        gt_map[i] = 0.0

    pred_map = {}
    for i in pred.get("valid", []):
        pred_map[i] = 1.0
    for i in pred.get("not_sure", []):
        pred_map[i] = 0.5
    for i in pred.get("invalid", []):
        pred_map[i] = 0.0

    all_indices = set(gt_map.keys()) | set(pred_map.keys())
    if not all_indices:
        return 0.0

    total = 0.0
    for i in all_indices:
        gt_w = gt_map.get(i, 0.0)
        pred_w = pred_map.get(i, 0.0)
        # reward = 1 - |gt - pred| (higher is better)
        total += 1.0 - abs(gt_w - pred_w)

    return total / len(all_indices)


def rerank_reward_fn(task_info: dict, action: Any) -> RewardOutput:
    """
    Rerank reward for MMSearch rerank subtask.

    task_info must contain:
      gt_valid:    list[int]
      gt_not_sure: list[int]
      gt_invalid:  list[int]
    """
    pred_text = _extract_prediction(action)
    pred = _parse_rerank_output(pred_text)

    gt_valid = task_info.get("gt_valid", [])
    gt_not_sure = task_info.get("gt_not_sure", [])
    gt_invalid = task_info.get("gt_invalid", [])

    score = _rerank_score(pred, gt_valid, gt_not_sure, gt_invalid)

    return RewardOutput(
        reward=score,
        is_correct=score >= 0.8,
        metadata={
            "rerank_score": score,
            "pred_valid": pred.get("valid", []),
            "pred_not_sure": pred.get("not_sure", []),
            "pred_invalid": pred.get("invalid", []),
        },
    )
