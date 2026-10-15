"""
F1 + Exact Match reward for MMSearch-Plus and MMSearch summarization/end2end.

Scores the model's final answer against all ground-truth answers, taking the max.
Also provides f1_and_judge_reward_fn which adds judge-based is_correct on top of F1/EM.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

from rllm.rewards.reward_types import RewardOutput

_JUDGE_FAILURE_STRINGS = (
    "no answer found after",
    "repetition response",
    "too many consecutive step errors",
    "repetition detected",
)


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(text.split())


def _f1(pred: str, gold: str) -> float:
    pred_tokens = _normalize(pred).split()
    gold_tokens = _normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _em(pred: str, gold: str) -> float:
    return 1.0 if _normalize(pred) == _normalize(gold) else 0.0


def _extract_prediction(action: Any) -> str:
    from rllm.agents.agent import Action
    if isinstance(action, Action):
        raw = action.action if isinstance(action.action, str) else str(action.action)
    else:
        raw = str(action) if action is not None else ""
    if "<answer>" in raw and "</answer>" in raw:
        raw = raw.split("<answer>")[1].split("</answer>")[0]
    return raw.strip()


def f1_reward_fn(task_info: dict, action: Any) -> RewardOutput:
    """
    F1-based reward. Used for MMSearch-Plus and MMSearch end2end/summarization.

    task_info must contain:
      ground_truth_list: list[str]  (all acceptable answers)
      answer: str                   (primary gold, fallback)
    """
    pred = _extract_prediction(action)
    gold_list = task_info.get("ground_truth_list") or [task_info.get("answer", "")]
    gold_list = [str(g) for g in gold_list if g]

    if not pred or not gold_list:
        return RewardOutput(reward=0.0, is_correct=False, metadata={"f1": 0.0, "em": 0.0})

    max_f1 = max(_f1(pred, g) for g in gold_list)
    max_em = max(_em(pred, g) for g in gold_list)

    return RewardOutput(
        reward=max_f1,
        is_correct=max_em == 1.0,
        metadata={"f1": max_f1, "em": max_em, "prediction": pred},
    )


async def f1_and_judge_reward_fn(task_info: dict, action: Any) -> RewardOutput:
    """
    Async F1/EM scores + judge-based is_correct.

    Keeps F1 as the reward value (continuous signal) and uses the judge
    to determine is_correct (A/B/C grading), matching judge_reward_fn semantics.
    Used for FVQA, MMSearch-Plus, and MMSearch end2end/summarization.

    task_info must contain:
      question          : str
      ground_truth_list : list[str]
      answer            : str  (fallback)
    """
    from rewards.judge_reward import _judge_grade_async

    pred = _extract_prediction(action)
    pred = re.sub(r"\*{1,3}(.*?)\*{1,3}", r"\1", pred).strip()

    gold_list = task_info.get("ground_truth_list") or [task_info.get("answer", "")]
    gold_list = [str(g) for g in gold_list if g]
    question = task_info.get("question", "")

    max_f1 = max((_f1(pred, g) for g in gold_list), default=0.0) if pred and gold_list else 0.0
    max_em = max((_em(pred, g) for g in gold_list), default=0.0) if pred and gold_list else 0.0

    if not pred or any(s in pred.lower() for s in _JUDGE_FAILURE_STRINGS):
        grade = "C"
        is_correct = False
    else:
        grade = await _judge_grade_async(question, gold_list, pred)
        is_correct = grade == "A"

    return RewardOutput(
        reward=max_f1,
        is_correct=is_correct,
        metadata={"f1": max_f1, "em": max_em, "grade": grade, "prediction": pred},
    )
