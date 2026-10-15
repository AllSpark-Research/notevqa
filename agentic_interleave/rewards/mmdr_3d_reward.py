"""
MMDR reward function mirroring the official MMDeepResearch-Bench pipeline.

Strictly follows detail/worker.py:
  1. score_report()            → GEN (general_score) + EVI (evidence_score) + golden.json
  2. MM stage                  → only if GEN > 0 AND EVI > 0
  3. VEF (run_accuracy_check)  → only if ground_truth is non-empty
  4. _calc_final_score(GEN, EVI, MM, VEF_Score, weights=(2,3,3,2))
     - VEF_Score = 0.0 when no GT (weight still applied, contributing 0)
     - VEF_Score = 100.0 if raw_score >= 6, else 0.0

Judge LLM configured via:
  JUDGE_BASE_URL  / JUDGE_API_KEY / JUDGE_MODEL
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from rllm.rewards.reward_types import RewardConfig, RewardOutput

# ── Locate MMDeepResearch-Bench ───────────────────────────────────────────────
_BENCH_DIR = Path(__file__).resolve().parent.parent.parent / "MMDeepResearch-Bench"
if not _BENCH_DIR.exists():
    raise RuntimeError(f"MMDeepResearch-Bench not found at {_BENCH_DIR}")
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

# ── Wire judge to local vLLM (OpenAI-compatible) ─────────────────────────────
def _setup_judge_env() -> None:
    judge_base = os.getenv("JUDGE_BASE_URL", "http://localhost:8001/v1")
    judge_key  = os.getenv("JUDGE_API_KEY", "EMPTY")
    judge_model = os.getenv("JUDGE_MODEL", "Qwen3.5-35B-A3B")
    base_url = judge_base if judge_base.endswith("/") else judge_base + "/"
    os.environ.setdefault("MMDR_JUDGE_PROVIDER", "azure")
    os.environ.setdefault("MMDR_JUDGE_MODEL", judge_model)
    os.environ.setdefault("AZURE_OPENAI_BASE_URL", base_url)
    os.environ.setdefault("AZURE_OPENAI_API_KEY", judge_key)

_setup_judge_env()

# Patch frozen LLMConfig to pick up env vars
try:
    from detail.config import LLM as _LLM
    import dataclasses as _dc
    _dc.object.__setattr__(_LLM, "judge_provider", os.environ["MMDR_JUDGE_PROVIDER"])
    _dc.object.__setattr__(_LLM, "judge_model",    os.environ["MMDR_JUDGE_MODEL"])
except Exception:
    pass

# ── Load rules ────────────────────────────────────────────────────────────────
_RULES_PATH = _BENCH_DIR / "Rules.txt"
_RULES_TEXT = _RULES_PATH.read_text(encoding="utf-8") if _RULES_PATH.exists() else ""

# ── Task type → report_type mapping ──────────────────────────────────────────
_TYPE_TO_REPORT_TYPE: dict[str, str] = {
    "singleimage_research": "research",
}

# ── Official weights (GEN, EVI, MM, VEF) from cli.py default "2,3,3,2" ──────
_WEIGHTS = (2.0, 3.0, 3.0, 2.0)
_TOTAL_W = sum(_WEIGHTS)  # always 10.0


def _calc_final_score(gen: float, evi: float, mm: float, vef: float) -> float:
    """
    Weighted average matching worker.py _calc_final_score().
    VEF is always included (0.0 when no GT), denominator is always 10.
    """
    wg, we, wm, wv = _WEIGHTS
    if mm is None:
        mm = 0.0
    score = (wg * gen + we * evi + wm * mm + wv * vef) / _TOTAL_W
    return round(score, 3)


# ── Main reward function ──────────────────────────────────────────────────────

async def mmdr_3d_reward_fn(task_info: dict, action: Any) -> RewardOutput:
    """
    Full MMDR evaluation strictly matching worker.py pipeline:
      1. score_report()            → GEN + EVI + saves golden.json
      2. MM stage                  → only if GEN > 0 AND EVI > 0
      3. VEF (run_accuracy_check)  → only if ground_truth non-empty
      4. _calc_final_score with weights (2,3,3,2), denominator always 10
    """
    from rllm.agents.agent import Action

    if isinstance(action, Action):
        response = action.action if isinstance(action.action, str) else str(action.action)
    else:
        response = str(action) if action is not None else ""

    if "<answer>" in response and "</answer>" in response:
        response = response.split("<answer>")[1].split("</answer>")[0].strip()

    question     = task_info.get("question", "")
    task_type    = task_info.get("type", "singleimage_research")
    report_type  = _TYPE_TO_REPORT_TYPE.get(task_type, "research")
    question_id  = str(task_info.get("id", "unknown"))
    ground_truth = str(task_info.get("answer", "")).strip()

    if not response:
        return RewardOutput(
            reward=0.0,
            is_correct=False,
            metadata={
                "reason": "empty_response",
                "GEN_score": 0.0, "EVI_score": 0.0,
                "MM_score": 0.0,  "VEF_score": 0.0,
                "FINAL_MMDR": 0.0,
            },
        )

    loop = asyncio.get_running_loop()

    # ── Step 1: GEN + EVI (score_report saves golden.json) ───────────────────
    golden_dir = Path(tempfile.mkdtemp(prefix=f"mmdr_{question_id}_"))
    GEN = EVI = 0.0
    gen_detail = evi_detail = {}
    scores_raw: dict = {}
    try:
        from detail.scoring import score_report

        scores_raw = await loop.run_in_executor(
            None,
            lambda: score_report(
                report_text=response,
                rules_text=_RULES_TEXT,
                question_text=question,
                report_type=report_type,
                golden_path=str(golden_dir),
                question_id=question_id,
            ),
        )
        GEN = float(scores_raw.get("general_score", 0.0) or 0.0)
        EVI = float(scores_raw.get("evidence_score", 0.0) or 0.0)
        gen_detail = scores_raw.get("general", {})
        evi_detail = scores_raw.get("evidence", {})
    except Exception as e:
        print(f"[mmdr] score_report failed: {e}")

    # ── Step 2: MM stage — only if GEN > 0 AND EVI > 0 (matches worker.py) ──
    MM = 0.0
    mm_detail: dict = {"activated": False}
    if GEN > 0 and EVI > 0:
        golden_file = golden_dir / f"{question_id}.golden.json"
        if golden_file.exists():
            try:
                from detail.mm_stage import run_mm_stage_from_golden

                mm_work = golden_dir / "mm_work"
                mm_res = await loop.run_in_executor(
                    None,
                    lambda: run_mm_stage_from_golden(
                        golden_path=str(golden_file),
                        work_dir=str(mm_work),
                        max_items=12,
                    ),
                )
                mm_detail = mm_res
                val = mm_res.get("mm_score")
                if val is not None:
                    MM = float(val)
            except Exception as e:
                print(f"[mmdr] MM stage failed: {e}")
                mm_detail = {"activated": True, "error": str(e)}
        else:
            print(f"[mmdr] No golden.json for {question_id}, skipping MM stage")
    else:
        print(f"[mmdr] GEN={GEN:.1f} EVI={EVI:.1f} — skipping MM stage (gate: GEN>0 AND EVI>0)")

    # ── Step 3: VEF — only if ground_truth is non-empty (matches worker.py) ──
    # VEF_Score stays 0.0 when no GT; weight still applied in _calc_final_score
    VEF_Score = 0.0
    vef_detail: dict = {"skipped": True, "reason": "no_ground_truth"}
    if ground_truth:
        try:
            from detail.accuracy import run_accuracy_check

            acc_res = await loop.run_in_executor(
                None,
                lambda: run_accuracy_check(
                    provider=os.environ.get("MMDR_JUDGE_PROVIDER", "azure"),
                    model=os.environ.get("MMDR_JUDGE_MODEL", ""),
                    segment="ACADEMIC",
                    question=question,
                    gt=ground_truth,
                    report=response,
                    images=[],
                ),
            )
            vef_raw = int(acc_res.get("score", 0) or 0)
            VEF_Score = 100.0 if vef_raw >= 6 else 0.0
            vef_detail = acc_res
            vef_detail["VEF_Score"] = VEF_Score
        except Exception as e:
            print(f"[mmdr] VEF check failed: {e}")
            VEF_Score = 0.0
            vef_detail = {"error": str(e)}
    else:
        print(f"[mmdr] No ground truth for {question_id}, VEF_Score=0.0 (weight still applied)")

    # ── Step 4: Weighted FINAL (denominator always 10) ───────────────────────
    final = _calc_final_score(GEN, EVI, MM, VEF_Score)
    is_correct = final >= 70.0

    return RewardOutput(
        reward=final / 100.0,
        is_correct=is_correct,
        metadata={
            "GEN_score":  GEN,
            "EVI_score":  EVI,
            "MM_score":   MM,
            "VEF_score":  VEF_Score,
            "FINAL_MMDR": final,
            "weights":    {"GEN": _WEIGHTS[0], "EVI": _WEIGHTS[1],
                           "MM": _WEIGHTS[2], "VEF": _WEIGHTS[3]},
            "threshold":  70.0,
            "report_type": report_type,
            "has_ground_truth": bool(ground_truth),
            "gen_detail": gen_detail,
            "evi_detail": evi_detail,
            "mm_detail":  mm_detail,
            "vef_detail": vef_detail,
        },
    )
