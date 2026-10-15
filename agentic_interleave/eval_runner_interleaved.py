"""
Unified agentic evaluation runner.

Supports two loader families:

── JSON datasets (--eval-data-root points to eval_data/) ──────────────────────
  bc_vl_level1         BC-VL level-1 questions (judge)
  bc_vl_level2         BC-VL level-2 questions (judge)
  livevqa_level1       LiveVQA level-1 (judge)
  hle                  HLE expert QA (judge)
  simple_vqa           SimpleVQA mix (judge)
  simple_vqa_sample    SimpleVQA subset (judge)
  fvqa_test            FVQA test set (judge)
  infoseek_human       InfoSeek human eval (judge)
  infoseek_human_sub2k InfoSeek subset (judge)
  mmsearch             MMSearch end2end (judge)
  mmsearch_plus        MMSearch-Plus XOR-encrypted (judge)

── Legacy parquet/arrow datasets ───────────────────────────────────────────────
  bcvl          BC-VL News/Paper/Video benchmark
  livevqa       LiveVQA Dataset.parquet
  vdr           VDR-Bench-full.parquet (uses deepresearch_reward_fn)

All datasets run through DeepResearchWorkflow (multi-turn ReAct with
search + visit tools). Text search uses Serper (SERPER_API_KEY).
Visit uses Zhipu reader (ZHIPU_API_KEY).

Usage — JSON datasets:
  python eval_runner.py --dataset bc_vl_level1 \\
    --eval-data-root /path/to/eval_data

  python eval_runner.py --dataset infoseek_human \\
    --eval-data-root /path/to/eval_data --max-samples 200

Usage — legacy datasets:
  python eval_runner.py --dataset bcvl \\
    --bcvl-root /path/to/liveVQA_benchmarks

  python eval_runner.py --dataset vdr \\
    --vdr-parquet /path/to/VDR-Bench-full.parquet
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

sys.path.insert(0, str(Path(__file__).resolve().parent))          # bare modules: engines, data_loaders, rewards
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # package: agentic_interleave.*


class _Tee:
    """Duplicate writes to both a stream and a file."""

    def __init__(self, stream, path: Path):
        self._stream = stream
        self._file = path.open("w", encoding="utf-8", buffering=1)

    def write(self, data):
        self._stream.write(data)
        self._file.write(data)

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def close(self):
        self._file.close()

    def __getattr__(self, name):
        return getattr(self._stream, name)


from PIL import Image

from agentic_interleave.deepresearch_tools_async_executor import get_all_tools
from agentic_interleave.deepresearch_workflow import DeepResearchWorkflow
from agentic_interleave.deepresearch_agent import (
    DEEPRESEARCH_SYSTEM_PROMPT,
    DEEPRESEARCH_SYSTEM_PROMPT_SEARCH_VISIT,
)
# 这两个只在 vision 变体里存在；我们不用它们，但保留 alias 让下游 dict 查找不 KeyError。
DEEPRESEARCH_SYSTEM_PROMPT_SEARCH_VISIT_CONVERT = DEEPRESEARCH_SYSTEM_PROMPT_SEARCH_VISIT
DEEPRESEARCH_SYSTEM_PROMPT_ANSWER_GUIDED = DEEPRESEARCH_SYSTEM_PROMPT_SEARCH_VISIT
from rllm.engine.agent_workflow_engine import AgentWorkflowEngine
from engines import ThinkingOpenAIEngine as OpenAIEngine

# Engine adapters for closed-source baselines live in an extended rllm fork.
# The default `openai` engine works with any OpenAI-compatible endpoint.
try:
    from rllm.engine.rollout.claude_engine import ClaudeEngine
except ImportError:
    ClaudeEngine = None  # type: ignore[assignment]
try:
    from rllm.engine.rollout.gemini_engine import GeminiEngine
except ImportError:
    GeminiEngine = None  # type: ignore[assignment]
try:
    from rllm.engine.rollout.seed_engine import SeedEngine
except ImportError:
    SeedEngine = None  # type: ignore[assignment]
try:
    from rllm.engine.rollout.gpt_engine import GPTEngine
except ImportError:
    GPTEngine = None  # type: ignore[assignment]
try:
    from rllm.engine.rollout.kimi_engine import KimiEngine
except ImportError:
    KimiEngine = None  # type: ignore[assignment]
try:
    from rllm.engine.rollout.kimi_k3_engine import KimiK3Engine
except ImportError:
    KimiK3Engine = None  # type: ignore[assignment]
from rllm.rewards.reward_fn import deepresearch_reward_fn

from data_loaders import load_bcvl, load_livevqa, load_vdr, load_fvqa
from data_loaders import load_json_dataset, DATASET_JSON_FILES
from rewards.judge_reward import judge_reward_fn
from rewards.mmdr_3d_reward import mmdr_3d_reward_fn


# Datasets loaded from JSON files in eval_data/vqa_json/
_JSON_DATASETS = set(DATASET_JSON_FILES.keys())

# Datasets using judge_reward_fn (A/B/C grading)
_JUDGE_DATASETS = {
    "bc_vl_level1", "bc_vl_level2", "livevqa_level1",
    "hle", "hle_official", "simple_vqa", "simple_vqa_sample",
    "bcvl", "livevqa",
    "mmbrowsecomp",
    "mmsearch",
    "fvqa_test", "infoseek_test_sub_2k",
    "mmsearch_plus", "fvqa", "vdr", "vdr_testmini",
    "xhs-note-data",
    "xhs-note-data-en",
    "xhs-note-data-zh55",
}

# Datasets using 3D evaluation framework
_3D_EVAL_DATASETS = {
    "mmdr_singleimage",
}


# ---------------------- Data loading ---------------------- #


def load_tasks(args: argparse.Namespace) -> List[dict]:
    dataset = args.dataset.lower()

    # ── JSON datasets ────────────────────────────────────────────────────────
    if dataset in _JSON_DATASETS:
        if not args.eval_data_root:
            raise ValueError(
                f"--eval-data-root is required for JSON dataset '{dataset}'"
            )
        return load_json_dataset(
            dataset_name=dataset,
            eval_data_root=args.eval_data_root,
            max_samples=args.max_samples,
        )

    # ── Legacy parquet/arrow datasets ────────────────────────────────────────
    if dataset == "bcvl":
        splits = args.bcvl_splits.split(",") if args.bcvl_splits else None
        return load_bcvl(
            benchmark_root=args.bcvl_root,
            splits=splits,
            max_samples=args.max_samples,
        )

    if dataset == "livevqa":
        return load_livevqa(
            dataset_dir=args.livevqa_dir,
            max_samples=args.max_samples,
        )

    if dataset == "vdr":
        return load_vdr(
            parquet_path=args.vdr_parquet,
            max_samples=args.max_samples,
        )

    if dataset == "fvqa":
        return load_fvqa(
            parquet_path=args.fvqa_parquet,
            max_samples=args.max_samples,
        )

    all_choices = sorted(_JSON_DATASETS | {"bcvl", "livevqa", "vdr", "fvqa"})
    raise ValueError(f"Unknown dataset: {dataset}. Choose from: {all_choices}")


def _apply_skip(tasks: List[dict], args: argparse.Namespace) -> List[dict]:
    skip = getattr(args, "skip_samples", 0) or 0
    if skip > 0:
        tasks = tasks[skip:]
    return tasks


def pick_reward_fn(dataset: str):
    """Return the reward function appropriate for this dataset."""
    if dataset in _3D_EVAL_DATASETS:
        return mmdr_3d_reward_fn
    if dataset in _JUDGE_DATASETS:
        return judge_reward_fn
    # vdr — deepresearch_reward_fn (exact-match + judge fallback)
    return deepresearch_reward_fn


# ---------------------- Rollout engine ---------------------- #


def build_rollout_engine(args: argparse.Namespace):
    sampling_params: Dict[str, Any] = {
        "temperature": args.temperature,
        "top_p": args.top_p,
    }
    if args.max_tokens is not None:
        sampling_params["max_tokens"] = args.max_tokens
    if args.seed is not None:
        sampling_params["seed"] = args.seed

    engine_type = getattr(args, "engine_type", "openai")
    _optional_cls = {
        "claude": ClaudeEngine, "gemini": GeminiEngine, "seed": SeedEngine,
        "gpt": GPTEngine, "kimi": KimiEngine, "kimi_k3": KimiK3Engine,
    }.get(engine_type)
    if engine_type != "openai" and _optional_cls is None:
        raise SystemExit(
            f"--engine-type {engine_type} requires the extended rllm engine adapters; "
            "use --engine-type openai for any OpenAI-compatible endpoint."
        )

    if engine_type == "claude":
        api_key = os.getenv("CLAUDE_API_KEY", "")
        base_url = os.getenv(
            "CLAUDE_BASE_URL",
            "http://localhost:8000/llmratelimit/v3/claude",
        )
        cookie = os.getenv("CLAUDE_COOKIE", "")
        default_headers: Dict[str, str] = {
            "X-Adapter-Source": "notevqa-eval",
            "X-Adapter-Scenario": "agentic-interleave",
            "X-Adapter-Source-Version": "0.0.18",
        }
        if cookie:
            default_headers["Cookie"] = cookie

        eval_data_local_root = getattr(args, "eval_data_root", None) or os.getenv(
            "EVAL_DATA_LOCAL_ROOT", ""
        )

        return ClaudeEngine(
            model=args.model,
            api_key=api_key,
            base_url=base_url,
            default_headers=default_headers,
            sampling_params=sampling_params,
            eval_data_local_root=eval_data_local_root,
        )

    if engine_type == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "")
        base_url = os.getenv(
            "GEMINI_BASE_URL",
            "http://localhost:8000/openai/google/v1",
        )

        eval_data_local_root = getattr(args, "eval_data_root", None) or os.getenv(
            "EVAL_DATA_LOCAL_ROOT", ""
        )

        return GeminiEngine(
            model=args.model,
            api_key=api_key,
            base_url=base_url,
            sampling_params=sampling_params,
            eval_data_local_root=eval_data_local_root,
        )

    if engine_type == "seed":
        api_key = os.getenv(
            "SEED_API_KEY",
            "",
        )
        base_url = os.getenv(
            "SEED_BASE_URL",
            "http://localhost:8000/openai/doubao/responses",
        )

        eval_data_local_root = getattr(args, "eval_data_root", None) or os.getenv(
            "EVAL_DATA_LOCAL_ROOT", ""
        )

        return SeedEngine(
            model=args.model,
            api_key=api_key,
            base_url=base_url,
            sampling_params=sampling_params,
            eval_data_local_root=eval_data_local_root,
        )

    if engine_type == "gpt":
        api_key = os.getenv(
            "GPT_API_KEY",
            "",
        )
        base_url = os.getenv(
            "GPT_API_BASE",
            "http://localhost:8000/openai",
        )
        api_version = os.getenv(
            "GPT_API_VERSION",
            "2024-12-01-preview",
        )

        return GPTEngine(
            model=args.model,
            api_key=api_key,
            base_url=base_url,
            api_version=api_version,
            sampling_params=sampling_params,
        )

    if engine_type == "kimi":
        api_key = os.getenv("KIMI_API_KEY", "")
        base_url = os.getenv(
            "KIMI_BASE_URL",
            "http://localhost:21234/v1",
        )
        model = os.getenv("KIMI_MODEL", args.model)

        eval_data_local_root = getattr(args, "eval_data_root", None) or os.getenv(
            "EVAL_DATA_LOCAL_ROOT", ""
        )

        return KimiEngine(
            model=model,
            api_key=api_key,
            base_url=base_url,
            sampling_params=sampling_params,
            eval_data_local_root=eval_data_local_root,
        )

    if engine_type == "kimi_k3":
        # 优先级：KIMI_K3_* env > args.base_url/model/api_key（来自 QA_*）> 硬编码默认
        api_key = os.getenv("KIMI_K3_API_KEY") or (args.api_key if args.api_key != "EMPTY" else "")
        base_url = (
            os.getenv("KIMI_K3_BASE_URL")
            or args.base_url
            or "http://localhost:21234/v1"
        )
        model = os.getenv("KIMI_K3_MODEL") or args.model or "Kimi-K3"
        reasoning_effort = os.getenv("KIMI_K3_REASONING_EFFORT", "high")

        eval_data_local_root = getattr(args, "eval_data_root", None) or os.getenv(
            "EVAL_DATA_LOCAL_ROOT", ""
        )

        return KimiK3Engine(
            model=model,
            api_key=api_key,
            base_url=base_url,
            reasoning_effort=reasoning_effort,
            sampling_params=sampling_params,
            eval_data_local_root=eval_data_local_root,
        )

    extra_headers = {"api-key": args.api_key} if args.api_key != "EMPTY" else None
    return OpenAIEngine(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        extra_headers=extra_headers,
        sampling_params=sampling_params,
    )


# ---------------------- Serialization ---------------------- #


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, Image.Image):
        return {"type": "PIL.Image", "size": obj.size}
    if isinstance(obj, bytes):
        return f"<bytes:{len(obj)}>"
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def episode_to_dict(ep) -> Dict[str, Any]:
    trajectories = []
    for tr in ep.trajectories or []:
        steps = []
        for st in tr.steps or []:
            action_val = getattr(st.action, "action", st.action)
            steps.append({
                "chat_completions": _sanitize(st.chat_completions),
                "model_response": _sanitize(st.model_response),
                "action": _sanitize(action_val),
                "observation": _sanitize(st.observation),
                "reward": st.reward,
            })
        trajectories.append({
            "name": tr.name,
            "reward": tr.reward,
            "info": _sanitize(getattr(tr, "info", {})),
            "steps": steps,
        })

    return {
        "id": ep.id,
        "task": _sanitize(ep.task),
        "termination_reason": ep.termination_reason.value if ep.termination_reason else None,
        "is_correct": ep.is_correct,
        "metrics": _sanitize(ep.metrics),
        "info": _sanitize(ep.info),
        "trajectories": trajectories,
    }


# ---------------------- Metrics ---------------------- #


def compute_metrics(episodes: Iterable[Any], dataset: str) -> dict:
    episodes = list(episodes)
    total = len(episodes)
    correct = sum(1 for ep in episodes if getattr(ep, "is_correct", False))

    termination: Dict[str, int] = {}
    rewards: List[float] = []
    for ep in episodes:
        reason = ep.termination_reason.value if ep.termination_reason else "unknown"
        termination[reason] = termination.get(reason, 0) + 1
        if ep.trajectories:
            rewards.extend(tr.reward for tr in ep.trajectories if tr.reward is not None)

    metrics: Dict[str, Any] = {
        "dataset": dataset,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "termination_distribution": termination,
        "average_reward": sum(rewards) / len(rewards) if rewards else None,
    }

    def _get_grade(ep) -> str | None:
        info = ep.info or {}
        grade = (info.get("reward_metadata") or {}).get("grade")
        if grade not in ("A", "B", "C"):
            grade = info.get("grade")
        if grade not in ("A", "B", "C") and ep.trajectories:
            grade = (ep.trajectories[-1].info or {}).get("grade")
        return grade if grade in ("A", "B", "C") else None

    def _grade_metrics(grade_counts: Dict[str, int]) -> dict:
        ab = grade_counts["A"] + grade_counts["B"]
        abc = ab + grade_counts["C"]
        return {
            "grades": grade_counts,
            "accuracy_AB": grade_counts["A"] / ab if ab else 0.0,
            "accuracy_ABC": grade_counts["A"] / abc if abc else 0.0,
        }

    # All judge-scored datasets produce A/B/C grade metadata
    if dataset in _JUDGE_DATASETS:
        grade_counts: Dict[str, int] = {"A": 0, "B": 0, "C": 0}
        for ep in episodes:
            g = _get_grade(ep)
            if g:
                grade_counts[g] += 1
        metrics.update(_grade_metrics(grade_counts))

    if dataset in _3D_EVAL_DATASETS:
        gen_scores: List[float] = []
        evi_scores: List[float] = []
        mm_scores: List[float] = []
        vef_scores: List[float] = []
        final_scores: List[float] = []
        for ep in episodes:
            rm = (ep.info or {}).get("reward_metadata") or {}
            if "FINAL_MMDR" in rm:
                gen_scores.append(rm.get("GEN_score", 0.0))
                evi_scores.append(rm.get("EVI_score", 0.0))
                mm_scores.append(rm.get("MM_score", 0.0))
                vef = rm.get("VEF_score")
                vef_scores.append(float(vef) if vef is not None else 0.0)
                final_scores.append(rm.get("FINAL_MMDR", 0.0))
        n = len(final_scores)
        if n:
            metrics.update({
                "mmdr": {
                    "n_scored": n,
                    "avg_GEN_score":  round(sum(gen_scores) / n, 4),
                    "avg_EVI_score":  round(sum(evi_scores) / n, 4),
                    "avg_MM_score":   round(sum(mm_scores)  / n, 4),
                    "avg_VEF_score":  round(sum(vef_scores) / n, 4),
                    "avg_FINAL_MMDR": round(sum(final_scores) / n, 4),
                    "accuracy_at_70": round(sum(1 for s in final_scores if s >= 70.0) / n, 4),
                }
            })

    return metrics


def save_outputs(episodes: List[Any], metrics: dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    ep_path = output_dir / "episodes.jsonl"
    with ep_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(episode_to_dict(ep), ensure_ascii=False) + "\n")

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(episodes)} episodes to {ep_path}")
    print(f"Metrics: {json.dumps(metrics, indent=2, ensure_ascii=False)}")


def compute_metrics_from_jsonl(ep_path: Path, dataset: str) -> dict:
    """Compute metrics by reading episode dicts from jsonl — no Episode objects needed."""
    records = []
    with ep_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    total = len(records)
    correct = sum(1 for r in records if r.get("is_correct", False))

    termination: Dict[str, int] = {}
    rewards: List[float] = []
    for r in records:
        reason = r.get("termination_reason", "unknown")
        termination[reason] = termination.get(reason, 0) + 1
        for tr in r.get("trajectories", []):
            rw = tr.get("reward")
            if rw is not None:
                rewards.append(float(rw))

    metrics: Dict[str, Any] = {
        "dataset": dataset,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "termination_distribution": termination,
        "average_reward": sum(rewards) / len(rewards) if rewards else None,
    }

    if dataset in _JUDGE_DATASETS:
        grade_counts: Dict[str, int] = {"A": 0, "B": 0, "C": 0}
        for r in records:
            info = r.get("info") or {}
            grade = (info.get("reward_metadata") or {}).get("grade")
            if grade not in ("A", "B", "C"):
                grade = info.get("grade")
            if grade in ("A", "B", "C"):
                grade_counts[grade] += 1
        ab = grade_counts["A"] + grade_counts["B"]
        abc = ab + grade_counts["C"]
        metrics.update({
            "grades": grade_counts,
            "accuracy_AB": grade_counts["A"] / ab if ab else 0.0,
            "accuracy_ABC": grade_counts["A"] / abc if abc else 0.0,
        })

    if dataset in _3D_EVAL_DATASETS:
        gen_scores: List[float] = []
        evi_scores: List[float] = []
        mm_scores: List[float] = []
        vef_scores: List[float] = []
        final_scores: List[float] = []
        for r in records:
            rm = (r.get("info") or {}).get("reward_metadata") or {}
            if "FINAL_MMDR" in rm:
                gen_scores.append(rm.get("GEN_score", 0.0))
                evi_scores.append(rm.get("EVI_score", 0.0))
                mm_scores.append(rm.get("MM_score", 0.0))
                vef = rm.get("VEF_score")
                vef_scores.append(float(vef) if vef is not None else 0.0)
                final_scores.append(rm.get("FINAL_MMDR", 0.0))
        n = len(final_scores)
        if n:
            metrics.update({
                "mmdr": {
                    "n_scored": n,
                    "avg_GEN_score":   round(sum(gen_scores) / n, 4),
                    "avg_EVI_score":   round(sum(evi_scores) / n, 4),
                    "avg_MM_score":    round(sum(mm_scores)  / n, 4),
                    "avg_VEF_score":   round(sum(vef_scores) / n, 4),
                    "avg_FINAL_MMDR":  round(sum(final_scores) / n, 4),
                    "accuracy_at_70":  round(sum(1 for s in final_scores if s >= 70.0) / n, 4),
                }
            })

    # Aggregate per-tool call stats across all episodes
    agg: Dict[str, Dict[str, int]] = {}
    for r in records:
        ts = (r.get("info") or {}).get("tool_stats") or {}
        for tool_name, s in ts.items():
            if tool_name not in agg:
                agg[tool_name] = {"total": 0, "cache_hits": 0}
            agg[tool_name]["total"] += s.get("total", 0)
            agg[tool_name]["cache_hits"] += s.get("cache_hits", 0)
    if agg:
        tool_stats_metrics: Dict[str, Any] = {}
        for tool_name, s in agg.items():
            t, h = s["total"], s["cache_hits"]
            tool_stats_metrics[tool_name] = {
                "total_calls": t,
                "total_cache_hits": h,
                "hit_rate": round(h / t, 4) if t > 0 else 0.0,
            }
        metrics["tool_stats"] = tool_stats_metrics

    return metrics


# ---------------------- Arg parsing ---------------------- #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified agentic eval runner")

    _all_datasets = sorted(
        _JSON_DATASETS | {"bcvl", "livevqa", "vdr", "fvqa"}
    )

    # Dataset selection
    parser.add_argument(
        "--dataset", required=True,
        choices=_all_datasets,
        metavar="DATASET",
        help=f"Dataset to evaluate. Choices: {_all_datasets}"
    )

    # JSON dataset root (eval_data/ directory)
    parser.add_argument(
        "--eval-data-root", default=None,
        help=(
            "Path to eval_data/ directory. Required for JSON datasets: "
            + ", ".join(sorted(_JSON_DATASETS))
        )
    )

    # BC-VL specific
    parser.add_argument(
        "--bcvl-root", default=None,
        help="Path to liveVQA_benchmarks/ directory (required for bcvl)"
    )
    parser.add_argument(
        "--bcvl-splits", default=None,
        help="Comma-separated splits: News,Paper,Video (default: all)"
    )

    # LiveVQA specific
    parser.add_argument(
        "--livevqa-dir", default=None,
        help="Path to LiveVQA/dataset/ directory (required for livevqa)"
    )

    # VDR specific
    parser.add_argument(
        "--vdr-parquet", default=None,
        help="Path to VDR-Bench-full.parquet (required for vdr)"
    )

    # FVQA specific
    parser.add_argument(
        "--fvqa-parquet", default=None,
        help="Path to fvqa_test.parquet or fvqa_train.parquet (required for fvqa)"
    )

    # Common data args
    parser.add_argument("--max-samples", type=int, default=None, help="Cap total tasks")
    parser.add_argument("--skip-samples", type=int, default=0, help="Skip the first N tasks (for resuming interrupted runs)")

    # System prompt
    parser.add_argument(
        "--system-prompt", default="search_visit_convert",
        choices=["default", "search_visit", "search_visit_convert", "answer_guided"],
        help=(
            "System prompt variant: "
            "'search_visit_convert' (default) = search + visit with verification & convergence rules; "
            "'search_visit' = search + visit only; "
            "'default' = search + visit + image_search + PythonInterpreter; "
            "'answer_guided' = same tools as search_visit_convert but with the ground-truth answer "
            "injected as a soft reference (for MMSummary trajectory collection)."
        ),
    )

    # Model / rollout
    parser.add_argument(
        "--model", default=os.getenv("QA_MODEL", "Qwen3-VL-8B-Instruct"),
        help="Model name served by vLLM"
    )
    parser.add_argument(
        "--base-url", default=os.getenv("QA_BASE_URL", "http://localhost:8001/v1"),
        help="OpenAI-compatible base URL for QA model"
    )
    parser.add_argument(
        "--api-key", default=os.getenv("QA_API_KEY", "EMPTY"),
        help="API key (use EMPTY for local vLLM)"
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=None)
    _seed_env = os.getenv("QA_SEED")
    parser.add_argument("--seed", type=int, default=int(_seed_env) if _seed_env else None,
                        help="Sampling seed passed to the model (env: QA_SEED)")

    # Execution
    parser.add_argument("--parallel-tasks", type=int, default=5)
    parser.add_argument("--retry-limit", type=int, default=1)
    parser.add_argument("--output-dir", default="./outputs")

    # Search engine selection
    parser.add_argument(
        "--search-engine", default="google",
        choices=["google", "bing"],
        help=(
            "Text search backend: 'google' uses Serper (SERPER_API_KEY required); "
            "'bing' uses the internal Bing proxy (BING_ACCESS_KEY required). "
            "File-system cache (SEARCH_CACHE_DIR) is only used for Google."
        ),
    )

    # Rollout engine selection
    parser.add_argument(
        "--engine-type", default="openai",
        choices=["openai", "claude", "gemini", "seed", "gpt", "kimi", "kimi_k3"],
        help=(
            "Rollout engine: "
            "'openai' (default) uses OpenAI-compatible API (vLLM); "
            "'claude' uses Anthropic Claude via CLAUDE_API_KEY / CLAUDE_BASE_URL / CLAUDE_COOKIE env vars; "
            "'gemini' uses Google Gemini via GEMINI_API_KEY / GEMINI_BASE_URL env vars; "
            "'seed' uses Doubao Seed via SEED_API_KEY / SEED_BASE_URL env vars; "
            "'gpt' uses GPT via GPT_API_KEY / GPT_API_BASE / GPT_API_VERSION env vars; "
            "'kimi' uses Moonshot Kimi via KIMI_API_KEY / KIMI_BASE_URL env vars; "
            "'kimi_k3' uses Kimi-K3 (reasoning model) via KIMI_K3_API_KEY / KIMI_K3_BASE_URL / KIMI_K3_MODEL / KIMI_K3_REASONING_EFFORT env vars. "
            "All models read images from local disk (eval_data_local_root) as base64."
        ),
    )

    return parser.parse_args()


# ---------------------- Main ---------------------- #


async def main():
    args = parse_args()

    # Create output directory early so all stdout is captured in run.log
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = args.model.replace("/", "_")
    output_dir = Path(args.output_dir) / model_name / f"{args.dataset}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    _tee = _Tee(sys.stdout, output_dir / "run.log")
    sys.stdout = _tee
    try:
        await _main(args, output_dir)
    finally:
        sys.stdout = _tee._stream
        _tee.close()


async def _main(args, output_dir: Path):
    # Check required API keys
    if args.search_engine == "google":
        serper_key = os.getenv("SERPER_API_KEY") or os.getenv("SERP_API_KEY")
        if not serper_key:
            raise EnvironmentError(
                "SERPER_API_KEY is not set. Text search (google.serper.dev) will fail.\n"
                "Export it first:  export SERPER_API_KEY=<your_key>"
            )
    elif args.search_engine == "bing":
        if not os.getenv("BING_ACCESS_KEY"):
            raise EnvironmentError(
                "BING_ACCESS_KEY is not set. Bing web search will fail.\n"
                "Export it first:  export BING_ACCESS_KEY=<your_key>"
            )

    if not os.getenv("ZHIPU_API_KEY"):
        import logging as _logging
        _logging.warning(
            "ZHIPU_API_KEY is not set. Zhipu reader fallback will be disabled; "
            "Jina reader will be used as the sole visit backend."
        )

    engine_type = getattr(args, "engine_type", "openai")
    if engine_type == "claude":
        if not os.getenv("CLAUDE_API_KEY"):
            raise EnvironmentError(
                "CLAUDE_API_KEY is not set. Claude engine will fail.\n"
                "Export it first:  export CLAUDE_API_KEY=<your_key>"
            )
        print(f"Using Claude engine: model={args.model}")
    elif engine_type == "gemini":
        if not os.getenv("GEMINI_API_KEY"):
            raise EnvironmentError(
                "GEMINI_API_KEY is not set. Gemini engine will fail.\n"
                "Export it first:  export GEMINI_API_KEY=<your_key>"
            )
        print(f"Using Gemini engine: model={args.model}")
    elif engine_type == "seed":
        print(f"Using Seed engine: model={args.model}")
    elif engine_type == "gpt":
        print(f"Using GPT engine: model={args.model}")
    elif engine_type == "kimi":
        print(f"Using Kimi engine: model={args.model}")
    elif engine_type == "kimi_k3":
        print(f"Using Kimi-K3 engine: model={args.model} (reasoning model)")

    tasks = load_tasks(args)
    tasks = _apply_skip(tasks, args)
    if not tasks:
        raise ValueError("No tasks loaded. Check dataset path and arguments.")
    print(f"Loaded {len(tasks)} tasks from dataset={args.dataset}")

    print(f"Using search engine: {args.search_engine}")
    tools = get_all_tools(search_engine=args.search_engine)

    # System prompt selection
    _SYSTEM_PROMPTS = {
        "default": DEEPRESEARCH_SYSTEM_PROMPT,
        "search_visit": DEEPRESEARCH_SYSTEM_PROMPT_SEARCH_VISIT,
        "search_visit_convert": DEEPRESEARCH_SYSTEM_PROMPT_SEARCH_VISIT_CONVERT,
        "answer_guided": DEEPRESEARCH_SYSTEM_PROMPT_ANSWER_GUIDED,
    }
    system_prompt = _SYSTEM_PROMPTS[args.system_prompt]
    print(f"Using system prompt: {args.system_prompt}")

    reward_fn = pick_reward_fn(args.dataset)
    rollout_engine = build_rollout_engine(args)

    workflow_engine = AgentWorkflowEngine(
        workflow_cls=DeepResearchWorkflow,
        workflow_args={"tools": tools, "reward_function": reward_fn, "system_prompt": system_prompt},
        rollout_engine=rollout_engine,
        n_parallel_tasks=args.parallel_tasks,
        retry_limit=args.retry_limit,
    )

    print(f"Running DeepResearch evaluation: {len(tasks)} tasks, {args.parallel_tasks} parallel")
    ep_path = output_dir / "episodes.jsonl"
    ep_file = ep_path.open("w", encoding="utf-8")

    def _on_episode(ep):
        ep_file.write(json.dumps(episode_to_dict(ep), ensure_ascii=False) + "\n")
        ep_file.flush()

    try:
        await workflow_engine.execute_tasks(tasks, episode_callback=_on_episode)
    finally:
        ep_file.close()

    metrics = compute_metrics_from_jsonl(ep_path, args.dataset)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Metrics: {json.dumps(metrics, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    asyncio.run(main())
