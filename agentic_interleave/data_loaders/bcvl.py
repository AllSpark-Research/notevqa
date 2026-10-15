"""
BC-VL dataset loader.

Reads News / Paper / Video benchmark.json files and converts each QA entry
into the unified task schema: {id, question, answer, images}.

BC-VL benchmark.json schema per item:
  id, img_path, level1_qa, level2_qa
  level*_qa: {question, question_type, options, Ground_Truth, Ground_Truth_List, img_path}

Image directories (relative to benchmark.json):
  News   → News_imgs/<filename>
  Paper  → Paper_images/<arxiv_id>/<filename>
  Video  → Video_images/<filename>
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List


_BENCHMARK_DIRS = {
    "News": "News",
    "Paper": "Paper",
    "Video": "Video",
}

_IMG_DIRS = {
    "News": "News_imgs",
    "Paper": "Paper_images",
    "Video": "Video_images",
}


def _load_image_bytes(img_path: Path) -> bytes | None:
    try:
        return img_path.read_bytes()
    except Exception:
        return None


def _qa_to_task(
    item_id: str,
    qa: dict,
    img_dir: Path,
    level: str,
) -> dict | None:
    question = qa.get("question", "").strip()
    if not question:
        return None

    ground_truth_list = qa.get("Ground_Truth_List", [])
    if isinstance(ground_truth_list, (list, tuple)) and ground_truth_list:
        answer = str(ground_truth_list[0])
    else:
        answer = str(qa.get("Ground_Truth", ""))

    if not answer:
        return None

    rel_img = qa.get("img_path", "")
    img_bytes = None
    if rel_img:
        img_bytes = _load_image_bytes(img_dir / rel_img)

    images: List[Any] = []
    if img_bytes is not None:
        images = [{"bytes": img_bytes}]

    return {
        "id": f"{item_id}_{level}",
        "question": question,
        "answer": answer,
        "images": images,
        # keep for judge-based scoring
        "ground_truth_list": list(ground_truth_list),
        "question_type": qa.get("question_type", ""),
        "dataset": "bcvl",
    }


def load_bcvl(
    benchmark_root: str | Path,
    splits: List[str] | None = None,
    max_samples: int | None = None,
    levels: List[str] | None = None,
) -> List[dict]:
    """
    Args:
        benchmark_root: path to liveVQA_benchmarks/ directory
        splits: subset of ["News", "Paper", "Video"], default all
        max_samples: cap total tasks
        levels: subset of ["level1", "level2"], default both
    """
    root = Path(benchmark_root)
    splits = splits or list(_BENCHMARK_DIRS.keys())
    levels = levels or ["level1", "level2"]

    tasks: List[dict] = []

    for split in splits:
        bench_file = root / _BENCHMARK_DIRS[split] / "benchmark.json"
        img_dir = root / _BENCHMARK_DIRS[split] / _IMG_DIRS[split]

        if not bench_file.exists():
            print(f"[bcvl] WARNING: {bench_file} not found, skipping {split}")
            continue

        with bench_file.open(encoding="utf-8") as f:
            data = json.load(f)

        for item in data:
            item_id = item.get("id", "")

            if "level1" in levels:
                qa1 = item.get("level1_qa")
                if qa1:
                    task = _qa_to_task(item_id, qa1, img_dir, "l1")
                    if task:
                        task["split"] = split
                        tasks.append(task)

            if "level2" in levels:
                qa2 = item.get("level2_qa")
                if qa2:
                    task = _qa_to_task(item_id, qa2, img_dir, "l2")
                    if task:
                        task["split"] = split
                        tasks.append(task)

            if max_samples and len(tasks) >= max_samples:
                return tasks[:max_samples]

    return tasks
