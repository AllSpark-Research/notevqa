"""
FVQA (MMSearch-R1) dataset loader.

Parquet schema:
  data_id        - str, unique ID (e.g. "fvqa_test_0")
  prompt         - np.ndarray of {content: str, role: str}
  images         - np.ndarray of {bytes: bytes, path: str|None}
  image_urls     - str | None
  reward_model   - {ground_truth: str, candidate_answers: str (JSON list), style: str}
  data_source    - str ("mmsearch_r1/fvqa_test" or "mmsearch_r1/fvqa_train")

Evaluation: judge_reward_fn (A/B/C grading).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List, Optional

from PIL import Image


def load_fvqa(
    parquet_path: str,
    max_samples: Optional[int] = None,
    split: str = "test",
) -> List[dict]:
    """
    Load FVQA dataset from a parquet file.

    Args:
        parquet_path: Path to fvqa_test.parquet or fvqa_train.parquet.
                      If a directory is given, loads fvqa_{split}.parquet inside.
        max_samples:  Cap on total tasks returned.
        split:        "test" or "train" — only used when parquet_path is a directory.

    Returns:
        List of task dicts compatible with the unified eval schema:
          {id, question, answer, images, ground_truth_list, dataset}
    """
    import pandas as pd

    path = Path(parquet_path)
    if path.is_dir():
        path = path / f"fvqa_{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"FVQA parquet not found: {path}")

    df = pd.read_parquet(path)
    if max_samples is not None:
        df = df.iloc[:max_samples]

    tasks = []
    for _, row in df.iterrows():
        # --- question text ---
        # prompt is an array of {content, role}; take the first user message
        prompt_arr = row["prompt"]
        question = ""
        if prompt_arr is not None and len(prompt_arr) > 0:
            for msg in prompt_arr:
                if isinstance(msg, dict):
                    content = msg.get("content", "")
                else:
                    content = getattr(msg, "content", "")
                if content:
                    question = str(content)
                    break

        # Append standard search-style instruction (same as MMSearch-Plus)
        question = question + "\nAnswer the question using a single word or short phrase."

        # --- images ---
        pil_images = []
        img_arr = row.get("images")
        if img_arr is not None and len(img_arr) > 0:
            for img_item in img_arr:
                raw = None
                if isinstance(img_item, dict):
                    raw = img_item.get("bytes")
                elif hasattr(img_item, "bytes"):
                    raw = img_item.bytes
                if raw and isinstance(raw, (bytes, bytearray)):
                    try:
                        pil_images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
                    except Exception:
                        pass

        # --- answer / ground truth ---
        reward_model = row.get("reward_model") or {}
        if isinstance(reward_model, dict):
            ground_truth = str(reward_model.get("ground_truth", ""))
            ca_raw = reward_model.get("candidate_answers", "[]") or "[]"
        else:
            # struct-style access
            ground_truth = str(getattr(reward_model, "ground_truth", ""))
            ca_raw = getattr(reward_model, "candidate_answers", "[]") or "[]"

        try:
            candidate_answers = json.loads(ca_raw) if isinstance(ca_raw, str) else list(ca_raw)
        except Exception:
            candidate_answers = []

        # Build ground_truth_list: primary GT + any candidates
        ground_truth_list = [ground_truth] if ground_truth else []
        for ca in candidate_answers:
            ca_str = str(ca).strip()
            if ca_str and ca_str not in ground_truth_list:
                ground_truth_list.append(ca_str)

        tasks.append({
            "id": str(row.get("data_id", f"fvqa_{len(tasks)}")),
            "question": question,
            "answer": ground_truth,
            "images": pil_images,
            "ground_truth_list": ground_truth_list,
            "dataset": "fvqa",
            # extra metadata (not used by reward, available in ep.task)
            "data_source": str(row.get("data_source", "")),
            "image_urls": row.get("image_urls"),
        })

    return tasks
