"""
Unified JSON dataset loader for eval_data/vqa_json/*.json.

Images are served from OSS and passed as URL strings:
  https://example.com/eval_data/{image_path}

Supported datasets:
  judge_reward_fn (A/B/C grading):
    bc_vl_level1         - BC-VL level-1 (199 items)
    bc_vl_level2         - BC-VL level-2 (200 items)
    livevqa_level1       - LiveVQA level-1 (300 items)
    hle                  - HLE expert QA (302 items)
    simple_vqa           - SimpleVQA mix (1013 items)
    simple_vqa_sample    - SimpleVQA subset (300 items)

  judge_reward_fn (continued):
    fvqa_test            - FVQA test (1800 items)
    infoseek_human       - InfoSeek human (8931 items)
    infoseek_human_sub2k - InfoSeek human subset (2000 items)
    mmsearch             - MMSearch end2end (171 items)
    mmsearch_plus        - MMSearch-Plus XOR-encrypted (222 items)

  3D evaluation framework (GEN/EVI/MM):
    mmdr_singleimage     - MMDeepResearch-Bench single-image (35 items)

Unified JSON item schema (most datasets):
  question   : str
  image_path : str  (relative path, appended to OSS base URL)
  answers    : list[str]
  domain     : str  (optional)

MMSearch-Plus schema:
  question   : str  (base64 XOR-encrypted with canary "MMSearch-Plus")
  answer     : list[str]  (base64 XOR-encrypted)
  image_path : str  (not encrypted)
  subtask, category, difficulty, num_images, video_url, arxiv_id
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import List, Optional

OSS_BASE_URL = "https://example.com/eval_data/"

# ── XOR decryption (MMSearch-Plus) ──────────────────────────────────────────

_MMSEARCH_PLUS_CANARY = "MMSearch-Plus"


def _derive_key(password: str, length: int) -> bytes:
    key = hashlib.sha256(password.encode()).digest()
    return (key * (length // len(key))) + key[: length % len(key)]


def _decrypt_text(ciphertext_b64: str, password: str) -> str:
    if not ciphertext_b64:
        return ciphertext_b64
    try:
        encrypted = base64.b64decode(ciphertext_b64)
        key = _derive_key(password, len(encrypted))
        return bytes([a ^ b for a, b in zip(encrypted, key)]).decode("utf-8")
    except Exception:
        return ciphertext_b64


def _decrypt_mmsearch_plus(item: dict) -> dict:
    out = dict(item)
    for field in ("question", "video_url", "arxiv_id"):
        if out.get(field):
            out[field] = _decrypt_text(out[field], _MMSEARCH_PLUS_CANARY)
    raw_answer = out.get("answer")
    if isinstance(raw_answer, list):
        out["answer"] = [_decrypt_text(a, _MMSEARCH_PLUS_CANARY) for a in raw_answer if a]
    elif isinstance(raw_answer, str) and raw_answer:
        out["answer"] = [_decrypt_text(raw_answer, _MMSEARCH_PLUS_CANARY)]
    return out


# ── Dataset registry ─────────────────────────────────────────────────────────

# Datasets whose question/answer are XOR-encrypted
_ENCRYPTED_DATASETS = {"mmsearch_plus"}

# Map dataset name → JSON filename under vqa_json/
DATASET_JSON_FILES: dict[str, str] = {
    "bc_vl_level1":         "bc_vl_level1.json",
    "bc_vl_level2":         "bc_vl_level2.json",
    "fvqa_test":            "fvqa_test.json",
    "hle":                  "hle.json",
    "hle_official":         "hle_official.json",
    "infoseek_test_sub_2k": "infoseek_test_sub_2k.json",
    "livevqa":              "livevqa.json",
    "livevqa_level1":       "livevqa_level1.json",
    "mmbrowsecomp":         "mmbrowsecomp.json",
    "mmsearch":             "mmsearch.json",
    "mmsearch_plus":        "mmsearch_plus.json",
    "simple_vqa":           "simple_vqa.json",
    "simple_vqa_sample":    "simple_vqa_sample.json",
    "vdr":                  "vdr.json",
    "vdr_testmini":         "vdr_testmini.json",
    "mmdr_singleimage":     "mmdr_singleimage.json",
    "xhs-note-data":        "xhs-note-data.json",
    "xhs-note-data-en":     "xhs-note-data-en.json",
    "xhs-note-data-zh55":   "xhs-note-data-zh55.json",
}


# ── Main loader ───────────────────────────────────────────────────────────────

def load_json_dataset(
    dataset_name: str,
    eval_data_root: str | Path,
    max_samples: Optional[int] = None,
) -> List[dict]:
    """
    Load any unified-JSON dataset from eval_data_root/vqa_json/<file>.json.

    Images are not downloaded at load time; they are passed as OSS URL strings
    in the ``images`` list. The OpenAI engine handles them as ``image_url``
    content blocks when sending requests to the VLM.

    Args:
        dataset_name:   One of DATASET_JSON_FILES keys.
        eval_data_root: Path to the eval_data/ directory (used only to find
                        the JSON file; images come from OSS, not this path).
        max_samples:    Cap on total tasks returned.

    Returns:
        List of task dicts compatible with the unified eval schema:
          {id, question, answer, images, ground_truth_list, dataset, ...extra}
        where ``images`` is a list of OSS URL strings.
    """
    if dataset_name not in DATASET_JSON_FILES:
        raise ValueError(
            f"Unknown JSON dataset: '{dataset_name}'. "
            f"Choose from: {sorted(DATASET_JSON_FILES)}"
        )

    root = Path(eval_data_root)
    json_path = root / "vqa_json" / DATASET_JSON_FILES[dataset_name]
    if not json_path.exists():
        raise FileNotFoundError(f"JSON dataset file not found: {json_path}")

    with json_path.open(encoding="utf-8") as f:
        raw_items = json.load(f)

    if max_samples is not None:
        raw_items = raw_items[:max_samples]

    is_encrypted = dataset_name in _ENCRYPTED_DATASETS

    tasks: List[dict] = []
    for idx, item in enumerate(raw_items):
        if is_encrypted:
            item = _decrypt_mmsearch_plus(item)

        # --- question ---
        question = str(item.get("question", "")).strip()
        if not question:
            continue

        # --- answers / ground truth ---
        # Most datasets: "answers" (list). mmsearch_plus: "answer" (list after decrypt).
        answers_raw = item.get("answers") or item.get("answer") or []
        if isinstance(answers_raw, str):
            answers_raw = [answers_raw]
        ground_truth_list = [str(a).strip() for a in answers_raw if str(a).strip()]
        answer = ground_truth_list[0] if ground_truth_list else ""

        if not answer:
            continue

        # --- image: construct OSS URL or use absolute URL ---
        image_rel = item.get("image_path", "")
        images: List[str] = []
        if image_rel:
            # Check if already a complete URL (http/https)
            if image_rel.startswith(("http://", "https://")):
                images.append(image_rel)
            else:
                # Relative path: normalize and prepend OSS base
                image_rel = image_rel.lstrip("/")
                oss_url = OSS_BASE_URL + image_rel
                images.append(oss_url)

        # --- build task ---
        item_id = (
            item.get("id")
            or item.get("data_id")
            or item.get("sample_id")
            or f"{dataset_name}_{idx}"
        )

        task: dict = {
            "id": str(item_id),
            "question": question,
            "answer": answer,
            "images": images,           # list of OSS URL strings
            "ground_truth_list": ground_truth_list,
            "dataset": dataset_name,
        }

        # Pass through extra metadata fields (non-core)
        _CORE_FIELDS = {
            "question", "image_path", "answers", "answer",
            "id", "data_id", "sample_id",
        }
        for k, v in item.items():
            if k not in _CORE_FIELDS:
                task[k] = v

        tasks.append(task)

    return tasks
