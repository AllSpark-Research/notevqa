"""
MMSearch-Plus dataset loader.

Reads local arrow shards (data-00000-of-00005.arrow ... data-00004-of-00005.arrow).
Text fields (question, answer, video_url, arxiv_id) are XOR-encrypted with canary
"MMSearch-Plus". Images (img_1~img_5) are NOT encrypted.

Unified task schema: {id, question, answer, images, ground_truth_list, dataset}

The model is expected to answer with a single word or short phrase.
Scoring: F1 + EM against all valid ground-truth answers (take max).
"""

from __future__ import annotations

import base64
import glob
import hashlib
from pathlib import Path
from typing import Any, List

CANARY = "MMSearch-Plus"


# ---- decryption (copied from decrypt_utils.py) ----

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


def _decrypt_sample(sample: dict) -> dict:
    out = dict(sample)
    for field in ("question", "video_url", "arxiv_id"):
        if out.get(field):
            out[field] = _decrypt_text(out[field], CANARY)
    if out.get("answer"):
        out["answer"] = [_decrypt_text(a, CANARY) for a in out["answer"] if a]
    return out


# ---- image extraction ----

def _pil_to_bytes(img) -> bytes | None:
    try:
        from io import BytesIO
        buf = BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


def _extract_images(sample: dict) -> List[Any]:
    images = []
    num = sample.get("num_images", 0) or 0
    for i in range(1, int(num) + 1):
        img = sample.get(f"img_{i}")
        if img is None:
            continue
        if hasattr(img, "convert"):          # PIL Image
            b = _pil_to_bytes(img)
            if b:
                images.append({"bytes": b})
        elif isinstance(img, bytes):
            images.append({"bytes": img})
        elif isinstance(img, dict) and "bytes" in img:
            images.append(img)
    return images


# ---- main loader ----

def load_mmsearch_plus(
    dataset_dir: str | Path,
    max_samples: int | None = None,
) -> List[dict]:
    """
    Args:
        dataset_dir: path to MMSearch-PLus/dataset/ (contains arrow shards)
        max_samples: cap total tasks
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("datasets required: pip install datasets")

    dataset_dir = Path(dataset_dir)
    arrow_files = sorted(glob.glob(str(dataset_dir / "data-*.arrow")))
    if not arrow_files:
        raise FileNotFoundError(f"No arrow shards found in {dataset_dir}")

    ds = load_dataset("arrow", data_files=arrow_files)["train"]

    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    tasks: List[dict] = []
    for idx, rec in enumerate(ds):
        sample = _decrypt_sample(dict(rec))

        question = sample.get("question", "").strip()
        if not question:
            continue

        answers = sample.get("answer") or []
        answers = [str(a).strip() for a in answers if a]
        if not answers:
            continue

        images = _extract_images(sample)

        tasks.append({
            "id": str(idx),
            "question": question + "\nAnswer the question using a single word or short phrase.",
            "answer": answers[0],
            "images": images,
            "ground_truth_list": answers,
            "category": sample.get("category", ""),
            "difficulty": sample.get("difficulty", ""),
            "subtask": sample.get("subtask", ""),
            "dataset": "mmsearch_plus",
        })

    return tasks
