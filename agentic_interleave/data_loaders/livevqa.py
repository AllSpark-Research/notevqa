"""
LiveVQA dataset loader.

Reads Dataset.parquet (27095 rows) and converts each nested QA entry
into the unified task schema: {id, question, answer, images}.

Parquet schema:
  id, topic, text, source, level1_qas, level2_qas1, meta_data
  level*_qas: numpy array of dicts with keys:
    question, options, Ground_Truth, Ground_Truth_List, detailed, img_path

Images are stored as zip archives alongside the parquet:
  paper_images.zip  → paper_images/<arxiv_id>/<filename>
  news.zip          → news/<filename>
  youtube_images.zip → youtube_images/<filename>
"""

from __future__ import annotations

import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any, List


def _read_image_from_zip(
    zip_path: Path, img_rel: str
) -> bytes | None:
    if not zip_path.exists():
        return None
    try:
        with zipfile.ZipFile(zip_path) as zf:
            # img_rel may be like "paper_images/2505.00036/paid_ad.png"
            # try exact match first, then basename search
            names = zf.namelist()
            if img_rel in names:
                return zf.read(img_rel)
            # strip leading path components and try
            for name in names:
                if name.endswith(img_rel) or name.endswith(img_rel.split("/")[-1]):
                    return zf.read(name)
    except Exception:
        pass
    return None


def _resolve_image(img_rel: str, dataset_dir: Path) -> bytes | None:
    """Try to load image bytes from extracted dirs or zip archives."""
    if not img_rel:
        return None

    # Try extracted path first
    direct = dataset_dir / img_rel
    if direct.exists():
        try:
            return direct.read_bytes()
        except Exception:
            pass

    # Determine which zip to look in based on prefix
    if img_rel.startswith("paper_images"):
        zip_name = "paper_images.zip"
    elif img_rel.startswith("news"):
        zip_name = "news.zip"
    elif img_rel.startswith("youtube_images"):
        zip_name = "youtube_images.zip"
    else:
        zip_name = None

    if zip_name:
        return _read_image_from_zip(dataset_dir / zip_name, img_rel)

    return None


def _qa_to_task(
    row_id: str,
    qa: Any,
    dataset_dir: Path,
    level: str,
    source: str,
) -> dict | None:
    if not hasattr(qa, "get") and not isinstance(qa, dict):
        try:
            qa = dict(qa)
        except Exception:
            return None

    question = str(qa.get("question", "")).strip()
    if not question:
        return None

    ground_truth_list = qa.get("Ground_Truth_List", [])
    if hasattr(ground_truth_list, "tolist"):
        ground_truth_list = ground_truth_list.tolist()
    ground_truth_list = [str(x) for x in ground_truth_list if x]

    if ground_truth_list:
        answer = ground_truth_list[0]
    else:
        answer = str(qa.get("Ground_Truth", ""))

    if not answer:
        return None

    img_rel = str(qa.get("img_path", ""))
    img_bytes = _resolve_image(img_rel, dataset_dir)

    images: List[Any] = []
    if img_bytes is not None:
        images = [{"bytes": img_bytes}]

    return {
        "id": f"{row_id}_{level}",
        "question": question,
        "answer": answer,
        "images": images,
        "ground_truth_list": ground_truth_list,
        "source": source,
        "dataset": "livevqa",
    }


def load_livevqa(
    dataset_dir: str | Path,
    max_samples: int | None = None,
    levels: List[str] | None = None,
    sources: List[str] | None = None,
) -> List[dict]:
    """
    Args:
        dataset_dir: path to LiveVQA/dataset/ directory (contains Dataset.parquet)
        max_samples: cap total tasks
        levels: subset of ["level1", "level2"], default both
        sources: filter by source field (e.g. ["Arxiv", "News", "Youtube"])
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas required: pip install pandas pyarrow")

    dataset_dir = Path(dataset_dir)
    parquet_path = dataset_dir / "Dataset.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Dataset.parquet not found at {parquet_path}")

    df = pd.read_parquet(parquet_path)
    levels = levels or ["level1", "level2"]

    tasks: List[dict] = []

    for _, row in df.iterrows():
        row_id = str(row.get("id", ""))
        source = str(row.get("source", ""))

        if sources and source not in sources:
            continue

        if "level1" in levels:
            qas1 = row.get("level1_qas")
            if qas1 is not None:
                for qa in qas1:
                    task = _qa_to_task(row_id, qa, dataset_dir, "l1", source)
                    if task:
                        tasks.append(task)

        if "level2" in levels:
            qas2 = row.get("level2_qas1")
            if qas2 is not None:
                for qa in qas2:
                    task = _qa_to_task(row_id, qa, dataset_dir, "l2", source)
                    if task:
                        tasks.append(task)

        if max_samples and len(tasks) >= max_samples:
            break

    if max_samples:
        tasks = tasks[:max_samples]

    return tasks
