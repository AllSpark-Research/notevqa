"""
VDR dataset loader.

Reads vision-deepresearch_VDR-Bench-full.parquet (2000 rows).
Schema: id (str), question (str), answer (str), image (bytes)
Already matches the unified task schema — minimal transformation needed.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional

from PIL import Image


def load_vdr(
    parquet_path: str | Path,
    max_samples: Optional[int] = None,
) -> List[dict]:
    """
    Args:
        parquet_path: path to VDR-Bench-full.parquet
        max_samples: cap total tasks
    """
    import pandas as pd

    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    if max_samples is not None:
        df = df.iloc[:max_samples]

    tasks: List[dict] = []
    for _, row in df.iterrows():
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not question or not answer:
            continue

        # image column is raw bytes
        images = []
        img_raw = row.get("image")
        if isinstance(img_raw, (bytes, bytearray)) and img_raw:
            try:
                images = [Image.open(io.BytesIO(img_raw)).convert("RGB")]
            except Exception:
                pass

        tasks.append({
            "id": str(row.get("id") or row.get("idx") or len(tasks)),
            "question": question,
            "answer": answer,
            "images": images,
            "ground_truth_list": [answer],
            "dataset": "vdr",
        })

    return tasks
