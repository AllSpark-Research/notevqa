"""
MMSearch dataset loader.

Three subtasks, each from a separate parquet:
  end2end      (300) — query + optional image → final answer (uses live search)
  rerank       (300) — query + 8 candidate websites → pick valid ones
  summarization(300) — query + retrieved webpage content → final answer
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, List


def _img_dict_to_bytes(raw: Any) -> bytes | None:
    if raw is None:
        return None
    if isinstance(raw, bytes):
        return raw
    if isinstance(raw, dict) and "bytes" in raw:
        return raw["bytes"]
    return None


def _make_image(raw: Any) -> dict | None:
    b = _img_dict_to_bytes(raw)
    return {"bytes": b} if b else None


def _to_list(v) -> list:
    if hasattr(v, "tolist"):
        return [int(x) for x in v.tolist()]
    return [int(x) for x in (v or [])]


# ---- end2end ----

def _load_end2end(df, max_samples):
    tasks = []
    for _, row in df.iterrows():
        query = str(row.get("query", "")).strip()
        gt_answer = str(row.get("gt_answer", "")).strip()
        if not query or not gt_answer:
            continue

        alt = row.get("alternative_gt_answers")
        if hasattr(alt, "tolist"):
            alt = alt.tolist()
        gold_list = [gt_answer] + [str(a) for a in (alt or []) if a]

        images = []
        qi = _make_image(row.get("query_image"))
        if qi:
            images.append(qi)

        tasks.append({
            "id": str(row.get("sample_id", len(tasks))),
            "question": query,
            "answer": gt_answer,
            "images": images,
            "ground_truth_list": gold_list,
            "area": str(row.get("area", "")),
            "subfield": str(row.get("subfield", "")),
            "subtask": "end2end",
            "dataset": "mmsearch",
        })
        if max_samples and len(tasks) >= max_samples:
            break
    return tasks


# ---- rerank ----

def _load_rerank(df, max_samples):
    """
    Parquet already contains 8 website snippets + head screenshots.
    We build a prompt asking the model to classify each website.
    Ground truth valid/not_sure/invalid index lists are stored in task metadata.
    """
    tasks = []
    for _, row in df.iterrows():
        query = str(row.get("query", "")).strip()
        gt_answer = str(row.get("gt_answer", "")).strip()
        if not query:
            continue

        website_lines = []
        images = []

        qi = _make_image(row.get("query_image"))
        if qi:
            images.append(qi)

        for i in range(8):
            info = row.get(f"website{i}_info")
            shot = _make_image(row.get(f"website{i}_head_screenshot"))
            if isinstance(info, dict):
                title = info.get("title", "")
                snippet = info.get("snippet", "")
                url = info.get("url", "")
                website_lines.append(
                    f"[Website {i}] Title: {title}\nURL: {url}\nSnippet: {snippet}"
                )
            if shot:
                images.append(shot)

        website_text = "\n\n".join(website_lines)
        question = (
            f"Query: {query}\n\n"
            f"Below are 8 candidate websites retrieved for this query:\n\n"
            f"{website_text}\n\n"
            f"For each website (0-7), classify it as valid (directly answers the query), "
            f"not_sure (possibly relevant), or invalid (irrelevant). "
            f"Output a JSON object with keys 'valid', 'not_sure', 'invalid', each a list of indices."
        )

        tasks.append({
            "id": str(row.get("sample_id", len(tasks))),
            "question": question,
            "answer": gt_answer,
            "images": images,
            "ground_truth_list": [gt_answer] if gt_answer else [],
            "gt_valid": _to_list(row.get("valid")),
            "gt_not_sure": _to_list(row.get("not_sure")),
            "gt_invalid": _to_list(row.get("invalid")),
            "area": str(row.get("area", "")),
            "subfield": str(row.get("subfield", "")),
            "subtask": "rerank",
            "dataset": "mmsearch",
        })
        if max_samples and len(tasks) >= max_samples:
            break
    return tasks


# ---- summarization ----

def _load_summarization(df, max_samples):
    """
    Parquet already contains retrieved webpage content — no live search needed.
    """
    tasks = []
    for _, row in df.iterrows():
        query = str(row.get("query", "")).strip()
        gt_answer = str(row.get("gt_answer", "")).strip()
        if not query or not gt_answer:
            continue

        alt = row.get("alternative_gt_answers")
        if hasattr(alt, "tolist"):
            alt = alt.tolist()
        gold_list = [gt_answer] + [str(a) for a in (alt or []) if a]

        content = str(row.get("website_retrieved_content", "") or "")
        title = str(row.get("website_title", "") or "")
        url = str(row.get("website_url", "") or "")

        _MAX_CONTENT_CHARS = 12_000
        if len(content) > _MAX_CONTENT_CHARS:
            content = content[:_MAX_CONTENT_CHARS] + "\n...[content truncated]"

        question = (
            f"Query: {query}\n\n"
            f"Retrieved webpage:\n"
            f"Title: {title}\nURL: {url}\n\n"
            f"{content}\n\n"
            f"Based on the above content, answer the query concisely."
        )

        images = []
        shot = _make_image(row.get("website_fullpage_screenshot"))
        if shot:
            images.append(shot)
        qi = _make_image(row.get("query_image"))
        if qi:
            images.append(qi)

        tasks.append({
            "id": str(row.get("sample_id", len(tasks))),
            "question": question,
            "answer": gt_answer,
            "images": images,
            "ground_truth_list": gold_list,
            "area": str(row.get("area", "")),
            "subfield": str(row.get("subfield", "")),
            "subtask": "summarization",
            "dataset": "mmsearch",
        })
        if max_samples and len(tasks) >= max_samples:
            break
    return tasks


# ---- main loader ----

def load_mmsearch(
    dataset_dir: str | Path,
    subtasks: List[str] | None = None,
    max_samples: int | None = None,
) -> List[dict]:
    """
    Args:
        dataset_dir: path to MMSearch/dataset/ (contains end2end/rerank/summarization.parquet)
        subtasks: subset of ["end2end", "rerank", "summarization"], default all
        max_samples: cap per subtask
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas required: pip install pandas pyarrow")

    dataset_dir = Path(dataset_dir)
    subtasks = subtasks or ["end2end", "rerank", "summarization"]

    loaders = {
        "end2end": _load_end2end,
        "rerank": _load_rerank,
        "summarization": _load_summarization,
    }

    tasks: List[dict] = []
    for subtask in subtasks:
        parquet = dataset_dir / f"{subtask}.parquet"
        if not parquet.exists():
            print(f"[mmsearch] WARNING: {parquet} not found, skipping {subtask}")
            continue
        df = pd.read_parquet(parquet)
        subtask_tasks = loaders[subtask](df, max_samples)
        print(f"[mmsearch] Loaded {len(subtask_tasks)} tasks from {subtask}")
        tasks.extend(subtask_tasks)

    return tasks
