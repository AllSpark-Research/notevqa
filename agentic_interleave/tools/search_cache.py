"""
File-system cache for Google (Serper) search results.

Layout under $SEARCH_CACHE_DIR:
  _index.json                             — root index: md5 → {query/image_url, type, cached_at, file}
  text_search_cache/{md5}.json            — {query, result, cached_at}
  image_search_cache/{md5}.json           — {image_url, result, cached_at, image_files}
  image_search_cache/{md5}_images/        — downloaded imageUrl / thumbnailUrl files

Only Google (Serper) results are cached here.
Bing does not use this cache.
Cache is disabled when SEARCH_CACHE_DIR is unset.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, List, Optional
from urllib.parse import urlparse


def _md5_key(text: str) -> str:
    """Reproducible MD5 of stripped text (32 hex chars)."""
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


def _image_path_from_url(url: str) -> str:
    """
    Extract the storage-agnostic path from an image URL.

    e.g. "https://example.com/eval_data/image_storage/bc_vl_level1/level1_1.jpg"
         → "eval_data/image_storage/bc_vl_level1/level1_1.jpg"

    The domain is stripped so the cache key is independent of the OSS endpoint.
    Falls back to the original string if it is not a valid URL.
    """
    parsed = urlparse(url.strip())
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return parsed.path.lstrip("/")
    return url.strip()


def _image_md5_key(image_url: str) -> str:
    """MD5 of the URL path only — OSS-domain-agnostic."""
    return _md5_key(_image_path_from_url(image_url))


def get_cache_root() -> Optional[Path]:
    """Return cache root from SEARCH_CACHE_DIR, or None if unset."""
    env_val = os.getenv("SEARCH_CACHE_DIR", "").strip()
    return Path(env_val) if env_val else None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.rename(path)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(data)
    tmp.rename(path)


# One async lock guards all _index.json writes to avoid concurrent corruption.
_index_lock = asyncio.Lock()


def _load_index(cache_root: Path) -> dict:
    index_path = cache_root / "_index.json"
    if index_path.exists():
        try:
            return json.loads(index_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_index(cache_root: Path, index: dict) -> None:
    try:
        _atomic_write_text(
            cache_root / "_index.json",
            json.dumps(index, indent=2, ensure_ascii=False),
        )
    except Exception as e:
        import logging
        logging.warning(f"Failed to save search cache index: {e}")


# ─── Text search cache ────────────────────────────────────────────────────────


def get_text_cache(query: str) -> Optional[dict]:
    """Return cached raw Serper response dict for *query*, or None on miss."""
    cache_root = get_cache_root()
    if cache_root is None:
        return None

    key = _md5_key(query)
    cache_file = cache_root / "text_search_cache" / f"{key}.json"
    if not cache_file.exists():
        return None

    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data.get("raw")
    except Exception:
        return None


async def set_text_cache(query: str, data_obj: dict) -> None:
    """Write raw Serper response to disk."""
    cache_root = get_cache_root()
    if cache_root is None:
        return

    try:
        key = _md5_key(query)
        now = time.time()
        cache_file = cache_root / "text_search_cache" / f"{key}.json"
        _atomic_write_text(
            cache_file,
            json.dumps({"query": query, "raw": data_obj, "cached_at": now}, ensure_ascii=False),
        )
    except Exception as e:
        import logging
        logging.warning(f"Failed to cache text search result for query '{query[:50]}': {e}")


# ─── Image search cache ───────────────────────────────────────────────────────


def get_image_cache(image_url: str) -> Optional[List[dict]]:
    """Return cached raw Serper organic items for *image_url*, or None on miss.

    The cache key is derived from the URL path only (OSS domain is stripped),
    so the same image cached under one OSS endpoint is still a hit when the
    endpoint changes.
    """
    cache_root = get_cache_root()
    if cache_root is None:
        return None

    key = _image_md5_key(image_url)
    cache_file = cache_root / "image_search_cache" / f"{key}.json"
    if not cache_file.exists():
        return None

    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data.get("raw_items")
    except Exception:
        return None


async def set_image_cache(
    image_url: str,
    raw_items: List[dict],
    executor=None,
) -> None:
    """
    Write raw Serper organic items to disk, download thumbnails.

    Cache key is based on the URL path only (OSS domain excluded).
    """
    cache_root = get_cache_root()
    if cache_root is None:
        return

    try:
        image_path = _image_path_from_url(image_url)
        key = _md5_key(image_path)
        now = time.time()

        image_files: List[str] = []
        if raw_items:
            img_dir = cache_root / "image_search_cache" / f"{key}_images"
            await _download_images(raw_items, img_dir, image_files, executor)

        cache_file = cache_root / "image_search_cache" / f"{key}.json"
        _atomic_write_text(
            cache_file,
            json.dumps(
                {
                    "image_path": image_path,
                    "image_url": image_url,
                    "raw_items": raw_items,
                    "cached_at": now,
                    "image_files": image_files,
                },
                ensure_ascii=False,
            ),
        )
    except Exception as e:
        import logging
        logging.warning(f"Failed to cache image search result for '{image_url[:50]}': {e}")


# ─── Visit cache ─────────────────────────────────────────────────────────────


def get_visit_cache(url: str) -> Optional[str]:
    """Return cached visit/reader result for *url*, or None on miss."""
    cache_root = get_cache_root()
    if cache_root is None:
        return None

    key = _md5_key(url)
    cache_file = cache_root / "visit_cache" / f"{key}.json"
    if not cache_file.exists():
        return None

    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data.get("result")
    except Exception:
        return None


async def set_visit_cache(url: str, result: str) -> None:
    """Write visit/reader result to disk."""
    cache_root = get_cache_root()
    if cache_root is None:
        return

    try:
        key = _md5_key(url)
        now = time.time()
        cache_file = cache_root / "visit_cache" / f"{key}.json"
        _atomic_write_text(
            cache_file,
            json.dumps({"url": url, "result": result, "cached_at": now}, ensure_ascii=False),
        )
    except Exception as e:
        import logging
        logging.warning(f"Failed to cache visit result for '{url[:50]}': {e}")


async def _download_images(
    items: List[dict],
    img_dir: Path,
    image_files: List[str],
    executor=None,
) -> None:
    """Download imageUrl and thumbnailUrl for each result item."""
    try:
        import requests  # noqa: PLC0415
    except ImportError:
        return

    loop = asyncio.get_running_loop()
    for idx, item in enumerate(items):
        for field in ("imageUrl", "thumbnailUrl"):
            url = item.get(field)
            if not url or not isinstance(url, str):
                continue

            raw_ext = url.rsplit(".", 1)[-1].split("?")[0][:5]
            ext = raw_ext if raw_ext.isalpha() else "jpg"
            filename = f"{idx}_{field}.{ext}"
            dest = img_dir / filename

            def _fetch(u: str = url, d: Path = dest) -> Optional[str]:
                try:
                    resp = requests.get(u, timeout=15)
                    if resp.status_code == 200:
                        _atomic_write_bytes(d, resp.content)
                        return str(d)
                except Exception:
                    pass
                return None

            try:
                saved = await loop.run_in_executor(executor, _fetch)
                if saved:
                    image_files.append(saved)
            except Exception:
                pass


# ─── Text-to-Image search cache ──────────────────────────────────────────────

def get_text_to_image_cache(query: str) -> Optional[dict]:
    """Return cached text-to-image search result for *query*, or None on miss."""
    cache_root = get_cache_root()
    if cache_root is None:
        return None

    key = _md5_key(query)
    cache_file = cache_root / "text_to_image_search_cache" / f"{key}.json"
    if not cache_file.exists():
        return None

    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data.get("raw")
    except Exception:
        return None


async def set_text_to_image_cache(query: str, data_obj: dict) -> None:
    """Write text-to-image search result to disk and update _index.json."""
    cache_root = get_cache_root()
    if cache_root is None:
        return

    key = _md5_key(query)
    now = time.time()
    cache_file = cache_root / "text_to_image_search_cache" / f"{key}.json"
    _atomic_write_text(
        cache_file,
        json.dumps(
            {
                "query": query,
                "raw": data_obj,
                "cached_at": now,
            },
            ensure_ascii=False,
            indent=2,
        ),
    )

    async with _index_lock:
        index = _load_index(cache_root)
        index[key] = {
            "query": query,
            "type": "text_to_image",
            "cached_at": now,
            "file": f"text_to_image_search_cache/{key}.json",
        }
        _save_index(cache_root, index)
