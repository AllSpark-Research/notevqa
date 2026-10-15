"""
Image search tool using Serper Google Lens (/lens endpoint).

The tool performs a reverse image search on the task image(s).
Image URLs are injected by the workflow via set_images() before each task;
the model only needs to supply a `goal` describing what it is looking for.
Results are cached to the file-system cache (image_search_cache/) when
SEARCH_CACHE_DIR is set.
"""

from __future__ import annotations

import asyncio
import contextvars
import os
from typing import List

from agentic_interleave.tools.search_cache import (
    get_image_cache,
    set_image_cache,
)
from agentic_interleave.tools.shared import (
    DeepResearchTool,
    log_search,
    log_tool_event,
    run_with_retries_async,
)

_SERPER_LENS_URL = "https://google.serper.dev/lens"
_MAX_FETCH = 10    # results requested from Google Lens API
_MAX_DISPLAY = 5   # results fed to the model

# Per-coroutine state — avoids race conditions when tasks run concurrently.
_task_image_urls: contextvars.ContextVar[list[str]] = contextvars.ContextVar(
    "image_search_task_urls", default=[]
)
_task_image_searched: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "image_search_task_searched", default=False
)


class ImageSearchTool(DeepResearchTool):
    """Reverse image search via Serper Google Lens."""

    def __init__(self):
        super().__init__(
            name="image_search",
            description=(
                "Perform a reverse image search on the question image to identify entities, "
                "retrieve similar images, and find related web pages."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "The specific information goal for the image search.",
                    }
                },
                "required": ["goal"],
            },
        )
        self.serp_api_key = (
            os.getenv("SERPER_API_KEY") or os.getenv("SERP_API_KEY") or ""
        )
        self.lens_url = _SERPER_LENS_URL

    def set_images(self, image_urls: List[str]) -> None:
        """Called by the workflow before each task to inject the task image URLs."""
        urls = [u for u in (image_urls or []) if isinstance(u, str) and u.startswith(("http://", "https://"))]
        _task_image_urls.set(urls)
        _task_image_searched.set(False)

    async def call(self, goal: str, **kwargs) -> str:
        image_urls = _task_image_urls.get()
        if not image_urls:
            return "[ImageSearch] No image URL available for this task."

        if _task_image_searched.get():
            return "[ImageSearch] Already searched this image. Results are the same regardless of goal — use visit to explore the links returned earlier."
        _task_image_searched.set(True)

        if not self.serp_api_key:
            log_tool_event("ImageSearch", "APIKeyMissing", f"goal={goal}", level="ERROR")
            return "[ImageSearch - API Key Required]\n\nSet SERPER_API_KEY to enable image search."

        pairs = await asyncio.gather(
            *[self._search_one(url, goal) for url in image_urls]
        )
        results = [r for r, _ in pairs]
        hits = sum(1 for _, h in pairs if h)
        self._inc_stats(len(image_urls), hits)
        combined = "\n\n=======\n\n".join(r for r in results if r)
        return combined or f"No image search results found for goal: '{goal}'"

    def _format_image_results(self, image_url: str, items: list) -> str:
        snippets: list[str] = []
        for idx, item in enumerate(items[:_MAX_DISPLAY], 1):
            if not isinstance(item, dict):
                continue
            title = item.get("title", "Untitled")
            link = item.get("link", "")
            source = item.get("source", "")
            image_result_url = item.get("imageUrl", "")

            entry = f"{idx}. [{title}]({link})"
            if source:
                entry += f"  (source: {source})"
            if image_result_url:
                entry += f"\n   Image: {image_result_url}"
            snippets.append(entry)

        return (
            f"Image search returned {len(snippets)} results:\n\n" + "\n\n".join(snippets)
            if snippets
            else f"No image search results found for '{image_url}'"
        )

    async def _search_one(self, image_url: str, goal: str) -> tuple[str, bool]:
        # File-system cache (raw items)
        cached_items = get_image_cache(image_url)
        if cached_items is not None:
            log_search("ImageSearch", "FSCacheHit", image_url)
            return self._format_image_results(image_url, cached_items), True

        proxies = self._get_requests_proxies()
        headers = {"X-API-KEY": self.serp_api_key, "Content-Type": "application/json"}
        payload = {"url": image_url}

        try:
            import requests  # noqa: PLC0415
        except ImportError:
            return "[ImageSearch - Dependencies Required]\n\nPlease install requests: pip install requests", False

        def send_request():
            return requests.post(
                self.lens_url,
                headers=headers,
                json=payload,
                timeout=30,
                proxies=proxies,
            )

        try:
            resp = await run_with_retries_async(send_request, executor=self.executor)
        except Exception as exc:  # noqa: BLE001
            msg = f"Image search request failed for '{image_url}': {exc}"
            log_search("ImageSearch", "Exception", image_url, error=msg)
            return msg, False

        if resp.status_code != 200:
            msg = f"Image search returned HTTP {resp.status_code} for '{image_url}'\n{resp.text}"
            log_search("ImageSearch", "HTTPError", image_url, error=msg)
            return msg, False

        try:
            data = resp.json()
        except Exception:
            data = {}

        items = data.get("organic") or []

        if items:
            await set_image_cache(image_url, items, executor=self.executor)

        log_search("ImageSearch", "LiveAPI", image_url)
        return self._format_image_results(image_url, items), False
