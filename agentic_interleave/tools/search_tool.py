import asyncio
import json
import os

from agentic_interleave.tools.search_cache import (
    get_text_cache,
    set_text_cache,
)
from agentic_interleave.tools.shared import (
    DeepResearchTool,
    log_search,
    log_tool_event,
    run_with_retries_async,
)

_BING_DEFAULT_URL = "http://localhost:8000/ext-tools/bing-web-search"
_BING_CUSTOM_CONFIG = "b047c069-3ee6-4c6f-a9e3-6e600c9cfb08"


class SearchTool(DeepResearchTool):
    """Web search tool — routes to Google (Serper) or Bing based on search_engine."""

    MAX_FETCH = 10   # results requested from the API
    MAX_DISPLAY = 5   # results fed to the model

    ERROR_MARKERS = (
        "squid software foundation",
        "<!doctype html",
        "error: the requested url could not be retrieved",
        "403 forbidden",
        "404 not found",
        "502 bad gateway",
        "503 service unavailable",
    )

    def __init__(self, search_engine: str = "google"):
        super().__init__(
            name="search",
            description="Performs batched web searches: supply an array 'query'; the tool retrieves the top 10 results for each query in one call.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Array of query strings. Include multiple complementary search queries in a single call.",
                    },
                },
                "required": ["query"],
            },
        )
        self.search_engine = search_engine.lower()

        # Google (Serper) config
        self.serp_api_key = (
            os.getenv("SERPER_API_KEY") or os.getenv("SERP_API_KEY")
        )
        self.serp_search_url = os.getenv(
            "TEXT_SEARCH_URL", "https://google.serper.dev/search"
        )

        # Bing config
        self.bing_access_key = os.getenv("BING_ACCESS_KEY", "")
        self.bing_api_url = os.getenv("BING_API_URL", _BING_DEFAULT_URL)

    # ─── Google / Serper ──────────────────────────────────────────────────────

    def _is_error_response(self, data_obj: dict | str) -> bool:
        """Check if response is an error page rather than actual search results."""
        if not data_obj:
            return False

        # Check if it's a string (error page HTML)
        if isinstance(data_obj, str):
            return any(marker in data_obj.lower() for marker in self.ERROR_MARKERS)

        # Check if it's a dict but looks like an error
        if isinstance(data_obj, dict):
            # Valid search response has 'organic' or 'answerBox', etc.
            if not any(k in data_obj for k in ("organic", "answerBox", "relatedSearches")):
                return True

        return False

    def _format_serper_result(self, q: str, data_obj: dict) -> str:
        items = (data_obj or {}).get("organic") or [] if isinstance(data_obj, dict) else []
        web_snippets: list[str] = []
        for idx, item in enumerate(items[: self.MAX_DISPLAY], 1):
            if not isinstance(item, dict):
                continue
            title = item.get("title", "Untitled")
            url = item.get("link", "")
            snippet = (item.get("snippet") or "").strip()
            date = item.get("date")

            entry = f"{idx}. [{title}]({url})"
            if date:
                entry += f"\n   Date published: {date}"
            if snippet:
                entry += f"\n   {snippet}"
            web_snippets.append(entry)

        return (
            f"Search for '{q}' returned {len(web_snippets)} results:\n\n"
            + "\n\n".join(web_snippets)
            if web_snippets
            else f"No search results found for '{q}'"
        )

    async def _serp_search(self, query: str | list) -> tuple[str, int, int]:
        try:
            import requests
        except ImportError:
            return "[Search - Dependencies Required]\n\nPlease install requests: pip install requests", 0, 0

        queries = [query] if isinstance(query, str) else query
        proxies = self._get_requests_proxies()

        async def search_single(q: str) -> tuple[str, bool]:
            # 1. File-system cache (raw JSON)
            cached_data = get_text_cache(q)
            if cached_data is not None:
                # Don't use cached error responses; continue with fresh request
                if not self._is_error_response(cached_data):
                    log_search("Serper", "FSCacheHit", q)
                    return self._format_serper_result(q, cached_data), True

            # 2. Live API call
            payload = {"q": q, "hl": "en", "gl": "us"}
            headers = {
                "X-API-KEY": self.serp_api_key,
                "Content-Type": "application/json",
            }

            def send_request():
                return requests.post(
                    self.serp_search_url,
                    headers=headers,
                    data=json.dumps(payload, ensure_ascii=False),
                    timeout=300,
                    proxies=proxies,
                )

            try:
                resp = await run_with_retries_async(send_request, executor=self.executor)
            except Exception as exc:  # noqa: BLE001
                msg = f"Search request failed for '{q}': {exc}"
                log_search("Serper", "Exception", q, error=msg)
                return msg, False

            if resp.status_code != 200:
                msg = f"Search returned HTTP {resp.status_code} for '{q}'\n{resp.text[:300]}"
                log_search("Serper", "HTTPError", q, error=msg)
                return msg, False

            try:
                data_obj = resp.json()
            except Exception:
                data_obj = None

            content = self._format_serper_result(q, data_obj)

            # Only cache valid search results, not error pages
            if (data_obj or {}).get("organic") and not self._is_error_response(data_obj):
                await set_text_cache(q, data_obj)

            log_search("Serper", "LiveAPI", q)
            return content, False

        tasks = [search_single(q) for q in queries]
        pairs: list[tuple[str, bool]] = await asyncio.gather(*tasks) if tasks else []
        results = [r for r, _ in pairs]
        hits = sum(1 for _, h in pairs if h)
        combined = "\n=======\n".join(results) if len(results) > 1 else (results[0] if results else "")
        return combined, len(queries), hits

    # ─── Bing ─────────────────────────────────────────────────────────────────

    async def _bing_search(self, query: str | list) -> tuple[str, int, int]:
        try:
            import requests
        except ImportError:
            return "[Search - Dependencies Required]\n\nPlease install requests: pip install requests", 0, 0

        queries = [query] if isinstance(query, str) else query
        proxies = self._get_requests_proxies()

        async def search_single(q: str) -> str:
            params = {
                "q": q,
                "customconfig": _BING_CUSTOM_CONFIG,
                "count": self.MAX_FETCH,
                "mkt": "en-US",
                "setLang": "en-US",
                "offset": 0,
                "responseFilter": "Webpages",
            }
            headers = {"X-EdithAI-Access-Key": self.bing_access_key}

            def send_request():
                return requests.get(
                    self.bing_api_url,
                    params=params,
                    headers=headers,
                    timeout=300,
                    proxies=proxies,
                )

            try:
                resp = await run_with_retries_async(send_request, executor=self.executor)
            except Exception as exc:  # noqa: BLE001
                msg = f"Bing search request failed for '{q}': {exc}"
                log_search("Bing", "Exception", q, error=msg)
                return msg

            if resp.status_code != 200:
                msg = f"Bing search returned HTTP {resp.status_code} for '{q}'\n{resp.text[:300]}"
                log_search("Bing", "HTTPError", q, error=msg)
                return msg

            try:
                data_obj = resp.json()
            except Exception:
                data_obj = None

            items = []
            if isinstance(data_obj, dict):
                web_pages = data_obj.get("webPages") or {}
                items = web_pages.get("value") or []

            web_snippets: list[str] = []
            for idx, item in enumerate(items[: self.MAX_DISPLAY], 1):
                if not isinstance(item, dict):
                    continue
                title = item.get("name", "Untitled")
                url = item.get("url", "")
                snippet = (item.get("snippet") or "").strip()
                date = item.get("datePublished") or item.get("dateLastCrawled")

                entry = f"{idx}. [{title}]({url})"
                if date:
                    entry += f"\n   Date published: {date[:10]}"
                if snippet:
                    entry += f"\n   {snippet}"
                web_snippets.append(entry)

            log_search("Bing", "LiveAPI", q)
            return (
                f"Search for '{q}' returned {len(web_snippets)} results:\n\n"
                + "\n\n".join(web_snippets)
                if web_snippets
                else f"No search results found for '{q}'"
            )

        tasks = [search_single(q) for q in queries]
        results: list[str] = await asyncio.gather(*tasks) if tasks else []
        combined = "\n=======\n".join(results) if len(results) > 1 else (results[0] if results else "")
        return combined, len(queries), 0  # Bing has no fs-cache, hits always 0

    # ─── Dispatch ─────────────────────────────────────────────────────────────

    async def call(self, query: str | list, **kwargs) -> str:
        if self.search_engine == "bing":
            if not self.bing_access_key:
                msg = (
                    "[Search - API Key Required]\n\n"
                    "Set BING_ACCESS_KEY to enable Bing web search."
                )
                log_tool_event("Search", "BingKeyMissing", f"query={query}", level="ERROR")
                return msg
            result, total, hits = await self._bing_search(query)
            self._inc_stats(total, hits)
            return result

        # Default: Google / Serper
        if not self.serp_api_key:
            msg = (
                "[Search - API Key Required]\n\n"
                f"Set SERPER_API_KEY (from serper.dev) to enable web search.\n"
                f"Placeholder results for '{query}'..."
            )
            log_tool_event("Search", "APIKeyMissing", f"query={query}", level="ERROR")
            log_search("Serper", "Config", str(query), error=msg)
            return msg

        result, total, hits = await self._serp_search(query)
        self._inc_stats(total, hits)
        return result
