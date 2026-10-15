from __future__ import annotations

import asyncio
import json
import os
import random
import re
from typing import Any

from agentic_interleave.tools.search_cache import (
    get_visit_cache,
    set_visit_cache,
)
from agentic_interleave.tools.shared import (
    DeepResearchTool,
    log_tool_event,
    run_with_retries_async,
    shorten_for_log,
)


class VisitTool(DeepResearchTool):
    """Web page visiting with content extraction."""

    MAX_URLS = 5
    MAX_CONTENT_CHARS = 120000

    EXTRACTOR_PROMPT = """Please process the following webpage content and user goal to extract relevant information:

## **Webpage Content**
{webpage_content}

## **User Goal**
{goal}

## **Task Guidelines**
1. **Content Scanning for Rational**: Locate the **specific sections/data** directly related to the user's goal within the webpage content
2. **Key Extraction for Evidence**: Identify and extract the **most relevant information** from the content, you never miss any important information, output the **full original context** of the content as far as possible, it can be more than three paragraphs.
3. **Summary Output for Summary**: Organize into a concise paragraph with logical flow, prioritizing clarity and judge the contribution of the information to the goal.

**Final Output Requirements**
- Return a valid JSON object only (no code fences, Markdown, comments, or additional text).
- The JSON must contain exactly the keys "rational", "evidence", and "summary".
- Each key must map to a string value. Use an empty string if no content is available.
- Do not include any extra keys or explanatory sentences outside the JSON object.

Example:
{{"rational": "Explain why the information is relevant to the goal.", "evidence": "Quote or paraphrase the key supporting content from the webpage.", "summary": "Provide a concise summary that connects the evidence back to the goal."}}
"""

    def __init__(self):
        super().__init__(
            name="visit",
            description="Visit webpage(s) and return the summary of the content.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": ["string", "array"],
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "The URL(s) of the webpage(s) to visit. Can be a single URL or an array of URLs.",
                    },
                    "goal": {
                        "type": "string",
                        "description": "The goal of the visit for webpage(s).",
                    },
                },
                "required": ["url", "goal"],
            },
        )
        self.jina_api_key = os.getenv("JINA_API_KEY")
        self.zhipu_api_key = os.getenv("ZHIPU_API_KEY")
        self.zhipu_reader_url = os.getenv(
            "ZHIPU_READER_URL", "https://open.bigmodel.cn/api/paas/v4/reader"
        )
        self.extract_model = os.getenv("EXTRACT_MODEL", "Qwen3-VL-30B-A3B-Instruct")
        self.extract_max_tokens = 16384
        raw_extract_urls = os.getenv("EXTRACT_URL", "")
        self.extract_urls = [
            item.strip() for item in raw_extract_urls.split(",") if item.strip()
        ]

    async def call(self, url: str | list, goal: str = "", **kwargs) -> str:
        """Visit webpages via Reader API and optionally summarize with a local model."""

        urls = [url] if isinstance(url, str) else url
        if not urls:
            return "[Visit] No valid URL provided"

        tasks = [
            self._handle_single_url(target_url, goal)
            for target_url in urls[: self.MAX_URLS]
        ]
        pairs = await asyncio.gather(*tasks) if tasks else []
        results = [r for r, _ in pairs]
        hits = sum(1 for _, h in pairs if h)
        self._inc_stats(len(urls[: self.MAX_URLS]), hits)

        return "\n\n=======\n\n".join(results)

    async def _handle_single_url(self, url: str, goal: str) -> tuple[str, bool]:
        normalized_url = self._normalize_url(url)

        try:
            reader_payload, is_cache_hit = await self._fetch_reader_content(normalized_url)
        except Exception as exc:  # noqa: BLE001
            log_tool_event(
                source="Visit/Reader",
                status="Exception",
                message=f"url={normalized_url}",
                error=str(exc),
                level="ERROR",
            )
            return self._build_failure_message(
                normalized_url, goal, f"Unable to fetch webpage content: {exc}"
            ), False

        if reader_payload is None:
            return self._build_failure_message(
                normalized_url, goal, "Reader API returned empty payload"
            ), False

        content = reader_payload.get("content") or ""
        description = reader_payload.get("description") or ""

        if not content:
            fallback = description or "Webpage content is empty"
            return self._build_failure_message(normalized_url, goal, fallback), is_cache_hit

        content = self._truncate_content(content)

        summary_result = await self._summarize_with_extract(content, goal)

        if summary_result is None:
            log_tool_event(
                "Visit", "ExtractSummaryFailed", f"url={normalized_url}", level="ERROR"
            )
            evidence_text = content
            summary_text = (
                description or "Summary service unavailable. Returning raw content."
            )
        else:
            evidence_text = summary_result.get("evidence") or content
            summary_text = summary_result.get("summary") or description or ""

        return self._format_success(normalized_url, goal, evidence_text, summary_text), is_cache_hit

    def _is_error_page(self, content: str) -> bool:
        """Check if content appears to be an error page rather than actual webpage content."""
        if not content:
            return False
        content_lower = content.lower()
        error_markers = (
            "squid software foundation",  # Squid proxy error
            "<!doctype html",  # Generic HTML error
            "403 forbidden",
            "404 not found",
            "502 bad gateway",
            "503 service unavailable",
            "error establishing a database connection",
            "cloudflare",  # Some Cloudflare errors
            "access denied",
        )
        return any(marker in content_lower for marker in error_markers)

    def _normalize_url(self, url: str) -> str:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        if not parsed.scheme:
            return f"https://{url}"
        return url

    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL for blacklisting."""
        from urllib.parse import urlparse

        try:
            parsed = urlparse(url)
            domain = parsed.netloc or parsed.path.split("/")[0]
            # Remove www. prefix for consistent blacklisting
            if domain.startswith("www."):
                domain = domain[4:]
            return domain
        except:
            return ""

    def _select_extract_url(self) -> str | None:
        if not self.extract_urls:
            return None
        selected = random.choice(self.extract_urls)
        if not re.search(r"/v1/chat/completions/?$", selected):
            # Strip trailing /v1 if already present to avoid double-appending
            selected = re.sub(r"/v1/?$", "", selected.rstrip("/"))
            selected = f"{selected}/v1/chat/completions"
        return selected

    def _is_error_1214(self, response) -> bool:
        """Check if response is error 1214 (access forbidden)."""
        if response.status_code != 400:
            return False
        try:
            error_json = response.json()
            error_code = error_json.get("error", {}).get("code")
            return error_code == "1214"
        except:
            return False

    async def _send_reader_request_impl(
        self, request_url: str, proxies: dict, headers: dict
    ) -> requests.Response:
        """Send a single request to the Zhipu Reader API."""
        try:
            import requests
        except ImportError as exc:  # noqa: PERF203
            raise RuntimeError("_send_reader_request_impl requires 'requests' package") from exc

        body = {"url": request_url}

        def send_request():
            return requests.post(
                self.zhipu_reader_url,
                headers=headers,
                data=json.dumps(body, ensure_ascii=False),
                timeout=120,
                proxies=proxies,
            )

        return await run_with_retries_async(send_request, executor=self.executor)

    async def _send_jina_request_impl(
        self, url: str, proxies: dict
    ) -> requests.Response:
        """Send a POST request to the Jina Reader JSON API (r.jina.ai).

        Uses the JSON API (POST + Accept: application/json) which returns
        {"code": 200, "data": {"content": ..., "description": ...}} — the same
        structure _parse_reader_response already handles for Zhipu.
        """
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError("_send_jina_request_impl requires 'requests' package") from exc

        headers = {
            "Authorization": f"Bearer {self.jina_api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Retain-Links": "text",
            "X-Retain-Images": "alt",
            "X-With-Links-Summary": "false",
            "X-With-Images-Summary": "false",
        }

        def send_request():
            return requests.post(
                "https://r.jina.ai/",
                headers=headers,
                json={"url": url},
                timeout=60,
                proxies=proxies,
            )

        # Use fewer retries so fallback to Zhipu is prompt on failure
        return await run_with_retries_async(send_request, attempts=3, delay=1, executor=self.executor)

    def _parse_reader_response(self, response) -> dict[str, Any]:
        """Parse successful Reader API response."""
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise RuntimeError("Reader API returned non-JSON payload") from exc

        if not isinstance(payload, dict):
            raise RuntimeError("Reader API payload structure is invalid")

        # open.bigmodel.cn returns {"reader_result": {"content": ...}} (no "code" field)
        # search-svip returns {"code": 200, "data": {"content": ...}}
        if "reader_result" in payload:
            rr = payload["reader_result"]
            content = rr.get("content") or "" if isinstance(rr, dict) else str(rr)
            result = {"content": content, "description": "", "meta": payload}
        else:
            if payload.get("code") != 200:
                raise RuntimeError(
                    f"Reader API returned error code: {payload.get('code')}"
                )
            data = payload.get("data")
            if not isinstance(data, dict):
                raise RuntimeError("Reader API data field missing or malformed")
            result = {
                "content": data.get("content") or "",
                "description": data.get("description") or "",
                "meta": data,
            }

        return result

    async def _fetch_reader_content(self, url: str) -> tuple[dict[str, Any] | None, bool]:
        # Check cache first
        cached_result = get_visit_cache(url)
        if cached_result:
            try:
                result = json.loads(cached_result)
                content = result.get("content", "")
                # Don't use cached error pages; continue with fresh request
                if not self._is_error_page(content):
                    log_tool_event("Visit", "FSCacheHit", f"url={url}")
                    return result, True
            except json.JSONDecodeError:
                pass  # Continue with API call if cache is corrupted

        try:
            import requests
        except ImportError as exc:  # noqa: PERF203
            raise RuntimeError("Visit tool requires 'requests' package") from exc

        proxies = self._get_requests_proxies()

        # Strategy: Jina Reader only (if JINA_API_KEY set), fail fast without fallback
        if self.jina_api_key:
            try:
                response = await self._send_jina_request_impl(url, proxies)
                if response.status_code == 200:
                    result = self._parse_reader_response(response)
                    if result["content"].strip() and not self._is_error_page(result["content"]):
                        await set_visit_cache(url, json.dumps(result, ensure_ascii=False))
                    log_tool_event("Visit", "LiveAPI_Jina", f"url={url}")
                    return result, False
                else:
                    body_preview = response.text[:300] if response.text else "(empty body)"
                    raise RuntimeError(
                        f"Jina Reader API returned HTTP {response.status_code}: {body_preview}"
                    )
            except Exception as exc:  # noqa: BLE001
                log_tool_event(
                    source="Visit/Jina",
                    status="Failed",
                    message=f"url={url}",
                    error=str(exc),
                    level="ERROR",
                )
                raise

        raise RuntimeError(
            "No reader API available: JINA_API_KEY is not set."
        )

        headers = {
            "Content-Type": "application/json",
            "Authorization": self.zhipu_api_key,
            "X-Return-Format": "markdown",
            "X-No-Cache": "false",
            "X-Timeout": "120",
            "X-Retain-Images": "false",
            "X-With-Images-Summary": "false",
            "X-With-Links-Summary": "false",
        }

        response = await self._send_reader_request_impl(url, proxies, headers)

        if response.status_code != 200:
            body_preview = response.text[:300] if response.text else "(empty body)"
            raise RuntimeError(
                f"Zhipu Reader API returned HTTP {response.status_code}: {body_preview}"
            )

        result = self._parse_reader_response(response)

        # Store result in cache only if we have valid content (not an error page)
        if result["content"].strip() and not self._is_error_page(result["content"]):
            await set_visit_cache(url, json.dumps(result, ensure_ascii=False))

        log_tool_event("Visit", "LiveAPI_Zhipu", f"url={url}")
        return result, False

    def _truncate_content(self, content: str) -> str:
        if len(content) <= self.MAX_CONTENT_CHARS:
            return content
        return content[: self.MAX_CONTENT_CHARS] + "\n[Content truncated...]"

    async def _summarize_with_extract(
        self, content: str, goal: str
    ) -> dict[str, Any] | None:
        extract_url = self._select_extract_url()
        if not extract_url:
            log_tool_event(
                source="Visit/Extract",
                status="Config",
                message="EXTRACT_URL is not set, skip extract service",
            )
            return None

        try:
            import requests
        except ImportError:
            log_tool_event(
                source="Visit/Extract",
                status="DependencyMissing",
                message="'requests' package not installed, cannot call extract service",
                level="WARNING",
            )
            return None

        prompt = self.EXTRACTOR_PROMPT.format(
            webpage_content=content, goal=goal or "N/A"
        )

        extract_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]

        payload = {
            "model": self.extract_model,
            "messages": extract_messages,
            "max_tokens": self.extract_max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        headers = {"Content-Type": "application/json"}
        proxies = self._get_requests_proxies()

        try:
            response = await run_with_retries_async(
                lambda: requests.post(
                    url=extract_url,
                    headers=headers,
                    json=payload,
                    timeout=120,
                    proxies=proxies,
                ),
                executor=self.executor,
            )
        except Exception as exc:  # noqa: BLE001
            log_tool_event(
                source="Visit/Extract",
                status="RequestError",
                message=f"url={extract_url}",
                error=str(exc),
                level="ERROR",
            )
            return None

        if response.status_code != 200:
            log_tool_event(
                source="Visit/Extract",
                status="HTTPError",
                message=f"url={extract_url} status={response.status_code}",
                level="WARNING",
            )
            return None

        try:
            result = response.json()
        except json.JSONDecodeError:
            log_tool_event(
                source="Visit/Extract",
                status="ParseError",
                message="Extract service returned non-JSON response, unable to parse",
                level="WARNING",
            )
            return None

        raw_payload: str | dict | None = None

        if isinstance(result, dict):
            choices = result.get("choices")
            if isinstance(choices, list) and choices:
                first_choice = choices[0] or {}
                if isinstance(first_choice, dict):
                    message_dict = first_choice.get("message")
                    if isinstance(message_dict, dict):
                        message_content = message_dict.get("content")
                        if isinstance(message_content, str) and message_content.strip():
                            raw_payload = message_content
                    if raw_payload is None:
                        text_candidate = first_choice.get("text")
                        if isinstance(text_candidate, str) and text_candidate.strip():
                            raw_payload = text_candidate
            if raw_payload is None:
                fallback_payload = result.get("content") or result.get("data")
                if isinstance(fallback_payload, (str, dict)):
                    raw_payload = fallback_payload

        if raw_payload is None:
            log_tool_event(
                source="Visit/Extract",
                status="InvalidContent",
                message="Extract service response missing usable content",
                level="WARNING",
            )
            return None

        content_dict: dict | None = None

        if isinstance(raw_payload, dict):
            content_dict = raw_payload
        elif isinstance(raw_payload, str):
            candidate = raw_payload.strip()
            if candidate.startswith("`"):
                candidate = candidate.strip("`")
            try:
                content_dict = json.loads(candidate)
            except json.JSONDecodeError:
                content_dict = {
                    "rational": "",
                    "evidence": candidate,
                    "summary": candidate,
                }
        if not isinstance(content_dict, dict):
            log_tool_event(
                source="Visit/Extract",
                status="InvalidContent",
                message="Extract service response does not contain JSON summary content",
                level="WARNING",
            )
            return None

        return content_dict

    def _build_failure_message(self, url: str, goal: str, reason: str) -> str:
        useful_information = f"The useful information in {url} for user goal {goal or 'N/A'} as follows: \n\n"
        useful_information += "Evidence in page: \n" + reason + "\n\n"
        useful_information += (
            "Summary: \n"
            + "Unable to retrieve webpage content. Please check the link or try again later."
            + "\n\n"
        )

        reason_preview = shorten_for_log(reason)
        result_preview = shorten_for_log(useful_information)
        log_tool_event(
            source="Visit",
            status="Failure",
            message=(
                f"url={url} "
                f"reason_len={len(reason)} "
                f"result_len={len(useful_information)} "
                f"reason_preview={json.dumps(reason_preview, ensure_ascii=False)} "
                f"result_preview={json.dumps(result_preview, ensure_ascii=False)}"
            ),
            level="WARNING",
        )

        return useful_information

    def _format_success(self, url: str, goal: str, evidence: str, summary: str) -> str:
        useful_information = f"The useful information in {url} for user goal {goal or 'N/A'} as follows: \n\n"
        useful_information += "Evidence in page: \n" + evidence + "\n\n"
        useful_information += (
            "Summary: \n" + (summary or "No summary generated") + "\n\n"
        )

        return useful_information
