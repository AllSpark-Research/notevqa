"""
DeepResearch Tools - Shared utilities
"""

import asyncio
import contextvars
import json
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, TypeVar

from rllm.tools.tool_base import Tool as RLLMTool

T = TypeVar("T")


def _normalize_level(level: str | None) -> str:
    if not level:
        return "INFO"
    return str(level).upper()


def run_with_retries(func: Callable[[], T], attempts: int = 5, delay: float = 0.5) -> T:
    """Execute a callable with retry support."""

    last_error: Exception | None = None
    for attempt in range(1, max(attempts, 1) + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt >= attempts:
                break
            # Log retry attempt
            log_tool_event(
                "Retry",
                "AttemptFailed",
                f"Attempt {attempt}/{attempts} failed, will retry",
                level="WARNING",
            )
            if delay > 0:
                time.sleep(delay)

    if last_error is not None:
        raise last_error

    raise RuntimeError("run_with_retries executed without performing any attempts")


async def run_blocking(
    func: Callable[[], T], executor: ThreadPoolExecutor | None = None
) -> T:
    """Run a blocking call in the given executor."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, func)


async def run_with_retries_async(
    func: Callable[[], T],
    attempts: int = 20,
    delay: float = 1,
    executor: ThreadPoolExecutor | None = None,
) -> T:
    """Execute a callable with retry support without blocking the event loop."""

    last_error: Exception | None = None
    for attempt in range(1, max(attempts, 1) + 1):
        try:
            return await run_blocking(func, executor=executor)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt >= attempts:
                break
            # Log retry attempt with error detail
            error_msg = f"Attempt {attempt}/{attempts} failed: {type(exc).__name__}: {str(exc)[:100]}"
            log_tool_event(
                "Retry",
                "AttemptFailed",
                error_msg,
                level="WARNING",
            )
            if delay > 0:
                await asyncio.sleep(delay)

    if last_error is not None:
        raise last_error

    raise RuntimeError(
        "run_with_retries_async executed without performing any attempts"
    )


def shorten_for_log(text: str, limit: int = 200) -> str:
    """Create a concise preview string for debug logging."""

    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    if not text:
        return ""

    normalized = text.replace("\n", "\\n")
    if len(normalized) <= limit * 2:
        return normalized
    return f"{normalized[:limit]} ... {normalized[-limit:]}"


def log_tool_event(
    source: str,
    status: str,
    message: str | None,
    *,
    error: str | None = None,
    level: str | None = "INFO",
) -> None:
    """Unified logging helper for DeepResearch tools (stdout based)."""

    safe_message = message or ""
    message_preview = shorten_for_log(safe_message)
    level_name = _normalize_level(level)

    log_parts = [
        f"[Tool][{source}][{status}][{level_name}]",
        f"message_len={len(safe_message)}",
        f"preview={json.dumps(message_preview, ensure_ascii=False)}",
    ]

    if error is not None:
        error_preview = shorten_for_log(error)
        log_parts.append(f"error_len={len(error)}")
        log_parts.append(f"error={json.dumps(error_preview, ensure_ascii=False)}")

    print(" ".join(log_parts))


def log_search(
    source: str,
    status: str,
    query: str,
    result: str | None = None,
    error: str | None = None,
) -> None:
    """Standardized debug logs for search tools."""

    parts = [f"query={json.dumps(query, ensure_ascii=False)}"]

    if result is not None:
        preview = shorten_for_log(result)
        parts.append(f"result_len={len(result)}")
        parts.append(f"preview={json.dumps(preview, ensure_ascii=False)}")

    message = " ".join(parts)
    level = "ERROR" if error else "INFO"

    log_tool_event(
        source=f"Search/{source}",
        status=status,
        message=message,
        error=error,
        level=level,
    )


class DeepResearchTool(RLLMTool, ABC):
    """
    Base class for all DeepResearch tools.

    Inherits from rLLM's Tool to support OpenAI native function calling,
    while maintaining compatibility with ReAct text format.
    """

    def __init__(self, name: str, description: str, parameters: dict | None = None):
        """
        Initialize DeepResearch tool with OpenAI function calling support.

        Args:
            name: Tool name
            description: Tool description
            parameters: OpenAI-style parameter schema (optional)
        """
        # Set _json BEFORE calling super().__init__
        # because the parent's __init__ may access self.json
        self._json = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters
                or {"type": "object", "properties": {}, "required": []},
            },
        }

        super().__init__(name=name, description=description)
        self.executor: ThreadPoolExecutor | None = None
        # Per-task stats tracked via ContextVar (safe under asyncio concurrency)
        self._stats_var: contextvars.ContextVar[dict] = contextvars.ContextVar(
            f"tool_stats_{name}", default=None
        )

    def reset_stats(self) -> None:
        """Reset per-task counters at the start of each task."""
        self._stats_var.set({"total": 0, "cache_hits": 0})

    def get_stats(self) -> dict:
        """Return current per-task stats with hit_rate computed."""
        s = self._stats_var.get(None) or {"total": 0, "cache_hits": 0}
        total = s["total"]
        hits = s["cache_hits"]
        return {
            "total": total,
            "cache_hits": hits,
            "hit_rate": round(hits / total, 4) if total > 0 else 0.0,
        }

    def _inc_stats(self, total: int, hits: int) -> None:
        """Increment call counters. Must be called from the parent coroutine (not inside gather tasks)."""
        s = self._stats_var.get(None)
        if s is None:
            s = {"total": 0, "cache_hits": 0}
        s["total"] += total
        s["cache_hits"] += hits
        self._stats_var.set(s)

    @abstractmethod
    async def call(self, **kwargs) -> str:
        """Execute the tool with given arguments."""
        pass

    def set_executor(self, executor: ThreadPoolExecutor | None) -> None:
        """Bind a tool executor for blocking calls."""
        self.executor = executor

    def _get_requests_proxies(self) -> dict | None:
        """Build requests-compatible proxy mapping.

        Priority: TOOL_HTTPS_PROXY > https_proxy > http_proxy
        Returns None when no proxy is configured (requests uses system defaults).
        """
        proxy_value = (
            os.getenv("TOOL_HTTPS_PROXY")
            or os.getenv("https_proxy")
            or os.getenv("HTTPS_PROXY")
            or os.getenv("http_proxy")
            or os.getenv("HTTP_PROXY")
        )
        if proxy_value is None:
            return None

        proxy_value = proxy_value.strip()
        if not proxy_value or proxy_value.lower() == "none":
            return {"http": None, "https": None}

        return {"http": proxy_value, "https": proxy_value}

    async def _run_blocking(self, func: Callable[[], T]) -> T:
        """Run a blocking function in the bound executor."""
        return await run_blocking(func, executor=self.executor)

    async def async_forward(self, **kwargs):
        """rLLM Tool interface - delegates to call()"""
        try:
            from rllm.tools.tool_base import ToolOutput
        except ImportError:
            from rllm_mllm.rllm.tools.tool_base import ToolOutput

        try:
            result = await self.call(**kwargs)
            return ToolOutput(name=self.name, output=result)
        except Exception as e:
            return ToolOutput(name=self.name, error=f"{type(e).__name__} - {str(e)}")


