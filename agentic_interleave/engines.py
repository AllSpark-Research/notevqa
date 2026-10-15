"""
Custom rollout engines for VDS eval / trace collection.

ThinkingOpenAIEngine: drop-in replacement for OpenAIEngine that correctly
captures vLLM's reasoning_content (Qwen3-style thinking) and wraps it with
<think>...</think> so it ends up in ModelOutput.text and gets saved in traces.
"""

from __future__ import annotations

import asyncio

import openai

from rllm.engine.rollout.openai_engine import OpenAIEngine, process_messages_for_api
from rllm.engine.rollout.rollout_engine import ModelOutput


class ThinkingOpenAIEngine(OpenAIEngine):
    """Like OpenAIEngine but reads reasoning_content (vLLM) before reasoning (OpenAI)
    and wraps it with <think>...</think> so thinking is preserved in saved traces.

    Pass extra_headers to inject custom auth headers (e.g. {"api-key": "..."})
    for endpoints that don't use the standard Authorization: Bearer scheme.
    """

    def __init__(self, *args, extra_headers: dict | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if extra_headers:
            self.client = openai.AsyncOpenAI(
                base_url=self.client.base_url,
                api_key=self.client.api_key,
                default_headers=extra_headers,
            )

    async def chat_completion(self, messages: list[dict], **kwargs) -> ModelOutput:
        kwargs.pop("application_id", None)
        kwargs.pop("validate", None)
        kwargs.pop("model", None)
        kwargs.pop("enforce_max_prompt_length", None)

        sampling_params = self.sampling_params.copy()
        sampling_params.update(kwargs)
        create_params = self._prepare_max_tokens_param(sampling_params)

        retries = self.api_retries
        while retries > 0:
            try:
                processed = process_messages_for_api(messages)
                response = await self.client.chat.completions.create(
                    model=self.model, messages=processed, timeout=3600,
                    **create_params, **sampling_params,
                )
                msg = response.choices[0].message
                content = msg.content or ""
                # vLLM puts thinking in reasoning_content; OpenAI-compat uses reasoning
                reasoning = (
                    getattr(msg, "reasoning_content", None)
                    or getattr(msg, "reasoning", None)
                    or ""
                )
                if not isinstance(reasoning, str):
                    reasoning = ""
                tool_calls = (
                    msg.tool_calls
                    if hasattr(msg, "tool_calls") and isinstance(msg.tool_calls, list)
                    else []
                )
                text = f"<think>\n{reasoning}\n</think>\n\n{content}" if reasoning else content

                return ModelOutput(
                    text=text,
                    content=content,
                    reasoning=reasoning,
                    tool_calls=tool_calls,
                    prompt_ids=[],
                    completion_ids=[],
                    logprobs=[],
                    prompt_length=response.usage.prompt_tokens,
                    completion_length=response.usage.completion_tokens,
                    finish_reason=response.choices[0].finish_reason,
                )

            except openai.RateLimitError:
                retries -= 1
                if retries == 0:
                    raise Exception("Rate limit reached and retries exhausted.") from None
                await asyncio.sleep(5)

            except Exception as e:
                retries -= 1
                if retries == 0:
                    raise Exception(f"Error after retries: {e}") from e
                await asyncio.sleep(1)
