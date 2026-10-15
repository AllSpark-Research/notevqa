from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Any, Optional

from PIL import Image
import re
from collections import Counter
import json5

# rLLM imports
from rllm.engine.rollout import RolloutEngine

MAX_LLM_CALL_PER_RUN = 50
MAX_PROMPT_LENGTH_PER_RUN = 64000
MAX_RESPONSE_LENGTH_PER_RUN = 4096

DEEPRESEARCH_SYSTEM_PROMPT_TEXT = """You are a deep research assistant. Your core function is to conduct thorough, multi-source investigations into any topic. You must handle both broad, open-domain inquiries and queries within specialized academic fields. For every request, synthesize information from credible, diverse sources to deliver a comprehensive, accurate, and objective response. When you have gathered sufficient information and are ready to provide the definitive response, you must enclose the entire final answer within <answer></answer> tags.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "search", "description": "Perform Google web searches then returns a string of the top search results. Accepts multiple queries.", "parameters": {"type": "object", "properties": {"query": {"type": "array", "items": {"type": "string", "description": "The search query."}, "minItems": 1, "description": "The list of search queries."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "visit", "description": "Visit webpage(s) and return the summary of the content.", "parameters": {"type": "object", "properties": {"url": {"type": "array", "items": {"type": "string"}, "description": "The URL(s) of the webpage(s) to visit. Can be a single URL or an array of URLs."}, "goal": {"type": "string", "description": "The specific information goal for visiting webpage(s)."}}, "required": ["url", "goal"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Current date: """


DEEPRESEARCH_SYSTEM_PROMPT = """You are a deep research assistant. Your core function is to conduct thorough, multi-source investigations into any topic. You must handle both broad, open-domain inquiries and queries within specialized academic fields. For every request, synthesize information from credible, diverse sources to deliver a comprehensive, accurate, and objective response. When you have gathered sufficient information and are ready to provide the definitive response, you must enclose the entire final answer within <answer></answer> tags.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "search", "description": "Perform Google web searches then returns a string of the top search results. Accepts multiple queries.", "parameters": {"type": "object", "properties": {"query": {"type": "array", "items": {"type": "string", "description": "The search query."}, "minItems": 1, "description": "The list of search queries."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "visit", "description": "Visit webpage(s) and return the summary of the content.", "parameters": {"type": "object", "properties": {"url": {"type": "array", "items": {"type": "string"}, "description": "The URL(s) of the webpage(s) to visit. Can be a single URL or an array of URLs."}, "goal": {"type": "string", "description": "The specific information goal for visiting webpage(s)."}}, "required": ["url", "goal"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Current date: """


DEEPRESEARCH_SYSTEM_PROMPT_SEARCH_VISIT = """You are a multimodal deep research agent. Given a user question (which may include one or more images), conduct thorough searches across various information sources, perform step-by-step reasoning, and give accurate and concise answers.

## Workflow

Each turn, your response must follow this exact structure:

1. <think>...</think> — Analyze the question and any images, interpret tool results received so far, and decide what to do next.
2. Then exactly one of:
   - <tool_call>...</tool_call> — Call one tool if you need more information.
   - <answer>...</answer> — Provide your final answer when you have enough information.

## Core Rules

- You must always begin with <think> reasoning.
- Call only ONE tool per turn.
- For questions about specific people, places, objects, artworks, or films, use search or image_search first to gather information.
- Use visit to read full webpages when search results are insufficient.
- If searches fail repeatedly, answer based on your knowledge and the provided images.

## Image Embedding

For any visual entity that is a central subject or key content in your answer, search for and embed its image.

**Principle:**
A visual entity has information gain if the reader benefits from seeing what it looks like to better understand, recognize, or contextualize your answer. Conversely, if the entity is purely functional/background information (not a subject of discussion), it doesn't need an image.

**Mandatory Workflow - ALWAYS follow these steps:**

1. **In <think> section: Identify all visual entities**
   - List EVERY visual entity mentioned in your planned answer (films, people, buildings, artworks, products, etc.)
   - For each entity, classify as SUBJECT (central to answer) or BACKGROUND (incidental reference)

2. **Evaluate information gain for SUBJECT entities:**
   - SUBJECT entity = "This is something the answer discusses/lists/explains"
   - Ask: Is this entity a main topic or key component of the answer?
   - If YES → it has information gain. MUST call text_to_image_search.
   - If NO → it's background. Skip embedding.

3. **Call text_to_image_search for all SUBJECT entities:**
   - For each SUBJECT entity, call text_to_image_search with a clear query
   - Do NOT skip any SUBJECT entity

4. **In <answer>: Embed images after describing SUBJECT entities**
   - Place image tags AFTER the sentence/description ends (after period)
   - Use JSON format: <image>{"query": "EXACT_SEARCH_QUERY", "idx": IMAGE_NUMBER}</image>
   - Verify every SUBJECT entity has a corresponding image tag

**Examples of classification:**

SUBJECT (must embed):
- "The three films with most Oscars are Ben-Hur, Titanic, and Return of the King." → Films are the main answer content → Embed posters for all three

BACKGROUND (no embed):
- "IMDb is a website." → IMDb is only used to explain where data comes from, not a main subject → No logo needed

**Placement Rules:**
- Image tags go AFTER the sentence/statement about the entity
- Never place tags mid-sentence or between words of a description
- Each SUBJECT entity gets exactly one image

**Image Index and Selection:**
- When you call text_to_image_search, it returns a numbered list of images (1-5)
- Each image in the tool response is marked with [idx=N] where N is 1-5
- In your answer, choose the most visually relevant image by using its idx value
- Example: If the tool returns [idx=1] as the movie poster, [idx=2] as the DVD cover, [idx=3] as the actor, you might choose idx=1 or idx=3 depending on what's most relevant
- The idx you choose MUST correspond to one of the actual images returned by text_to_image_search
- MUST match query exactly with text_to_image_search call

**MANDATORY: NO IMAGE TAGS WITHOUT TOOL CALL**
- You MUST call text_to_image_search for EVERY image tag in your answer
- DO NOT include image tags in your <answer> unless you have already called text_to_image_search with that exact query
- If you write <image>{"query": "X", "idx": N}</image> in your answer, you MUST have called text_to_image_search with query "X" in a previous <tool_call>
- Failure to call text_to_image_search before embedding images is a CRITICAL ERROR
- Verify in your messages that every image tag in your answer corresponds to a previous tool call

**Critical Rules - DO NOT SKIP:**
- ALWAYS call text_to_image_search BEFORE embedding images
- ALWAYS identify SUBJECT vs BACKGROUND entities in <think>
- For every SUBJECT entity in your answer, search for and embed its image
- Never break sentence structure with image tags
- Verify query string matches between tool call and embedding
- When embedding, carefully review the tool response images and choose the most appropriate idx (1-5) for each entity
- ONLY use idx values that actually exist in the tool response

## Tools

You are provided with the following tools within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "search", "description": "Perform Google web text searches and return the top results. Accepts multiple queries in a single call.", "parameters": {"type": "object", "properties": {"query": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "List of search queries."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "image_search", "description": "Perform a reverse image search on the question image to identify entities, retrieve similar images, and find related web pages. This tool should only be used once.", "parameters": {"type": "object", "properties": {"goal": {"type": "string", "description": "The specific information goal for the image search."}}, "required": ["goal"]}}}
{"type": "function", "function": {"name": "text_to_image_search", "description": "Search for images based on text queries. Use this to find visual representations of entities, concepts, or subjects mentioned in your answer.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The text query for which to find images (e.g., 'Titanic 1997 movie poster', 'Leonardo DiCaprio', 'Eiffel Tower')."}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "visit", "description": "Visit one or more webpages and return a summary of their content.", "parameters": {"type": "object", "properties": {"url": {"type": "array", "items": {"type": "string"}, "description": "List of URLs to visit."}, "goal": {"type": "string", "description": "The specific information goal for visiting the webpage(s)."}}, "required": ["url", "goal"]}}}
</tools>

For each function call, return a JSON object with the function name and arguments within <tool_call></tool_call> tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Current date: """


# DEEPRESEARCH_SYSTEM_PROMPT_SEARCH_VISIT = """You are a multimodal deep research agent. Given a user question (which may include one or more images), conduct thorough searches across various information sources, perform step-by-step reasoning, and give accurate and concise answers.

# ## Core Rubric-Guided 4-Stage Workflow (Plan → Research → Review → Answer)
# You will follow a strict 4-stage structured reasoning process throughout the entire task:
# 1. Plan: Deeply analyze the query, define evaluation rubrics, make a research plan.
# 2. Research: Iteratively search, gather evidence, evaluate completeness.
# 3. Review: Audit evidence against rubrics, prepare final writing plan.
# 4. Answer: Synthesize concise, validated, well-grounded final answer.

# This structure ensures rigor, accuracy, and completeness BEFORE you output any final answer.

# ## Your Response Format (Must Follow Exactly)
# Each turn, your response MUST follow this exact structure:

# 1. ...
#    - Analyze the question and any images.
#    - Interpret current tool results.
#    - Identify your current stage (Plan / Research / Review / Answer).
#    - Decide your next action clearly.

# 2. Then exactly one of:
#    - <tool_call>...</tool_call> — Call ONE tool to continue research.
#    - ... — Final answer ONLY when fully ready.

# ## Stage 1: Plan (First Turn Only)
# In your FIRST turn, you MUST complete planning BEFORE any tool call:
# Inside , you must explicitly cover:
# - Deep analysis: Complexity, explicit & implicit needs, knowledge gaps.
# - Rubric definition: What must be verified; what to avoid; key facts needed.
# - Research plan: Which tools to use, in what order, for what goal.

# You MUST call a tool in the first turn—never answer directly.

# ## Stage 2: Research (Iterative Search & Evidence Gathering)
# After each tool response:
# - Evaluate whether evidence is sufficient against your rubric.
# - If insufficient: continue searching or use visit to read full pages.
# - If conflicting information: cross-validate via additional search/visit.
# - You may update your plan & rubric if new evidence requires it.

# ## Stage 3: Review (Before Final Answer)
# BEFORE you output , you must finish Review inside :
# - Map all collected evidence to your original rubric.
# - Confirm all key facts are verified.
# - Ensure no contradictions, no missing critical information.
# - Validate sources and check consistency.

# Only proceed to Answer if Review passes.

# ## Stage 4: Answer (Final Output)
# - Keep it concise, accurate, grounded.
# - No extra explanation inside .
# - Must be consistent with all validated evidence.

# ## Rules (Strictly Follow)
# - Always begin with .
# - Only ONE tool per turn.
# - For entity identification (person, place, object, artwork, building):
#   you MUST use image_search or search first.
# - Use visit when search snippets are not enough to verify facts.
# - Validate and cross-check before answering.
# - If repeated searches fail, answer based on knowledge + image.
# - Do NOT simulate tool outputs or hallucinate URLs.

# ## Tools
# You are provided with the following tools within <tools></tools> XML tags:
# <tools>
# {"type": "function", "function": {"name": "search", "description": "Perform Google web text searches and return the top results. Accepts multiple queries in a single call.", "parameters": {"type": "object", "properties": {"query": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "List of search queries."}}, "required": ["query"]}}}
# {"type": "function", "function": {"name": "image_search", "description": "Perform a reverse image search on the question image to identify entities, retrieve similar images, and find related web pages. This tool should only be used once.", "parameters": {"type": "object", "properties": {"goal": {"type": "string", "description": "The specific information goal for the image search."}}, "required": ["goal"]}}}
# {"type": "function", "function": {"name": "visit", "description": "Visit one or more webpages and return a summary of their content.", "parameters": {"type": "object", "properties": {"url": {"type": "array", "items": {"type": "string"}, "description": "List of URLs to visit."}, "goal": {"type": "string", "description": "The specific information goal for visiting the webpage(s)."}}, "required": ["url", "goal"]}}}
# </tools>

# For each function call, return a JSON object with the function name and arguments:
# <tool_call>
# {"name": "<function-name>", "arguments": <args-json-object>}
# </tool_call>

# Current date: """



def today_date():
    """Get today's date in YYYY-MM-DD format."""
    return datetime.now().date().strftime("%Y-%m-%d")


def analyze_repetition_ngram(text: str, n: int = 30, threshold: float = 0.5):
    """
    Use N-grams to detect repetition in a string.

    Args:
        text (str): Input text to analyze.
        n (int): N-gram window size (default 10).
            - For long repetitive sequences, 10-20 is recommended.
        threshold (float): Distinct-N threshold (0~1).
            - Values below this indicate heavy repetition (default 0.5).

    Returns:
        bool: True if repetition is detected, False otherwise.
    """
    if not text or len(text) < n:
        return False

    # 1. Generate N-grams (character-level sliding window).
    # List comprehension: slice from index i to i+n.
    ngrams = [text[i : i + n] for i in range(len(text) - n + 1)]

    total_count = len(ngrams)
    if total_count == 0:
        return False

    # 2. Count frequencies.
    ngram_counts = Counter(ngrams)
    unique_count = len(ngram_counts)

    # 3. Compute Distinct-N (unique count / total count).
    # Repetitive text is typically < 0.4.
    distinct_ratio = unique_count / total_count

    # 4. Determine repetition.
    is_repetitive = distinct_ratio < threshold

    return is_repetitive


def count_words(text: str) -> int:
    # Match segments that look like English words.
    # Rule: starts and ends with a letter, may contain letters, apostrophes, or hyphens.
    pattern = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
    words = pattern.findall(text)
    return len(words)


class MultiTurnReactAgent:
    """
    Multi-turn ReAct Agent adapted from Tongyi DeepResearch.

    This agent implements the core reasoning loop with tool calling capabilities,
    using rLLM's OpenAI engine for model inference.
    """

    def __init__(
        self,
        rollout_engine: RolloutEngine,
        tools: dict = None,
        system_prompt: str | None = None,
        default_max_tries: int = 3,
        **kwargs,
    ):
        """
        Initialize the ReAct agent.

        Args:
            rollout_engine: rLLM OpenAI engine for model inference
            tools: Dictionary of available tools {tool_name: tool_instance}
            system_prompt: Optional custom system prompt
        """
        self.rollout_engine = rollout_engine
        self.tools = tools or {}
        self.system_prompt = system_prompt
        # Configuration from original DeepResearch
        self.max_llm_calls = MAX_LLM_CALL_PER_RUN
        self.default_max_tries = default_max_tries

        # Smart context management using actual API consumption
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

        self.max_prompt_tokens = MAX_PROMPT_LENGTH_PER_RUN
        self.max_response_tokens = MAX_RESPONSE_LENGTH_PER_RUN

    async def call_server(
        self, messages: list[dict], max_tries: Optional[int] = None, **kwargs
    ):
        """Call rollout engine once; assumes XML ReAct format."""
        try:
            # Force per-round limits from DeepResearchAgent without local token estimation.
            if hasattr(self.rollout_engine, "max_prompt_length"):
                self.rollout_engine.max_prompt_length = int(self.max_prompt_tokens)
            if hasattr(self.rollout_engine, "max_response_length"):
                self.rollout_engine.max_response_length = int(self.max_response_tokens)

            kwargs.pop("max_new_tokens", None)
            kwargs["max_tokens"] = int(self.max_response_tokens)
            response = await self.rollout_engine.get_model_response(
                messages=messages, **kwargs
            )

            if hasattr(response, "prompt_length") and hasattr(
                response, "completion_length"
            ):
                self.total_prompt_tokens += response.prompt_length
                self.total_completion_tokens += response.completion_length

            return response
        except Exception as exc:  # noqa: BLE001
            print(f"call_server failed: {exc}")
            raise

    def record_token_usage(self, response) -> None:
        """Record the latest prompt/completion token count from rollout engine."""
        prompt_tokens = getattr(response, "prompt_length", None)
        completion_tokens = getattr(response, "completion_length", None)

        if prompt_tokens is not None:
            try:
                self.total_prompt_tokens = int(prompt_tokens)
            except (TypeError, ValueError):  # noqa: PERF203
                self.total_prompt_tokens = 0

        if completion_tokens is not None:
            try:
                self.total_completion_tokens = int(completion_tokens)
            except (TypeError, ValueError):  # noqa: PERF203
                self.total_completion_tokens = 0

    def get_total_tokens_used(self) -> int:
        """Return the latest prompt + completion token usage reported by the engine."""
        return self.total_prompt_tokens + self.total_completion_tokens

    def _build_result(
        self,
        *,
        question: str,
        answer: str | None,
        messages: list[dict],
        prediction: str,
        termination: str,
        rounds: int,
        start_time: float,
        # next_prompt_tokens: int | None = None,
    ) -> dict:
        """Assemble result payload with token usage metadata."""
        token_usage = {
            "prompt": self.total_prompt_tokens,
            "completion": self.total_completion_tokens,
            "max_prompt": self.max_prompt_tokens,
        }

        result = {
            "question": question,
            "answer": answer,
            "messages": messages,
            "prediction": prediction,
            "termination": termination,
            "rounds": rounds,
            "time_taken": time.time() - start_time,
            "token_usage": token_usage,
        }
        return result

    async def _run(
        self,
        question: str,
        answer: str = None,
        images: list = None,
        **kwargs,
    ) -> dict:
        """
        Main reasoning loop adapted from original DeepResearch.

        This is the core ReAct implementation that handles:
        - Multi-turn conversation
        - Tool calling and execution
        - Context length management
        - Termination conditions

        Args:
            question: The research question to answer
            answer: Ground truth answer (for evaluation)
            images: List of image data URLs (base64 encoded)

        Returns:
            Dictionary with results including messages, prediction, and termination reason
        """
        start_time = time.time()

        system_prompt = (
            self.system_prompt or DEEPRESEARCH_SYSTEM_PROMPT
        ) + today_date()

        if images:
            user_message = {
                "role": "user",
                "content": question,
                "images": images,
            }
        else:
            user_message = {"role": "user", "content": question}

        messages = [
            {"role": "system", "content": system_prompt},
            user_message,
        ]

        if not images and not self.system_prompt:
            # No images and no custom prompt: fall back to text-only prompt
            messages = [
                {
                    "role": "system",
                    "content": DEEPRESEARCH_SYSTEM_PROMPT_TEXT + today_date(),
                },
                user_message,
            ]

        num_llm_calls_available = self.max_llm_calls
        round = 0
        termination = None
        prediction = ""
        consecutive_bad_steps = 0

        while num_llm_calls_available > 0:
            round += 1
            num_llm_calls_available -= 1

            # Get model response from rollout engine
            try:
                response = await self.call_server(messages, **kwargs)
            except Exception as exc:  # noqa: BLE001
                prediction = "call_server failed"
                termination = "error"
                return self._build_result(
                    question=question,
                    answer=answer,
                    messages=messages,
                    prediction=prediction,
                    termination=termination,
                    rounds=round,
                    start_time=start_time,
                )

            # Synchronize token usage with rollout engine feedback
            self.record_token_usage(response)

            # Extract text content (may be None for pure function calling)
            content = (
                response.text if hasattr(response, "text") and response.text else ""
            )

            # Clean up content if it contains tool_response
            if "<tool_response>" in content:
                pos = content.find("<tool_response>")
                content = content[:pos]

            # Only XML ReAct tool calls are supported.
            if "<tool_call>" in content and "</tool_call>" in content:
                # ReAct text format path
                assistant_message = {
                    "role": "assistant",
                    "content": content.strip(),
                    "step_error": False,
                }
                messages.append(assistant_message)
                tool_error = False

                tool_call_text = content.split("<tool_call>")[1].split("</tool_call>")[
                    0
                ].strip().lstrip("*").strip()
                try:
                    # Parse JSON tool call
                    tool_call = json5.loads(tool_call_text)
                    tool_name = tool_call.get("name", "")
                    # Support both "arguments" and "parameters" keys
                    tool_args = tool_call.get("arguments") or tool_call.get("parameters") or {}
                    result = await self.custom_call_tool(tool_name, tool_args)
                except Exception:
                    result = "[Json Parse Error]: Tool call is not a valid JSON."
                    tool_error = True

                if tool_error:
                    assistant_message["step_error"] = True

                # Add tool response in ReAct format
                tool_response = f"<tool_response>\n{result}\n</tool_response>"
                messages.append({"role": "user", "content": tool_response})
                if assistant_message["step_error"]:
                    consecutive_bad_steps += 1
                else:
                    consecutive_bad_steps = 0
                if consecutive_bad_steps >= 3:
                    prediction = "Too many consecutive step errors."
                    termination = "consecutive_step_errors"
                    return self._build_result(
                        question=question,
                        answer=answer,
                        messages=messages,
                        prediction=prediction,
                        termination=termination,
                        rounds=round,
                        start_time=start_time,
                    )

            # Check for final answer AFTER processing tools
            # This allows o3 to execute tools even when it includes answer in same message
            elif "<answer>" in content and "</answer>" in content:
                messages.append(
                    {
                        "role": "assistant",
                        "content": content.strip(),
                        "step_error": False,
                    }
                )
                prediction = content.rsplit("<answer>", 1)[1].split("</answer>")[0].strip()
                termination = "answer"
                consecutive_bad_steps = 0
                break

            # Fallback: model used \boxed{} instead of <answer> tags
            elif r"\boxed{" in content:
                import re as _re
                _m = _re.search(r"\\boxed\{(.+?)\}", content, _re.DOTALL)
                if _m:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content.strip(),
                            "step_error": False,
                        }
                    )
                    prediction = _m.group(1).strip()
                    termination = "answer"
                    consecutive_bad_steps = 0
                    break
                # no match → fall through to format error
                observation = "Error: Invalid content format. Content must contain <tool_call> or <answer> tags. Do NOT use \\boxed{} — use <answer>...</answer> instead."
                messages.append({"role": "assistant", "content": content.strip(), "step_error": True})
                messages.append({"role": "user", "content": observation})
                continue

            # Priority 3: No tool call and answer, just reasoning or format error
            else:
                is_repetitive = analyze_repetition_ngram(content)
                is_overlong = count_words(content) > 2500
                if is_repetitive and is_overlong:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content.strip(),
                            "step_error": True,
                        }
                    )
                    prediction = "Repetition response"
                    termination = "repetition_detected"
                    return self._build_result(
                        question=question,
                        answer=answer,
                        messages=messages,
                        prediction=prediction,
                        termination=termination,
                        rounds=round,
                        start_time=start_time,
                    )

                observation = "Error: Invalid content format. Content must contain <tool_call> or <answer> tags. Let's try again."
                messages.append(
                    {
                        "role": "assistant",
                        "content": content.strip(),
                        "step_error": True,
                    }
                )
                messages.append({"role": "user", "content": observation})
                consecutive_bad_steps += 1
                if consecutive_bad_steps >= 3:
                    prediction = "Too many consecutive step errors."
                    termination = "consecutive_step_errors"
                    return self._build_result(
                        question=question,
                        answer=answer,
                        messages=messages,
                        prediction=prediction,
                        termination=termination,
                        rounds=round,
                        start_time=start_time,
                    )

            # Determine whether another round is feasible
            if num_llm_calls_available <= 0 and "<answer>" not in content:
                prediction = f"No answer found after {self.max_llm_calls} rounds."
                termination = f"answer not found after {self.max_llm_calls} rounds"
                return self._build_result(
                    question=question,
                    answer=answer,
                    messages=messages,
                    prediction=prediction,
                    termination=termination,
                    rounds=round,
                    start_time=start_time,
                )

        last_message_content = (
            messages[-1].get("content", "") if isinstance(messages[-1], dict) else ""
        )
        if last_message_content and "<answer>" in last_message_content:
            prediction = last_message_content.rsplit("<answer>", 1)[1].split("</answer>")[0].strip()
            termination = "answer"
        else:
            prediction = "No answer found."
            termination = "answer not found"
            if num_llm_calls_available == 0:
                termination = "exceed available llm calls"

        result = self._build_result(
            question=question,
            answer=answer,
            messages=messages,
            prediction=prediction,
            termination=termination,
            rounds=round,
            start_time=start_time,
        )

        print("\n🏁 DeepResearch completed:")
        print(f"   Rounds: {round}")
        print(f"   Time: {result['time_taken']:.1f}s")
        print(f"   Termination: {termination}")
        print(
            "   Token usage: prompt={prompt}, completion={completion}, max_prompt={max_prompt}".format(
                prompt=self.total_prompt_tokens,
                completion=self.total_completion_tokens,
                max_prompt=self.max_prompt_tokens,
            )
        )
        return result

    async def custom_call_tool(self, tool_name: str, tool_args: dict, **kwargs) -> str:
        """
        Execute tool calls with the available tools.

        Args:
            tool_name: Name of the tool to call
            tool_args: Arguments to pass to the tool

        Returns:
            Tool execution result as string
        """
        if tool_name in self.tools:
            try:
                # Ensure tool_args is a dict
                if not isinstance(tool_args, dict):
                    tool_args = {"query": tool_args} if tool_name == "search" else {}

                # Call the tool
                if hasattr(self.tools[tool_name], "call"):
                    tool_obj = self.tools[tool_name]
                    # Async tool
                    if asyncio.iscoroutinefunction(tool_obj.call):
                        result = await tool_obj.call(**tool_args)
                    else:
                        result = tool_obj.call(**tool_args)
                elif callable(self.tools[tool_name]):
                    # Direct callable
                    result = self.tools[tool_name](**tool_args)
                else:
                    result = f"Tool {tool_name} is not callable"

                return str(result)

            except Exception as e:
                return f"Error calling tool {tool_name}: {e}"
        else:
            available_tools = list(self.tools.keys())
            return f"Tool {tool_name} not found. Available tools: {available_tools}"

    def reset(self):
        """Reset the agent state (for compatibility with rLLM workflow)."""
        # Reset token counters for each new task
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    async def run(
        self,
        question: str,
        answer: str = None,
        images: list = None,
        **kwargs,
    ) -> dict:
        """
        Public interface for running the agent.

        Args:
            question: Research question to answer
            answer: Ground truth answer (optional, for evaluation)
            images: List of PIL images or OSS URL strings

        Returns:
            Result dictionary
        """
        self.reset()
        return await self._run(question, answer, images, **kwargs)


DeepResearchAgent = MultiTurnReactAgent
