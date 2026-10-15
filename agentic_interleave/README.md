# AgenticInterleave

A single-agent ReAct framework for retrieval-supported **image-interleaved**
answer generation (paper: *NoteVQA*, §AgenticInterleave).

The agent answers a visual question by iterating over four tools
(`search`, `image_search`, `visit`, `text_to_image_search`) and, per its system
prompt protocol, embeds retrieved images for every central visual entity of the
answer via `<image>{"candidate_images": N}</image>`-style tags.

## Layout

| File | Role |
|---|---|
| `deepresearch_agent.py` | ReAct agent loop + system prompts (incl. the mandatory image-embedding protocol) |
| `deepresearch_workflow.py` | Episode-level workflow wrapper (rllm `Workflow`) |
| `deepresearch_tools_async_executor.py` | Async tool registry/executor |
| `tools/search_tool.py` | Web search (Google Serper; optional internal Bing fallback) |
| `tools/image_search_tool.py` | Image search (Serper images) |
| `tools/text_to_image_search_tool.py` | Text→image search variant |
| `tools/visit_tool.py` | Webpage reading (Jina Reader / Zhipu reader) |
| `tools/search_cache.py` | Filesystem cache for all search/image calls |
| `engines.py` | `ThinkingOpenAIEngine` — captures vLLM `reasoning_content` into traces |
| `eval_runner_interleaved.py` | Unified evaluation runner (agent episodes, parallel tasks, per-sample traces) |
| `run_agentic_interleave.sh` | Paper main-run entry point (Qwen3.5-397B-A17B-FP8) |
| `process_image_tags.py`, `process_trace_image_tags.py` | Post-hoc `<image>`-tag resolution / trace post-processing |
| `data_loaders/`, `rewards/` | Dataset loaders and reward functions used by the runner |

## Requirements

- Python ≥ 3.10; `pip install openai pillow json5 aiohttp`
- [`rllm`](https://github.com/Agentica/rllm) (agent/workflow engine layer).
  `--engine-type openai` (default) needs only a vanilla install; adapters for
  closed-source baselines (`claude/gemini/seed/gpt/kimi`) come from an extended
  fork and degrade gracefully when absent.

## Quick start

```bash
export SERPER_API_KEY=...            # https://serper.dev
export QA_BASE_URL=http://localhost:8000/v1
export QA_MODEL=your-model
export EVAL_DATA_ROOT=/path/to/notevqa_eval_data
bash run_agentic_interleave.sh
```

## Environment variables

| Variable | Used by | Purpose |
|---|---|---|
| `QA_BASE_URL` / `QA_MODEL` / `QA_API_KEY` | agent | QA model endpoint (OpenAI-compatible) |
| `JUDGE_BASE_URL` / `JUDGE_MODEL` | runner | answer-grading judge |
| `EXTRACT_URL` / `EXTRACT_MODEL` | visit tool | webpage content extraction |
| `SERPER_API_KEY` | search / image_search | Google Serper key (**required**) |
| `JINA_API_KEY` / `ZHIPU_API_KEY` | visit tool | optional webpage readers |
| `BING_API_URL` / `BING_ACCESS_KEY` | search tool | optional Bing fallback |
| `SEARCH_CACHE_DIR` | tools | search cache root (default `./cache`) |
| `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` | run script | optional outbound proxy for tools only |

All other model endpoints default to `http://localhost:8000` placeholders —
point them at your own servers via the corresponding env variables.
