#!/usr/bin/env bash
# AgenticInterleave on NoteVQA (N=252) with Qwen3.5-397B-A17B-FP8.
#
# Reproduces the agentic-search runs of the paper: a single ReAct agent with
# search / image_search / visit / text_to_image_search tools that interleaves
# retrieved images into its final answer.
#
# All endpoints come from the environment; fill in your own model servers and
# API keys before running.
set -euo pipefail

# ── QA agent model (OpenAI-compatible vLLM endpoint) ─────────────────────────
export QA_BASE_URL="${QA_BASE_URL:-http://localhost:21234/v1}"
export QA_MODEL="${QA_MODEL:-Qwen3.5-397B-A17B-FP8}"
export QA_API_KEY="${QA_API_KEY:-EMPTY}"

# ── Judge model (answer grading; defaults to the QA endpoint) ────────────────
export JUDGE_BASE_URL="${JUDGE_BASE_URL:-$QA_BASE_URL}"
export JUDGE_MODEL="${JUDGE_MODEL:-$QA_MODEL}"

# ── visit-tool content-extraction model (webpage summarisation) ──────────────
export EXTRACT_URL="${EXTRACT_URL:-$QA_BASE_URL}"
export EXTRACT_MODEL="${EXTRACT_MODEL:-$QA_MODEL}"

# ── Web / image search (Google Serper, https://serper.dev) ───────────────────
: "${SERPER_API_KEY:?Set SERPER_API_KEY (https://serper.dev)}"

# ── Optional webpage readers used by the visit tool ───────────────────────────
export JINA_API_KEY="${JINA_API_KEY:-}"
export ZHIPU_API_KEY="${ZHIPU_API_KEY:-}"

# ── Search filesystem cache ───────────────────────────────────────────────────
export SEARCH_CACHE_DIR="${SEARCH_CACHE_DIR:-./cache}"

# ── Optional HTTP proxy for outbound search/visit traffic only.
#    LLM traffic goes direct to your endpoints; keep them in no_proxy.
if [[ -n "${HTTP_PROXY:-}" ]]; then
  export http_proxy="$HTTP_PROXY"
  export https_proxy="${HTTPS_PROXY:-$HTTP_PROXY}"
  export TOOL_HTTPS_PROXY="${HTTPS_PROXY:-$HTTP_PROXY}"
  export no_proxy="${NO_PROXY:-localhost,127.0.0.1}"
  export NO_PROXY="$no_proxy"
fi

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DATA_ROOT="${EVAL_DATA_ROOT:?Set EVAL_DATA_ROOT (directory holding the NoteVQA eval json)}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/outputs}"
mkdir -p "$OUTPUT_DIR"

cd "$SCRIPT_DIR"

python eval_runner_interleaved.py \
    --dataset xhs-note-data-en \
    --eval-data-root "$EVAL_DATA_ROOT" \
    --engine-type openai \
    --model "$QA_MODEL" \
    --base-url "$QA_BASE_URL" \
    --api-key "$QA_API_KEY" \
    --system-prompt search_visit \
    --search-engine google \
    --parallel-tasks 32 \
    --temperature 0.7 \
    --top-p 0.9 \
    --output-dir "$OUTPUT_DIR"
