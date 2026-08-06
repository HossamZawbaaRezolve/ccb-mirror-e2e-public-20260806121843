# Benchmark Runner

End-to-end benchmark runner for the conversational commerce pipeline.

Orchestrates the full flow: product index → golden dialog loading → multi-turn conversation generation (customer emulation + assistant agent) → Judgement v2 (grounding) scoring → per-run output artifacts.

**Script:** `src/benchmark/run_benchmark.py`


---

## Prerequisites

- Python 3.10+
- Dependencies: `pip install -r requirements.txt`
- Product feed JSON (`dvc-data/data/amazon_jeans_shop.json`, current seed dataset for the fashion domain)
- `.env` file with API credentials (copy from `.env.example`)
- Built txtai index (run `python scripts/build_txtai_index.py` first, or pass `--build-index`)

## Environment Variables

| Variable | Purpose | Required |
|---|---|---|
| `EMBEDDING_PROVIDER` | Embedding backend (`openai_compatible`, `huggingface`, `hashing`) | Yes |
| `EMBEDDING_MODEL` | Embedding model name | Yes |
| `EMBEDDING_BASE_URL` | Embedding API endpoint | For `openai_compatible` |
| `EMBEDDING_API_KEY` | Embedding API key | For `openai_compatible` |
| `AGENT_LLM_MODEL` | Assistant + customer-emulation LLM model. `--model` overrides this for the assistant only; the customer always uses this base value | Yes |
| `AGENT_LLM_BASE_URL` | LLM API endpoint | Yes |
| `AGENT_LLM_API_KEY` | LLM API key | Yes |
| `AGENT_LLM_TEMPERATURE` | LLM temperature (default: 0) | No |
| `AGENT_MAX_TOOL_ROUNDS` | Max LLM tool-call rounds per turn (default: 3) | No |
| `JUDGE_ENDPOINT` | Judgement v2 API base URL | For scoring |
| `JUDGE_TOKEN` | Judgement v2 API bearer token | For scoring |
| `JUDGE_LLM` | LLM model for judge evaluation (default code fallback: `openai:gpt-5.2`) | No |
| `JUDGE_REASONING_EFFORT` | Reasoning effort for gpt-5.2 (default: `low` → gpt-5.2-low) | No |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy and fill in credentials
cp .env.example .env

# 3. Build the search index (one-time)
python scripts/build_txtai_index.py

# 4. Run the benchmark
PYTHONPATH=src python -m benchmark.run_benchmark --model gpt-oss-20B
```

## Example Commands

All commands below assume `PYTHONPATH=src` is set (or exported).

```bash
# Run full benchmark on hard-20 with gpt-oss-20B
python -m benchmark.run_benchmark \
    --dialogs dvc-data/data/amazon_jeans_sample_20.json \
    --model gpt-oss-20B

# Run with Qwen3-30B, limit to 5 scenarios
python -m benchmark.run_benchmark \
    --dialogs dvc-data/data/amazon_jeans_sample_20.json \
    --model Qwen3-30B \
    --limit 5

# Run with tool-call messages included in conversation output
python -m benchmark.run_benchmark \
    --dialogs dvc-data/data/amazon_jeans_sample_20.json \
    --model Kimi-K2.5 \
    --output-dir dvc-data/artifacts/fashion \
    --include-tool-messages

# Re-judge only scenarios with null judgement in existing artifacts
python -m benchmark.run_benchmark \
    --model Qwen3.5-122B-A10B \
    --output-dir dvc-data/artifacts/fashion \
    --rejudge-nulls

# Skip judge scoring (conversation generation only)
python -m benchmark.run_benchmark \
    --model gpt-oss-20B \
    --skip-judge

# Use mock RAG refinement (no LLM reranking, faster)
python -m benchmark.run_benchmark \
    --model gpt-oss-20B \
    --mock

# Auto-build index if missing
python -m benchmark.run_benchmark \
    --model gpt-oss-20B \
    --build-index

# Run with Rezolve QP-style markdown product cards and tool messages
python -m benchmark.run_benchmark \
    --model Kimi-K2.5 \
    --include-tool-messages \
    --response-format markdown

# Run multiple models in parallel
python -m benchmark.run_benchmark \
    --models gpt-oss-20B,Qwen3-30B,Kimi-K2.5 \
    --skip-judge \
    --include-tool-messages \
    --output-dir dvc-data/artifacts/fashion

# Run 2 models in parallel with limited concurrency
python -m benchmark.run_benchmark \
    --models gpt-oss-20B,Kimi-K2.5 \
    --max-workers 2 \
    --skip-judge
```

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--dialogs` | `dvc-data/data/amazon_jeans_sample_20.json` | Golden dialogs JSON file (current seed set; fashion domain support is category-agnostic) |
| `--model` | `gpt-oss-20B` | Model key from registry or raw model identifier |
| `--models` | *(none)* | Comma-separated model keys to run in parallel (e.g. `gpt-oss-20B,Qwen3-30B,Kimi-K2.5`) |
| `--max-workers` | number of models | Max parallel threads when using `--models` |
| `--output-dir` | `dvc-data/artifacts` | Base output directory |
| `--limit` | all | Max number of dialog scenarios to process |
| `--max-turns` | 10 | Max conversation turns per scenario |
| `--skip-judge` | off | Skip Judgement v2 scoring |
| `--judge-endpoint` | from `JUDGE_ENDPOINT` env | Override judge API endpoint |
| `--judge-llm` | `openai:gpt-5.2` | Override judge LLM (env `JUDGE_LLM`; code default gpt-5.2) |
| `--judge-reasoning-effort` | `low` for gpt-5.2 | Reasoning effort (env `JUDGE_REASONING_EFFORT`; gpt-5.2-low profile) |
| `--build-index` | off | Force rebuild of txtai index |
| `--mock` | off | Use heuristic RAG refinement instead of LLM reranking |
| `--include-tool-messages` | off | Include `role=tool` messages (tool calls + results) in conversation output |
| `--response-format` | `list` | RAG refinement response format: `list` (structured JSON) or `markdown` (Rezolve QP-style product cards) |
| `--env-file` | `.env` | Path to dotenv file |
| `--rejudge-nulls` | off | Re-judge only scenarios with `null` judgement in existing outputs, then exit |

## Available Model Keys

The authoritative registry lives in [src/benchmark/models.py](../src/benchmark/models.py) (`MODEL_REGISTRY`). At time of writing it contains the following keys (provider prefix in the model ID determines routing):

| Key | Model ID |
|---|---|
| `gpt-oss-20B` | `deepinfra:openai/gpt-oss-20b` |
| `gpt-oss-120B` | `nebius:openai/gpt-oss-120b` |
| `Qwen3-30B` | `nebius:Qwen/Qwen3-30B-A3B-Instruct-2507` |
| `Qwen3-32B` | `nebius:Qwen/Qwen3-32B` |
| `Qwen3.5-35B-A3B` | `dashscope:qwen3.5-35b-a3b` |
| `Qwen3.5-35B-A3B-DI` | `deepinfra:Qwen/Qwen3.5-35B-A3B` |
| `Qwen3.5-27B` | `dashscope:qwen3.5-27b` |
| `Qwen3.5-27B-DI` | `deepinfra:Qwen/Qwen3.5-27B` |
| `Qwen3.5-122B-A10B` | `dashscope:qwen3.5-122b-a10b` |
| `Qwen3.5-122B-A10B-DI` | `deepinfra:Qwen/Qwen3.5-122B-A10B` |
| `Qwen3.5-122B-A10B-Rezolve` | `rezolve:rezolve-qwen3.5-122b-a10b` (not on garden) |
| `Gemma-3-27B` | `nebius:google/gemma-3-27b-it` |
| `Gemma-4-26B-A4B` | `siliconflow:google/gemma-4-26B-A4B-it` |
| `Gemma-4-26B-A4B-Rezolve` | `rezolve:rezolve-general-conversational-m-v2-preview` |
| `Gemma-4-31B-Rezolve` | `rezolve:rezolve-general-conversational-l-v2-preview` |
| `Aion` / `Aion-Custom-Prompts` | `rezolve-aion-gpt-oss-20b-r4-2e` |
| `Gemma4-31B` | `deepinfra:google/gemma-4-31b-it` |
| `Gemma4-31B-Rezolve` | `rezolve:rezolve-gemma4-31b` (v2 reproduction) |
| `Kimi-K2.5` | `deepinfra:moonshotai/Kimi-K2.5` |
| `Kimi-K2.5-Nebius` | `nebius:moonshotai/Kimi-K2.5` |
| `Kimi-K2.6` | `nebius:moonshotai/Kimi-K2.6` |
| `Kimi-K2.6-Rezolve` | `rezolve:rezolve-kimi-k26` (v2 reproduction) |
| `Rezolve-Toolcalling-M-V1` | `rezolve:rezolve-oss-20b-ft` |
| `Rezolve-Toolcalling-M-V1-Azure` | `rezolve-azure:rezolve-oss-20b-ft` (same checkpoint; Azure ML online endpoint) |
| `Rezolve-Toolcalling-L-V1` | `rezolve:rezolve-general-toolcalling-l-v1` |
| `Rezolve-Omni-Toolcalling-L-V1` | `rezolve:rezolve-omni-toolcalling-l-v1` |
| `Rezolve-Conversational-M-V1` | `rezolve:rezolve-general-conversational-m-v1` |
| `Rezolve-Conversational-L-V1` | `rezolve:rezolve-general-conversational-l-v1` |

You can also pass a raw model identifier directly: `--model deepinfra:Qwen/Qwen3-32B`.

### Azure ML online endpoint (Rezolve-Toolcalling-M-V1-Azure)

Use the dedicated Azure ML env vars (not the garden URL) and `Primary_API_Key` as the bearer token:

```powershell
$env:REZOLVE_AZURE_ML_URL = "<rezolve-azure-ml-endpoint>"
$env:REZOLVE_AZURE_ML_API_KEY = $env:Primary_API_Key   # from .env
$env:SCENARIO_TIMEOUT = "900"   # Azure can exceed the default 300s wall-clock
python -m benchmark.run_benchmark --model Rezolve-Toolcalling-M-V1-Azure ...
```

Do **not** point `REZOLVE_MODEL_GARDEN_URL` at the Azure host — garden (`Rezolve-Toolcalling-M-V1`) and Azure (`…-Azure`) resolve through separate env vars so a forgotten swap cannot silently benchmark the same endpoint twice.

Auth must use `Authorization: Bearer` (the `api-key` header returns 403 on this endpoint).

The `--model` flag overrides the `AGENT_LLM_MODEL` env var for the **assistant agent only** (the model under test); base URL and API key are resolved from the model ID's provider prefix. The **customer emulation agent always uses the base `AGENT_LLM_*` config** (`AGENT_LLM_MODEL`, `AGENT_LLM_BASE_URL`, `AGENT_LLM_API_KEY`) at temperature 0, so every model under test faces an identical simulated buyer — see [`run_benchmark.py`](../src/benchmark/run_benchmark.py) (`llm_config = replace(config.llm, ...)` for the assistant vs. the untouched `config.llm` for the customer).

## RAG Refinement Response Format

The `RAGRefiner` supports two response formats via its `response_format` parameter:

| Format | Description |
|---|---|
| `"markdown"` | Deterministic Rezolve QP-style Markdown product cards built from the structured results. Each product is rendered with title, SKU, availability, price, attributes, description, and reranking reason. No extra LLM call — formatting is done programmatically. |
| `"list"` **(default)** | Structured JSON reranking — returns ranked SKUs with per-item reasons. No markdown is generated. Used by the benchmark runner to keep results reproducible. |

Both modes always return the structured `results` list (for tracing/logging) alongside a `markdown` key. In `"list"` mode the markdown key is empty; in `"markdown"` mode it contains the rendered product cards.

> **Note:** The default `response_format="list"` keeps benchmark artifacts reproducible with no markdown overhead. Use `--response-format markdown` (CLI) or `response_format="markdown"` (constructor) for user-facing product cards.

## Output Artifacts

The current canonical layout is `artifacts/fashion-5-runs/<model_tag>/run-N/` (5 runs per model, each run isolated in its own subdirectory). Aggregate `variance-report.json` lives at `artifacts/fashion-5-runs/<model_tag>/`.

Each `run-N/` directory contains:

| File | Contents |
|---|---|
| `benchmark-report.json` | Full report: conversations, turn details, latency, judgements, `judge_llm`, `dialog_hash`, `run_index` |
| `conversations.json` | Generated conversations only (dataset-generation compatible format) |
| `judge-results.json` | Per-scenario 5-rubric scores (incl. grounding) with justifications |
| `tool-traces.jsonl` | Per-tool invocations (`tool_name`, `tool_input`, …). Fresh full runs write live timestamps; `--scenarios` resume **appends** (does not wipe). If rebuilt from `result_dialog`, see sibling `tool-traces.provenance.json` (no synthetic timestamps). Scoring uses inlined tool messages in `benchmark-report.json`, not this file. |
| `summary.txt` | Human-readable run summary with judge score averages |
| `run-error.json` | Only present if the run crashed (single-run failure isolated) |
| `ALL-RUNS-FAILED.txt` | Only present if every run for the model failed |

At the model-root level:

| File | Contents |
|---|---|
| `variance-report.json` | Aggregate mean / std / min / max per rubric across all 5 runs (regenerated by `scripts/rebuild_variance.py`) |
| `best-run.txt` | Pointer to the highest-total run-N (auxiliary, biased upward) |
| `.lock` | PID lock written by `launch_detached.ps1` to prevent collisions |

## Tool-Call Runs (`--include-tool-messages`)

By default, the runner saves only `user` and `assistant` messages. When `--include-tool-messages` is passed, the runner also saves the intermediate `assistant` tool-call request and the `role=tool` result between the user message and the final assistant response.

### When to Use

- You need full visibility into the assistant's search and RAG refinement pipeline per turn.
- You want to debug which `catalog_search` queries the LLM generates and what results come back.
- You are building downstream tooling that consumes tool-call metadata.

### Output Directory Convention

To keep tool-call artifacts separate from the default run, use a distinct `--output-dir` (see Example Commands above).

### Conversation Message Structure

With the flag enabled, each assistant turn produces 4 messages instead of 2:

```
1. {"role": "user", "content": "..."}           ← customer message
2. {"role": "assistant", "content": null,        ← LLM-generated tool call request
    "tool_calls": [{"type": "function",
      "function": {"name": "catalog_search", "arguments": "..."}}]}
3. {"role": "tool", "name": "catalog_search",    ← tool result (RAG-refined)
    "content": "[{sku, title, price, reason, ...}, ...]"}
4. {"role": "assistant", "content": "..."}       ← final response to customer
```

The LLM decides autonomously whether and when to call tools — the tool call in step 2 is generated by the LLM, not hardcoded. The LLM may also issue multiple tool-call rounds per turn (up to `max_tool_rounds`, default 3).

### Judge Compatibility

The judge only evaluates `user`/`assistant` messages. Before calling the Judgement v2 API, the runner strips:
- `assistant` messages with `tool_calls` (the tool-call request, message 2 above)
- `tool` messages (the tool result, message 3 above)

This means judge scores are **not affected** by the `--include-tool-messages` flag itself. Any score differences between runs are due to natural LLM output variance, not judging methodology.

### Judge Reliability and Recovery

The judge client uses retry logic for transient failures:
- Retries on timeout/connection errors and HTTP `429`, `502`, `503`, `504`
- Exponential backoff: `10s`, `20s`, `40s`

If a prior run still contains `null` judgements (for example from a temporary judge outage), recover those results without rerunning conversations using the dedicated sweep script:

```bash
python scripts/rejudge_run_nulls.py artifacts/fashion-5-runs
```

This is the same sweep invoked automatically by `scripts/finalize_batch.py` as step 1. It patches `judge-results.json` and the per-scenario rubric scores in `benchmark-report.json` in-place across every `run-N/` subdir.

### Implementation Notes

Robustness updates (`request_judgement` retry logic, `rejudge_nulls`, `_write_model_outputs`) live in [src/benchmark/run_benchmark.py](../src/benchmark/run_benchmark.py).

## Pipeline Architecture

```
Golden Dialog (JSON)
    │
    ▼
┌────────────────────────┐
│ Customer Emulation LLM │ ── follows golden dialog intent/flow
└────────┬───────────────┘
         │ user message
         ▼
┌────────────────────────┐    ┌──────────────┐    ┌─────────────┐
│ PureLLMAssistantAgent  │───▶│ CatalogSearch │───▶│  RAGRefiner │
│  (LLM tool-call loop)  │◀───│ (txtai+FAISS) │◀───│ (LLM/mock)  │
└────────┬───────────────┘    └──────────────┘    └─────────────┘
         │ assistant message
         ▼
    ┌─────────┐
    │ Repeat  │ until #END_OF_DIALOGUE or max_turns
    └─────────┘
         │
         ▼
┌────────────────────────┐
│   Judgement v2 API     │ ── 4 rubric scores + justifications
└────────────────────────┘
         │
         ▼
    Output Artifacts
```

## Dialog Sets

| File | Description |
|---|---|
| `dvc-data/data/amazon_jeans_sample_20.json` | Hard subset of 20 dialogs (default) — selected based on smaller-model failures |

## Judgement v2 Rubrics (Grounding Endpoint)

5 binary rubrics (0 or 1 each, max total = 5), evaluated via `/judgement/v2/rubrics-per-full-conversation-with-grounding`.

## Post-Batch Finalization

After every batch (initial run or recovery sweep), run the end-of-batch chain to refresh aggregates and gate on data integrity:

```bash
python scripts/finalize_batch.py                 # default: artifacts/fashion-5-runs
python scripts/finalize_batch.py <output_dir>    # other root
```

This chains, in order:

1. `scripts/rejudge_run_nulls.py` — sweep silent judge nulls
2. `scripts/rebuild_variance.py` — regenerate `variance-report.json` for every model
3. `scripts/audit_runs.py 1 2 3 4 5` — validate every `run-N/` directory's file-triad consistency, judgement coverage, rubric set, binary scores, `judge_llm`, `dialog_hash`


A non-zero exit code from step 4 is propagated as the script's overall exit, so CI / launchers can block on doc drift.

## Multi-Judge Agreement Study (LLM-585)


## Recovering Failed Scenarios (n < 100)

Individual scenarios may fail due to provider-side timeouts (`SCENARIO_TIMEOUT = 300s`). To rerun just the failed scenarios in a specific run without disturbing siblings:

```bash
python scripts/rerun_failed_scenarios.py \
    --model Qwen3-32B \
    --run 4 \
    --scenarios clara_o\'sullivan_2,santiago_zavala_13
```

The merge is by NFKD/casefold-normalized `scenario_id`, never by positional index, so it is safe to rerun any subset.

## Detached Launch (Survives Terminal Kills)

On Windows, use `scripts/launch_detached.ps1` to spawn the benchmark via `Start-Process -WindowStyle Hidden`. The benchmark then survives VS Code terminal cleanup that previously SIGTERMed parent shells. The launcher also:

- Writes a `<output_dir>/<model>/.lock` PID file and refuses to start if a live PID owns it.
- Passes `--judge-llm openai:gpt-4.1` by default (guards against the empty-`judge_llm` regression).
- Routes per-batch logs to `<output_dir>/_logs/<batch>-<stamp>.{out,err,pid}.log`.

```powershell
.\scripts\launch_detached.ps1 `
    -BatchName "batch-A" `
    -Models "Rezolve-Toolcalling-L-V1,gpt-oss-120B" `
    -OutputDir "artifacts/fashion-5-runs" `
    -MaxWorkers 4
```

## Agent Communication Protocol

The benchmark runner orchestrates two agents via a shared conversation list. This section documents the communication contract for porting to other repositories.

### Turn-by-Turn Flow

```
Turn 0:
  Customer <- golden_messages[0]["content"]  (seeded, not LLM-generated)
  conversation += [{"role": "user", "content": customer_msg}]

  Assistant <- assistant.run(user_query=customer_msg, conversation_history=[])
    If include_tool_messages: conversation += [tool_messages...]
    conversation += [{"role": "assistant", "content": assistant_msg}]

Turn 1..N:
    customer_view <- conversation filtered to role in {"user","assistant"}
                                     and assistant messages without tool_calls
    Customer <- customer.generate_turn(system_prompt, customer_view)
                            If output contains "#END_OF_DIALOGUE" -> stop loop (before append)
  conversation += [{"role": "user", "content": customer_msg}]

  Assistant <- assistant.run(user_query=customer_msg, conversation_history=conversation[:-1])
    If include_tool_messages: conversation += [tool_messages...]
    conversation += [{"role": "assistant", "content": assistant_msg}]

Termination: "#END_OF_DIALOGUE" in customer_msg  OR  turn >= max_turns (10)
```

### Key Asymmetry

| | Customer Emulation | Assistant Agent |
|---|---|---|
| **Input** | System prompt + **full conversation history** | User message + **conversation history** (multi-turn context) |
| **Output** | Plain `str` | `dict` with `assistant_message`, `top_results`, `refinement_summary`, `tool_messages` |
| **State** | Stateless -- gets full history each call | Stateless -- gets full history each call via `conversation_history` param |
| **LLM call** | Direct `chat.completions.create` | LLM tool-call loop: LLM decides when to call `catalog_search` / `add_to_cart` |
| **Termination** | Emits `#END_OF_DIALOGUE` | Never terminates -- only responds |

### Interfaces for Porting

**Customer agent -- 2 methods:**
```python
build_system_prompt(golden_messages: list[dict]) -> str
generate_turn(system_prompt: str, conversation: list[dict]) -> str
```

**Assistant agent -- 1 method:**
```python
run(user_query: str, top_k: int = 10, conversation_history: list[dict] | None = None) -> dict[str, Any]
# Must return at minimum: {"assistant_message": str}
# conversation_history: prior turns for multi-turn context (excluding current user message)
```

**Conversation loop -- the orchestrator:**
```python
run_conversation(customer, assistant, golden_messages, max_turns) -> dict
# Returns: result_dialog, turn_details, num_turns, total_latency_seconds
```

### Porting Notes

1. **The assistant receives multi-turn context** -- it receives the current user message plus `conversation_history` (all prior turns excluding the current message). The LLM uses this context to maintain coherent multi-turn conversations.
2. **The assistant uses LLM-driven tool calling** -- the LLM autonomously decides when to call `catalog_search` or `add_to_cart` via the OpenAI tool-calling protocol. Tool calls are not hardcoded.
3. **The customer is context-aware** -- it receives the full conversation history each call so it can track the dialog flow and decide when to end.
4. **The conversation list uses the OpenAI message format** -- `{"role": "user"|"assistant"|"tool", "content": "..."}`. Tool messages are included when `--include-tool-messages` is set.
5. **Termination is customer-driven** -- only the customer can end the conversation via `#END_OF_DIALOGUE`. The assistant always responds.
6. **Turn 0 is seeded** -- the first customer message comes directly from the golden dialog, not from the LLM, to ensure a meaningful opener.
7. **Parallel model execution** -- when using `--models`, all models run concurrently via `ThreadPoolExecutor`. Each thread creates its own agent instances; only the txtai index and search tool are shared (read-only).
