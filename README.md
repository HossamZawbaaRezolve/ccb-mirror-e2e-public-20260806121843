# Conversational Commerce Benchmark

An open, reproducible benchmark for evaluating large language models as shopping
assistants in multi-turn, tool-using conversations grounded in a real product
catalog.

## What it measures

The benchmark scores how well an LLM helps a customer accomplish realistic
shopping tasks across a multi-turn dialogue: understanding intent, searching a
product catalog, grounding answers in retrieved results, calling tools (e.g.
add-to-cart), and driving the conversation to a useful outcome. The system under
test is the **LLM**, not the retrieval engine.

## How it works

1. **Product feed + retrieval** - a product catalog (Amazon Reviews 2023,
   fashion subset) is indexed with the open-source vector store
   [txtai](https://github.com/neuml/txtai) using Qwen3-Embedding via any
   OpenAI-compatible endpoint. A catalog-search tool returns the top matches,
   with optional RAG refinement.
2. **Scenarios + customer simulation** - each run starts from a frozen shopping
   scenario; a simulated customer drives a multi-turn conversation with the
   assistant model.
3. **Rubric judge** - completed conversations are scored by a rubric-based judge
   (5 binary rubrics, total 0-5) that returns per-rubric scores and
   justifications.

## Quick start

```bash
pip install -r requirements.txt

# 1. Copy the env template and fill in embedding / agent-LLM / judge credentials
cp .env.example .env

# 2. Get the dataset (catalog, prebuilt index, scenarios) - see DATA.md
#    (distributed via GitHub Releases).

# 3. Build the retrieval index (or use the prebuilt one from the release):
python scripts/build_txtai_index.py

# 4. Run the benchmark:
python -m benchmark.run_benchmark --help
```

Full options and the end-to-end workflow are in
[docs/benchmark-run-guide.md](docs/benchmark-run-guide.md); dataset download,
layout, and versioning are in [DATA.md](DATA.md).

## Repository layout

| Path | Contents |
|------|----------|
| `src/benchmark/` | Benchmark runner, conversation loop, judge, scoring |
| `src/llm537/` | Open-source retrieval stack (txtai index, RAG refinement, agent runtime) |
| `scripts/` | Index build, RAG-refinement eval, pure-LLM demo, run ops |
| `prompts/` | Assistant system-prompt variants |
| `integrations/` | Dataset-generation adapter |
| `config/` | Run configuration |
| `tests/` | Unit and integration tests |

## Scoring & reproducibility

Conversations are scored on 5 binary rubrics (total 0-5) via a rubric-based
judgement endpoint that you configure through the `JUDGE_*` variables in `.env`
(see [docs/benchmark-run-guide.md](docs/benchmark-run-guide.md)). Cross-model
score gaps are reported with a paired BCa bootstrap 95% confidence interval
(5,000 resamples, fixed seed) via the vendored
[`src/benchmark/bootstrap_compare/`](src/benchmark/bootstrap_compare/) library,
so leaderboard differences come with calibrated uncertainty.

## Dataset & license

The product catalog derives from the public
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) dataset; scenarios
are grounded in common shopping intents. See [DATA.md](DATA.md) for download,
layout, and versioning.