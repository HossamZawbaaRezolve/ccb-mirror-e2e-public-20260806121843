# Dataset

The benchmark dataset is distributed via **GitHub Releases** on this repository:

    https://github.com/rezolved/conversational-commerce-benchmark/releases

Download the `data-vX.Y.zip` asset from the release that matches your code version.

## Layout

    data-vX.Y/
      data/amazon_jeans_shop.json      <- product catalog (amazon-reviews-2023)
      artifacts/txtai-amazon-jeans/    <- pre-built txtai vector index
      artifacts/catalog-metadata.json
      artifacts/txtai-index-settings.json
      scenarios/                       <- 200 frozen shopping scenarios
      conversations/                   <- multi-turn conversations per model x run
      judge_scores/                    <- rubric scores + LLM justifications

Unzip and point the `*_PATH` variables in your `.env` to the extracted folder
(see `.env.example`).

## Versioning

Dataset versions are pinned to release tags (e.g. `v2.0`, `v3.0`).
Always use the data asset from the same tag as the code so benchmark
results stay comparable across runs.

## Judge endpoint

The benchmark runner scores conversations via a rubric-based judge endpoint.
Set `JUDGE_LLM=openai:gpt-4o` (or another strong OpenAI-compatible model) and
implement the `/judgement/v2/rubrics_per_full_conversation` interface locally,
or refer to `src/benchmark/judge.py` for the expected request/response schema.