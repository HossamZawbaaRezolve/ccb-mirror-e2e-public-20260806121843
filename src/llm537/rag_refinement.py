from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from .config import LLMConfig
from .reasoning_strip import strip_thinking
from .search_tool import metadata_search_text, tokenize


RERANK_PROMPT = """You are an e-commerce recommendation ranker.
You receive a user query and top-k catalog candidates.

Return strict JSON with:
{
  "summary": "one paragraph",
  "ranked_skus": ["sku1", "sku2", "..."],
  "reasons_by_sku": {"sku1":"...", "sku2":"..."}
}

Rules:
- Prioritize intent fit: product type, gender, color/style words, and any budget clues.
- Keep only SKUs that appear in the input candidates.
- Preserve at most 10 SKUs.
- If uncertain, keep original order.
"""


TRANSIENT_REFINER_ERROR_MARKERS = (
    "error code: 429",
    "error code: 500",
    "error code: 502",
    "error code: 503",
    "error code: 504",
    "rate limit",
    "model busy",
    "retry later",
    "timeout",
    "temporarily unavailable",
    "inference error",
)


def _is_transient_refiner_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in TRANSIENT_REFINER_ERROR_MARKERS)


@dataclass
class RAGRefiner:
    llm_config: LLMConfig
    mock_mode: bool = False
    response_format: str = "list"  # "list" or "markdown"

    def _heuristic_refine(self, query: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        query_tokens = tokenize(query)
        rescored: list[tuple[float, dict[str, Any]]] = []
        for candidate in candidates:
            overlap = len(
                query_tokens.intersection(tokenize(metadata_search_text(candidate)))
            )
            score = float(candidate.get("score", 0.0)) + (0.01 * overlap)
            rescored.append((score, candidate))

        rescored.sort(key=lambda item: item[0], reverse=True)
        ranked = [candidate["sku"] for _, candidate in rescored]
        reasons = {
            candidate["sku"]: "Heuristic overlap with query terms and original vector score"
            for _, candidate in rescored
        }
        return {
            "summary": "Ranked with heuristic overlap because LLM mode is disabled.",
            "ranked_skus": ranked,
            "reasons_by_sku": reasons,
        }

    def _llm_refine(self, query: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        client = OpenAI(api_key=self.llm_config.api_key, base_url=self.llm_config.base_url)
        payload = {
            "query": query,
            "candidates": candidates,
        }
        max_attempts = 8
        last_error: Exception | None = None
        for attempt in range(max_attempts):
            try:
                completion = client.chat.completions.create(
                    model=self.llm_config.model,
                    temperature=self.llm_config.temperature,
                    messages=[
                        {"role": "system", "content": RERANK_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                    response_format={"type": "json_object"},
                )
                break
            except Exception as exc:
                last_error = exc
                if attempt == max_attempts - 1 or not _is_transient_refiner_error(exc):
                    raise
                time.sleep(min(30, 5 * (attempt + 1)))
        else:
            raise RuntimeError("RAG refinement failed without raising an error") from last_error

        # Reasoning blocks would make the JSON unparseable and silently drop the
        # rerank to the heuristic path, so remove them before decoding.
        content = strip_thinking(completion.choices[0].message.content or "") or "{}"
        # Strip control characters that some models embed inside JSON strings
        sanitized = re.sub(r"[\x00-\x1f\x7f]", " ", content)
        try:
            data = json.loads(sanitized)
        except json.JSONDecodeError:
            return self._heuristic_refine(query, candidates)
        return {
            "summary": data.get("summary", ""),
            "ranked_skus": data.get("ranked_skus", []),
            "reasons_by_sku": data.get("reasons_by_sku", {}),
        }

    def refine(self, query: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        if not candidates:
            return {
                "summary": "No candidates to refine.",
                "markdown": "No products found.",
                "ranked_skus": [],
                "reasons_by_sku": {},
                "results": [],
            }

        use_llm = not self.mock_mode and bool(self.llm_config.api_key)

        # Always produce the structured list (needed for traceability)
        if use_llm:
            raw_refined = self._llm_refine(query=query, candidates=candidates)
        else:
            raw_refined = self._heuristic_refine(query=query, candidates=candidates)

        by_sku = {candidate["sku"]: candidate for candidate in candidates}
        ordered_results: list[dict[str, Any]] = []
        for rank, sku in enumerate(raw_refined["ranked_skus"], start=1):
            if sku not in by_sku:
                continue
            candidate = dict(by_sku[sku])
            candidate["rank"] = rank
            candidate["reason"] = raw_refined["reasons_by_sku"].get(sku, "")
            ordered_results.append(candidate)

        if not ordered_results:
            ordered_results = list(candidates)

        # Build Rezolve QP-style markdown cards from structured results
        if self.response_format == "markdown":
            from .agent_runtime import _product_to_markdown
            sections = []
            for item in ordered_results[:10]:
                sections.append(_product_to_markdown(item))
            markdown = "\n\n---\n\n".join(sections) if sections else "No suitable products found."
        else:
            markdown = ""

        return {
            "summary": raw_refined.get("summary", ""),
            "markdown": markdown,
            "results": ordered_results[:10],
        }
