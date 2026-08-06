"""Shared model cohort for the fashion 5-run analyses (LLM-580 / LLM-581).

Single source of truth for the comparison pool so the build script
(``build_model_breaking_subset.py``) and the consistency analysis
(``judge_consistency_analysis.py``) can't drift apart.

Every model in ``POOL`` has 5-run artifacts under
``dvc-data/artifacts/fashion-5-runs/`` scored by the same judge
(``openai:gpt-4.1``). ``EXCLUDED`` lists the non-tool-calling models that are
present in that directory but intentionally left out of the cohort.
"""
from __future__ import annotations

# 16 tool-calling models - top-tier, mid-tier, and smaller/weaker capabilities.
# Includes Azure ML hosting of the same M-V1 checkpoint as a separate cohort entry.
POOL: dict[str, str] = {
    # top-tier
    "Kimi-K2.5": "top",
    "Qwen3.5-122B-A10B": "top",
    "gpt-oss-120B": "top",
    "Kimi-K2.6": "top",
    # mid-tier
    "Rezolve-Toolcalling-L-V1": "mid",
    "Rezolve-Omni-Toolcalling-L-V1": "mid",
    "Qwen3-32B": "mid",
    # smaller / weaker
    "Gemma4-31B": "small",
    "Gemma-4-26B-A4B": "small",
    "Gemma-4-26B-A4B-Rezolve": "small",
    "Rezolve-Toolcalling-M-V1": "small",
    "Rezolve-Toolcalling-M-V1-Azure": "small",
    "Qwen3-30B": "small",
    "Qwen3.5-27B": "small",
    "Qwen3.5-35B-A3B": "small",
    "gpt-oss-20B": "small",
}

# 3 non-tool-calling models excluded from the comparison cohort.
EXCLUDED: frozenset[str] = frozenset(
    {
        "Rezolve-Conversational-L-V1",
        "Rezolve-Conversational-M-V1",
        "Gemma-3-27B",
    }
)

# Expected cohort size (sanity check; warning only in callers).
EXPECTED_MODEL_COUNT = len(POOL)  # 16

# Artifact-directory name -> display name used in docs/reports/HTML.
# Directory names, model IDs, and data manifests keep the canonical names;
# only rendered output is mapped. Rezolve-hosted deployments carry an
# explicit "(Rezolve)" marker so they can't be confused with the same
# checkpoint hosted elsewhere (e.g. Gemma-4-26B-A4B on SiliconFlow).
DISPLAY_NAMES: dict[str, str] = {
    "Gemma4-31B": "Gemma4-31B (Rezolve)",
    "Gemma-4-31B-Rezolve": "Gemma-4-31B (Rezolve)",
    "Kimi-K2.6": "Kimi-K2.6 (Rezolve)",
    "Gemma-4-26B-A4B-Rezolve": "Gemma-4-26B-A4B (Rezolve)",
    "Rezolve-Toolcalling-M-V1-Azure": "Rezolve-Toolcalling-M-V1 (Azure ML)",
}


def apply_display_names(text: str) -> str:
    """Map artifact-directory model names to display names in rendered text.

    Longest-first so `Gemma-4-26B-A4B-Rezolve` is rewritten before any
    shorter overlapping name could match. Case-sensitive on purpose: model
    IDs (`rezolve-kimi-k26`) and other lowercase identifiers are left
    alone. Idempotent: a name already followed by " (Rezolve)" is skipped,
    so re-processing already-mapped text is a no-op.
    """
    import re

    for dir_name in sorted(DISPLAY_NAMES, key=len, reverse=True):
        pattern = re.escape(dir_name) + r"(?! \(Rezolve\))"
        display = DISPLAY_NAMES[dir_name]
        text = re.sub(pattern, lambda _m, _d=display: _d, text)
    return text
