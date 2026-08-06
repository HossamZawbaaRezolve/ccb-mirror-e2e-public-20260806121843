"""Super-judge arbitration layer (LLM-614).

Re-decides disputed rubric-cells (base judges split) from the full transcript +
anonymized base opinions. Supports anthropic:, openai:, google:, nebius:, and
deepinfra: prefixes; reason-first, no constrained decoding; shares RUBRIC_CRITERIA
with the base judge for a like-for-like re-decision.
"""

from __future__ import annotations

import os
import time
from typing import Any

from .judge import (
    RUBRIC_CRITERIA,
    RUBRIC_NAMES,
    _anthropic_messages_create,
    _extract_json_block,
    _prepare_judge_messages,
    _render_transcript,
)

# Arbitration is the hard case (the base judges already split), so default to a
# high reasoning budget. Overridable per call via ``reasoning_effort``.
_DEFAULT_EFFORT = "high"
_VALID_EFFORTS = {"low", "medium", "high", "max"}
# Reason-first completions need generous headroom or they truncate before the
# JSON fence. Anthropic's adaptive thinking is proven at 8192 by the base judge;
# OpenAI/Gemini reasoning tokens count against the output cap, so give more.
_ANTHROPIC_MAX_TOKENS = 8192
_OPENAI_MAX_TOKENS = 16000
_GEMINI_MAX_TOKENS = 16000
# A parse miss / missing rubric score never raises, so the SDK won't retry it;
# re-roll a few times before giving up (otherwise a transient non-JSON
# completion becomes a permanent null, exactly as in the base Claude judge).
_PARSE_RETRIES = 5

_SUPER_JUDGE_SYSTEM = (
    "You are a senior adjudicator (super-judge) for an LLM-as-judge panel "
    "evaluating a conversational shopping assistant in a fashion (jeans) "
    "e-commerce setting. You are given a transcript of a multi-turn conversation "
    "between a CUSTOMER and an ASSISTANT (the assistant's tool calls are inlined "
    "as [Tool call: name({...})] and their results as [Tool result: ...]), and, "
    "for one or more binary rubrics, the scores and written justifications of "
    "several independent expert judges who DISAGREED with each other.\n\n"
    "The five rubrics are defined as follows (each is binary: 1 = pass, "
    "0 = fail):\n\n"
    + RUBRIC_CRITERIA
    + "\n\n"
    "Your job is to arbitrate ONLY the disputed rubrics listed in the user "
    "message and decide the single correct binary score for each. Principles:\n"
    "- Judge from the evidence in the TRANSCRIPT itself. The judges' opinions "
    "are advisory context, not votes — any of them may be wrong, and a "
    "majority can be wrong together. Do not simply count scores.\n"
    "- Weigh each judge's reasoning against what the transcript actually shows; "
    "adopt the position best supported by the evidence and the rubric "
    "definition, even if it is the minority one.\n"
    "- Apply the rubric definitions strictly and treat unsupported or "
    "fabricated claims as failures.\n\n"
    "Reason through each disputed rubric first, weighing the competing "
    "justifications against the transcript, then give a concise (1-3 sentence) "
    "justification for your decision and the final binary score."
)


def _output_instruction(rubrics: list[str]) -> str:
    """Output contract for exactly the disputed *rubrics* (single source: the names)."""
    return (
        "\n\nAfter your reasoning, end your reply with a single JSON object "
        "wrapped in ```json ... ``` fences, with exactly these "
        f"{len(rubrics)} key(s):\n"
        + "\n".join(f'  "{name}"' for name in rubrics)
        + '\nEach key maps to an object {"justification": "<1-3 sentences>", '
        '"score": 0 or 1}. Output nothing after the closing fence.'
    )


def _render_opinions(opinions: dict[str, list[tuple[str, int, str]]]) -> str:
    """Render the anonymized base-judge opinions for the disputed rubrics.

    ``opinions`` maps each disputed rubric name to a list of
    ``(judge_label, score, justification)``. Labels are caller-anonymized
    (e.g. ``"Judge A"``) so the arbitrator weighs reasoning, not brand.
    """
    blocks: list[str] = []
    for rubric in RUBRIC_NAMES:  # canonical order
        rows = opinions.get(rubric)
        if not rows:
            continue
        lines = [f'### Rubric: "{rubric}"']
        for label, score, justification in rows:
            text = (justification or "").strip() or "(no justification given)"
            lines.append(f"- {label} scored {int(score)}: {text}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _build_user_message(
    transcript: str, opinions: dict[str, list[tuple[str, int, str]]]
) -> str:
    return (
        "=== CONVERSATION ===\n"
        f"{transcript}\n"
        "=== END CONVERSATION ===\n\n"
        "The independent judges disagreed on the following rubric(s). For each, "
        "their scores and reasoning are below.\n\n"
        "=== JUDGE OPINIONS (disputed rubrics) ===\n"
        f"{_render_opinions(opinions)}\n"
        "=== END JUDGE OPINIONS ==="
    )


def _normalize_arbitration(
    parsed: dict[str, Any], rubrics: list[str]
) -> tuple[dict[str, Any] | None, str | None]:
    """Map the parsed JSON to ``{rubric: {"score": int, "justification": str}}``
    for exactly *rubrics*. Returns ``(None, reason)`` if any disputed rubric is
    missing or non-binary (caller re-rolls). No Total/Average — this is a partial
    (disputed-only) judgement that the driver merges into a full cell.
    """
    out: dict[str, Any] = {}
    for name in rubrics:
        cell = parsed.get(name)
        # Models vary the shape: usually {"score": 0/1, "justification": ...}, but
        # some emit the bare score ({"<rubric>": 1}). Accept both; anything else is
        # a malformed cell the caller re-rolls. (bool is an int subclass, so it's
        # handled here too.) Never raise — a judge call must not crash the campaign.
        if isinstance(cell, dict):
            score = cell.get("score")
            justification = cell.get("justification", "")
        elif isinstance(cell, (bool, int)):
            score = cell
            justification = ""
        else:
            return None, f"malformed cell for {name!r}: {cell!r}"
        if isinstance(score, bool):  # JSON true/false -> 1/0
            score = int(score)
        if not isinstance(score, int) or score not in (0, 1):
            return None, f"invalid/missing score for {name!r}: {score!r}"
        out[name] = {"score": score, "justification": justification}
    return out, None


# --------------------------------------------------------------------------- #
# Per-family completion backends. Each returns the model's raw text (reason +
# JSON fence) or raises; the outer loop parses, normalizes and re-rolls.
# --------------------------------------------------------------------------- #

_OPENAI_CLIENT: Any = None
_GEMINI_CLIENT: Any = None

# Our shared effort vocabulary -> each SDK's native control.
_OPENAI_EFFORT = {"low": "low", "medium": "medium", "high": "high", "max": "high"}
# Gemini 3 thinking_level accepts "low"/"high"; map the middle of our scale up
# so an arbitrator never under-thinks a dispute.
_GEMINI_LEVEL = {"low": "low", "medium": "high", "high": "high", "max": "high"}


def _complete_anthropic(system: str, user: str, model: str, effort: str, max_retries: int) -> str:
    from .judge import _anthropic_client

    client = _anthropic_client(max_retries)
    resp = _anthropic_messages_create(
        client,
        model=model,
        max_tokens=_ANTHROPIC_MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        effort=effort,
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("anthropic refusal")
    return next((b.text for b in resp.content if b.type == "text"), "")


def _complete_openai(system: str, user: str, model: str, effort: str, max_retries: int) -> str:
    global _OPENAI_CLIENT
    if _OPENAI_CLIENT is None:
        from openai import OpenAI

        # API key from OPENAI_API_KEY in the environment (loaded via load_dotenv
        # by the caller) — never hardcoded.
        _OPENAI_CLIENT = OpenAI(max_retries=max(max_retries, 2))
    resp = _OPENAI_CLIENT.responses.create(
        model=model,
        instructions=system,
        input=user,
        reasoning={"effort": _OPENAI_EFFORT.get(effort, "high")},
        max_output_tokens=_OPENAI_MAX_TOKENS,
    )
    return resp.output_text or ""


# OpenAI-compatible third-party hosts. A judge-grade open model that is *not* in
# the base panel (e.g. DeepSeek via Nebius) gives a fully independent super-judge
# family. ``(base_url_env, api_key_env, default_base_url)`` per provider prefix.
_OPENAI_COMPAT_PROVIDERS = {
    "nebius": ("NEBIUS_BASE_URL", "NEBIUS_API_KEY", "https://api.studio.nebius.ai/v1/"),
    "deepinfra": ("DEEPINFRA_BASE_URL", "DEEPINFRA_API_KEY", "https://api.deepinfra.com/v1/openai"),
}
_COMPAT_CLIENTS: dict[str, Any] = {}
_COMPAT_MAX_TOKENS = 32768


def _complete_openai_compatible(provider: str):
    """Build a backend for an OpenAI-compatible host (chat-completions; reasoning
    models like DeepSeek think by default, so *effort* is not forwarded)."""

    def _fn(system: str, user: str, model: str, effort: str, max_retries: int) -> str:
        from openai import OpenAI

        if provider not in _COMPAT_CLIENTS:
            base_env, key_env, default_base = _OPENAI_COMPAT_PROVIDERS[provider]
            key = os.getenv(key_env, "")
            if not key:
                raise RuntimeError(f"{key_env} is not set in the environment")
            _COMPAT_CLIENTS[provider] = OpenAI(
                base_url=os.getenv(base_env) or default_base,
                api_key=key,
                max_retries=max(max_retries, 2),
            )
        resp = _COMPAT_CLIENTS[provider].chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=_COMPAT_MAX_TOKENS,
        )
        return resp.choices[0].message.content or ""

    return _fn


def _complete_gemini(system: str, user: str, model: str, effort: str, max_retries: int) -> str:
    global _GEMINI_CLIENT
    from google.genai import types

    if _GEMINI_CLIENT is None:
        from google import genai

        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in the environment")
        _GEMINI_CLIENT = genai.Client(api_key=api_key)
    resp = _GEMINI_CLIENT.models.generate_content(
        model=model,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=_GEMINI_MAX_TOKENS,
            thinking_config=types.ThinkingConfig(
                thinking_level=_GEMINI_LEVEL.get(effort, "high")
            ),
        ),
    )
    return resp.text or ""


_BACKENDS = {
    "anthropic": _complete_anthropic,
    "openai": _complete_openai,
    "google": _complete_gemini,
    "gemini": _complete_gemini,
    "nebius": _complete_openai_compatible("nebius"),
    "deepinfra": _complete_openai_compatible("deepinfra"),
}


def family_of(llm: str) -> str:
    """Return the canonical family (``anthropic``/``openai``/``google``) for *llm*."""
    prefix = llm.split(":", 1)[0] if ":" in llm else ""
    if prefix in ("google", "gemini"):
        return "google"
    if prefix in _BACKENDS:
        return prefix
    raise ValueError(
        f"unsupported super-judge llm {llm!r}; expected one of "
        "anthropic:/openai:/google: prefix"
    )


def request_arbitration(
    messages: list[dict[str, Any]],
    opinions: dict[str, list[tuple[str, int, str]]],
    *,
    llm: str,
    reasoning_effort: str = "",
    max_retries: int = 3,
) -> dict[str, Any]:
    """Arbitrate the disputed rubrics for one conversation.

    *messages* is the frozen ``result_dialog``; *opinions* maps each disputed
    rubric to a list of anonymized ``(label, score, justification)`` base-judge
    opinions. *llm* is ``<family>:<model-id>`` (anthropic/openai/google).

    On success returns ``{"response": {rubric: {"score", "justification"}}}``
    for exactly the disputed rubrics; on failure ``{"response": None,
    "error": ...}`` — the same contract as ``judge.request_judgement`` so the
    driver's null handling is identical.
    """
    rubrics = [r for r in RUBRIC_NAMES if r in opinions]
    if not rubrics:
        return {"response": None, "error": "no disputed rubrics supplied"}

    try:
        family = family_of(llm)
    except ValueError as exc:
        return {"response": None, "error": str(exc)}
    model = llm.split(":", 1)[1] if ":" in llm else llm
    backend = _BACKENDS[family]

    effort = reasoning_effort or _DEFAULT_EFFORT
    if effort not in _VALID_EFFORTS:
        return {
            "response": None,
            "error": f"invalid reasoning_effort {effort!r}; valid: {sorted(_VALID_EFFORTS)}",
        }

    filtered = _prepare_judge_messages(messages)
    if not filtered:
        return {"response": None, "error": "No valid user->assistant pairs after filtering"}
    transcript = _render_transcript(filtered)

    system = _SUPER_JUDGE_SYSTEM + _output_instruction(rubrics)
    user = _build_user_message(transcript, opinions)

    last_error = "unknown error"
    for attempt in range(_PARSE_RETRIES):
        try:
            text = backend(system, user, model, effort, max_retries)
        except Exception as exc:  # noqa: BLE001 — a judge call must never crash the campaign
            # Retry transient transport errors (e.g. Gemini "Server disconnected")
            # in-loop rather than dropping the cell to a majority-vote fallback;
            # only give up after exhausting the budget.
            last_error = f"{family} call failed: {exc}"
            if attempt < _PARSE_RETRIES - 1:
                time.sleep(2 * (2 ** attempt))
                continue
            return {"response": None, "error": last_error}
        parsed = _extract_json_block(text) if text else None
        if parsed is None:
            last_error = f"{family} JSON parse error" if text else f"{family} empty output"
            continue
        judgement, bad = _normalize_arbitration(parsed, rubrics)
        if bad is not None:
            last_error = f"{family} {bad}"
            continue
        return {"response": judgement}
    return {"response": None, "error": last_error}


def arbitrate(
    messages: list[dict[str, Any]],
    opinions: dict[str, list[tuple[str, int, str]]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Thin wrapper mirroring ``judge.judge_conversation``'s ``{judgement, error}``."""
    result = request_arbitration(messages, opinions, **kwargs)
    if result.get("response"):
        return {"judgement": result["response"], "error": None}
    return {"judgement": None, "error": result.get("error", "Unknown arbitration error")}
