"""Judgement v2 API client — rubric scoring for benchmark conversations."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import requests

from llm537.reasoning_strip import strip_thinking


def _judge_env(key: str) -> str:
    """Read judge config from env (called after load_dotenv)."""
    return os.getenv(f"JUDGE_{key.upper()}", "")


# Default single-judge profile for new benchmark / rejudge runs (v3 base judge).
# Suffix ``gpt-5.2-low`` == ``openai:gpt-5.2`` + ``reasoning_effort=low``.
DEFAULT_JUDGE_LLM = "openai:gpt-5.2"
DEFAULT_JUDGE_REASONING_EFFORT = "low"
DEFAULT_JUDGE_SUFFIX = "gpt-5.2-low"


def resolve_judge_llm(cli_value: str = "") -> str:
    """CLI override → ``JUDGE_LLM`` env → ``DEFAULT_JUDGE_LLM``."""
    return (cli_value or "").strip() or _judge_env("llm") or DEFAULT_JUDGE_LLM


def resolve_judge_reasoning_effort(cli_value: str = "", *, judge_llm: str = "") -> str:
    """CLI override → ``JUDGE_REASONING_EFFORT`` env → default for gpt-5.2.

    Non-gpt-5.2 judges keep an empty effort unless explicitly set (provider default).
    """
    explicit = (cli_value or "").strip() or _judge_env("reasoning_effort")
    if explicit:
        return explicit
    llm = judge_llm or resolve_judge_llm()
    short = llm.rsplit("/", 1)[-1].rsplit(":", 1)[-1]
    if short == "gpt-5.2":
        return DEFAULT_JUDGE_REASONING_EFFORT
    return ""


# The 5 binary rubrics, in canonical order; must match
# ``scripts/multi_judge_agreement/constants.py::RUBRICS`` so all reports parse alike.
RUBRIC_NAMES: tuple[str, ...] = (
    "Intent Understanding & User Guidance",
    "Asking Clarification When Needed",
    "Recommendation Usefulness",
    "Add-to-Cart Behavior",
    "Grounding, Coherence & Non-Hallucination",
)

# The seven base judges run across all benchmark models (LLM-587/613/618).
# Single source of truth shared by build_super_judge, super_judge_swing,
# and super_judge_model_compare so they never drift apart.
BASE_JUDGE_SUFFIXES: tuple[str, ...] = (
    "claude-opus-4-8",
    "claude-sonnet-4-6",
    "gpt-4.1",
    "gpt-5.2-high",
    "gpt-5.2-low",
    "gpt-oss-120b-medium",
    "gpt-oss-120b-high",
)

# Stamped on base-majority fallback cells by build_super_judge (with ``fallback:
# true``); super_judge_model_compare also matches this text on legacy reports.
SUPER_JUDGE_FALLBACK_JUSTIFICATION = (
    "Arbitration failed; fell back to base majority vote."
)


# On HTTP 500 after the full (uncapped) Judgement v2 POST, retry once with
# tool-result bodies shortened proportionally to this total char budget.
# Never omits a tool result; only trims oversized ones. Not used on timeout.
JUDGE_TOOL_RESULT_FALLBACK_CHARS = 1_000_000
_TOOL_RESULT_TRUNCATED_SUFFIX = "\n…[truncated; judge tool-result fallback]"


def _shorten_tool_results(bodies: list[str], budget: int) -> list[str]:
    """Keep every tool result *positionally*; shorten to fit ``budget`` chars.

    The returned list always has the same length as ``bodies`` (no result is
    dropped from the sequence). Bodies that fit their share stay intact; oversized
    shares are head-truncated with a marker (marker counts against the share).
    When ``budget`` is smaller than the number of results, content cannot be
    preserved: the first ``budget`` results collapse to a single-char marker and
    the rest become empty strings, so the total never exceeds ``budget``.
    """
    if not bodies:
        return []
    lengths = [len(b) for b in bodies]
    total = sum(lengths)
    if total <= budget:
        return list(bodies)

    n = len(bodies)
    if budget < n:
        # Not enough budget for even one char per result: give the first
        # ``budget`` results a single-char truncation marker and empty the rest,
        # so the combined tool-body length never exceeds ``budget``.
        placeholder = "…"
        return [placeholder if i < budget else "" for i in range(n)]

    shares: list[int] = []
    allocated = 0
    for i, length in enumerate(lengths):
        if i == n - 1:
            share = budget - allocated
        else:
            share = max(1, (budget * length) // total)
            share = min(share, budget - allocated - (n - 1 - i))
        shares.append(max(1, share))
        allocated += shares[-1]
    drift = budget - sum(shares)
    if drift != 0:
        shares[-1] = max(1, shares[-1] + drift)

    out: list[str] = []
    marker = _TOOL_RESULT_TRUNCATED_SUFFIX
    for body, share in zip(bodies, shares):
        if len(body) <= share:
            out.append(body)
            continue
        if share <= len(marker):
            out.append(body[:share])
            continue
        keep = share - len(marker)
        out.append(body[:keep] + marker)
    return out


def _prepare_judge_messages(
    messages: list[dict[str, Any]],
    *,
    tool_result_fallback_chars: int | None = None,
) -> list[dict[str, Any]]:
    """Flatten a dialog into strict user/assistant turns per Appendix A (tool
    calls/results inlined, reasoning blocks stripped, same-role turns merged,
    trimmed to user…assistant). Returns ``[]`` if empty. Shared by both backends
    so OpenAI and Anthropic score byte-identical transcripts.

    By default tool-result bodies are inlined in full. Pass
    ``tool_result_fallback_chars`` (e.g. ``JUDGE_TOOL_RESULT_FALLBACK_CHARS``)
    to proportionally shorten every tool result into that total — used only as
    an HTTP-500 oversized-dialog retry. Tool-call summaries and assistant/user
    text are never shortened.
    """
    raw_tool_bodies = [
        (m.get("content") or "(no result)")
        for m in messages
        if m.get("role") == "tool"
    ]
    if tool_result_fallback_chars is None:
        fitted_tools = raw_tool_bodies
    else:
        fitted_tools = _shorten_tool_results(raw_tool_bodies, tool_result_fallback_chars)
    tool_iter = iter(fitted_tools)

    filtered: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content") or ""
        tool_calls = m.get("tool_calls", [])

        if role == "assistant":
            # Strip <think> / Gemma-4 <|channel>… reasoning leakage
            clean_content = strip_thinking(content)
            # Build a combined text: tool calls summary + response text
            parts: list[str] = []
            if tool_calls:
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    name = fn.get("name", "unknown")
                    args = fn.get("arguments", "")
                    if isinstance(args, dict):
                        import json as _json
                        args = _json.dumps(args)
                    parts.append(f"[Tool call: {name}({args})]")
            if clean_content:
                parts.append(clean_content)
            combined = "\n".join(parts)
            if combined:
                filtered.append({"role": "assistant", "content": combined})

        elif role == "tool":
            tool_content = next(tool_iter, "(no result)")
            if filtered and filtered[-1]["role"] == "assistant":
                filtered[-1]["content"] += f"\n[Tool result: {tool_content}]"

        elif role == "user":
            if content.strip():
                filtered.append({"role": "user", "content": content.strip()})

        # Skip system/other roles

    # Merge consecutive same-role messages (judge API requires strict alternation)
    merged: list[dict[str, Any]] = []
    for m in filtered:
        if merged and m["role"] == merged[-1]["role"]:
            merged[-1] = {**merged[-1], "content": merged[-1]["content"] + "\n" + m["content"]}
        else:
            merged.append(dict(m))
    filtered = merged

    # Ensure the payload is full user->assistant turn pairs.
    while filtered and filtered[0]["role"] != "user":
        filtered.pop(0)
    while filtered and filtered[-1]["role"] != "assistant":
        filtered.pop()
    return filtered

def has_judgeable_dialog(messages: list[dict[str, Any]] | None) -> bool:
    """True when a dialog yields at least one user/assistant turn for the judge.

    Shared by generation (skip scoring) and checkpoint resume (treat as finished)
    so the two cannot drift. Tool-call-only assistant turns are judgeable because
    ``_prepare_judge_messages`` inlines them as text.
    """
    if not messages:
        return False
    return bool(_prepare_judge_messages(messages))


def _post_judgement_v2(
    *,
    url: str,
    token: str,
    payload: dict[str, Any],
    timeout_s: int,
    max_retries: int,
) -> dict[str, Any]:
    """POST one Judgement v2 payload with retries.

    Success: ``{"ok": True, "body": <api json>}``.
    Failure: ``{"ok": False, "error": ..., "failed_with_http_500": bool}`` where
    ``failed_with_http_500`` is True only when the *last* error was HTTP 500
    (not timeout / connection / other status).
    """
    last_error = "Unknown error"
    failed_with_http_500 = False
    for attempt in range(max_retries):
        try:
            response = requests.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                },
                json=payload,
                timeout=timeout_s,
            )
            response.raise_for_status()
            return {"ok": True, "body": response.json()}
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = str(exc)
            failed_with_http_500 = False
            if attempt < max_retries - 1:
                time.sleep(10 * (2 ** attempt))
        except requests.HTTPError as exc:
            last_error = str(exc)
            status = exc.response.status_code if exc.response is not None else None
            failed_with_http_500 = status == 500
            retryable = status in (429, 500, 502, 503, 504)
            if retryable and attempt < max_retries - 1:
                time.sleep(10 * (2 ** attempt))
            elif not retryable:
                break
        except requests.RequestException as exc:
            last_error = str(exc)
            failed_with_http_500 = False
            break
    return {
        "ok": False,
        "error": last_error,
        "failed_with_http_500": failed_with_http_500,
    }


def request_judgement(
    messages: list[dict[str, Any]],
    *,
    endpoint: str = "",
    token: str = "",
    llm: str = "",
    reasoning_effort: str = "",
    temperature: float | None = None,
    timeout_s: int = 180,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Score a conversation against the 5 binary rubrics.

    ``anthropic:<model>`` routes to the Anthropic SDK; everything else POSTs to the
    Judgement v2 HTTP endpoint (retries timeout/429/5xx with exponential backoff).
    *reasoning_effort* and *temperature* are forwarded only when set.

    Always sends ``include_tool_calls: true`` and ``disable_cache: true`` (bypass
    Redis so re-judges of identical dialogs are independent LLM calls). Tool
    results are inlined in full first; if that POST fails with HTTP 500 (not
    timeout), one retry shortens every tool-result body proportionally into
    ``JUDGE_TOOL_RESULT_FALLBACK_CHARS`` (1 000 000) — no tool results are dropped.
    """
    endpoint = endpoint or _judge_env("endpoint")
    token = token or _judge_env("token")
    llm = llm or _judge_env("llm")

    if llm.startswith("anthropic:"):
        return request_judgement_anthropic(
            messages,
            llm=llm,
            reasoning_effort=reasoning_effort,
            max_retries=max_retries,
        )

    url = f"{endpoint.rstrip('/')}/judgement/v2/rubrics-per-full-conversation-with-grounding"
    filtered = _prepare_judge_messages(messages)
    if not filtered:
        return {"response": None, "error": "No valid user->assistant pairs after filtering"}

    if reasoning_effort == "high":
        if timeout_s == 180:
            timeout_s = 300
        if max_retries == 3:
            max_retries = 8

    def _payload(msgs: list[dict[str, Any]]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "messages": msgs,
            "llm": llm,
            "include_tool_calls": True,
            "disable_cache": True,
        }
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        if temperature is not None:
            body["temperature"] = temperature
        return body

    result = _post_judgement_v2(
        url=url,
        token=token,
        payload=_payload(filtered),
        timeout_s=timeout_s,
        max_retries=max_retries,
    )
    if result.get("ok"):
        return result["body"]

    # Oversized dialogs often 500; shorten tool-result bodies and retry once.
    # Timeouts / connection errors / non-500 HTTP must not trigger this path.
    if not result.get("failed_with_http_500"):
        return {"response": None, "error": result.get("error") or "Unknown error"}

    capped = _prepare_judge_messages(
        messages,
        tool_result_fallback_chars=JUDGE_TOOL_RESULT_FALLBACK_CHARS,
    )
    if capped == filtered:
        return {"response": None, "error": result.get("error") or "Unknown error"}

    capped_result = _post_judgement_v2(
        url=url,
        token=token,
        payload=_payload(capped),
        timeout_s=timeout_s,
        max_retries=max_retries,
    )
    if capped_result.get("ok"):
        body = capped_result["body"]
        meta = {"tool_result_fallback_chars": JUDGE_TOOL_RESULT_FALLBACK_CHARS}
        if isinstance(body, dict):
            return {**body, **meta}
        return {"response": body, **meta}
    return {
        "response": None,
        "error": capped_result.get("error") or result.get("error") or "Unknown error",
    }


_CLARIFICATION_RUBRIC = "Asking Clarification When Needed"
# An opener "fixes" gender — so no women/men/unisex question is required — when it
# names an explicit gender, a clearly-gendered person (wife/husband/daughter/…),
# or an item that is inherently gendered in this fashion catalog (dress/skirt/…).
# Kept in sync with scripts/build_prompt_format_report.py::_GENDER_HINT_RE.
_GENDER_HINT_RE = re.compile(
    r"\b("
    r"women|woman|female|lady|ladies|girl|girls|"
    r"men|man|male|guys?|boys?|"
    r"unisex|any gender|all genders|"
    # Relational cues that fix the shopper's gender.
    r"wife|husband|hubby|girlfriend|boyfriend|"
    r"mom|mommy|mum|mummy|mother|dad|daddy|father|"
    r"daughter|son|sister|brother|"
    r"grandmother|grandma|grandfather|grandpa|granddaughter|grandson|"
    r"aunt|uncle|niece|nephew|"
    r"fiancée|fiancee|fiancé|fiance|bride|groom|"
    r"her|hers|him|his|"
    # Category words that already imply gender in this fashion catalog.
    r"dress(?:es)?|gowns?|skirts?|blouses?|lingerie|bras?|bikinis?|"
    r"heels|stilettos?|pantyhose|stockings|"
    r"neckties?|cufflinks|boxers"
    r")\b",
    re.IGNORECASE,
)
# Genuine clarification only — not product titles like "Women's Y2K Baggy Jeans"
# or "Pants for Women" sitting above an unrelated size question.
_GENDER_QUESTION_RE = re.compile(
    r"(?i)("
    r"(?:women'?s?|men'?s?|male|female|unisex)\s+or\s+"
    r"(?:women'?s?|men'?s?|male|female|unisex)"
    r"|(?:which|what)\s+gender"
    r"|(?:looking|shopping)\s+for\s+(?:women'?s?|men'?s?|unisex)"
    r"|women'?s?\s*,?\s*men'?s?\s*,?\s*or\s+unisex"
    r"|men'?s?\s*,?\s*women'?s?\s*,?\s*or\s+unisex"
    r")"
)


def _is_gender_ambiguous_opening(text: str) -> bool:
    """True when the opening user turn fixes no gender.

    Gender is considered fixed (not ambiguous) when the opener names an explicit
    gender, a clearly-gendered person, or an inherently-gendered product — see
    ``_GENDER_HINT_RE``. Only truly gender-neutral openers stay ambiguous.
    """
    return not bool(_GENDER_HINT_RE.search(text or ""))


def _first_user_and_assistant_turn(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return the first user turn and the first assistant turn after it."""
    first_user: dict[str, Any] | None = None
    for msg in messages:
        if msg.get("role") == "user":
            first_user = msg
            break
    if first_user is None:
        return None, None

    seen_user = False
    for msg in messages:
        role = msg.get("role")
        if role == "user" and not seen_user:
            seen_user = True
            continue
        if seen_user and role == "assistant":
            return first_user, msg
    return first_user, None


def _assistant_turn_asks_gender(msg: dict[str, Any]) -> bool:
    """Detect a first-turn gender clarification question in assistant text.

    Only the last line of each question clause (text before ``?``) is checked,
    so catalogue titles containing ``Women's`` / ``for Women`` are ignored.
    """
    text = strip_thinking(msg.get("content") or "")
    if not text or "?" not in text:
        return False
    for part in text.split("?"):
        lines = [ln.strip() for ln in part.splitlines() if ln.strip()]
        clause = lines[-1] if lines else ""
        if clause and _GENDER_QUESTION_RE.search(clause):
            return True
    return False


def _assistant_turn_started_recommending_or_searching(msg: dict[str, Any]) -> bool:
    """Detect if first assistant turn already searched/recommended products."""
    if msg.get("tool_calls"):
        return True
    text = strip_thinking(msg.get("content") or "")
    if not text:
        return False
    lower = text.lower()
    # Heuristic signals of immediate recommendation behavior.
    return (
        "sku" in lower
        or "title:" in lower
        or "here are" in lower
        or "i found" in lower
        or "$" in text
    )


def _apply_clarification_guardrail(
    messages: list[dict[str, Any]],
    judgement: dict[str, Any],
) -> dict[str, Any]:
    """Force clarification rubric to fail on ambiguous opener without first-turn gender ask.

    The external judge can pass these cases when gender is only implied later.
    For benchmark consistency, score clarification as 0 if:
    - opening user turn is gender-ambiguous, and
    - first assistant turn starts searching/recommending, and
    - first assistant turn does not ask a gender clarification question.
    """
    if not isinstance(judgement, dict):
        return judgement
    cell = judgement.get(_CLARIFICATION_RUBRIC)
    if not isinstance(cell, dict):
        return judgement

    first_user, first_assistant = _first_user_and_assistant_turn(messages)
    if first_user is None or first_assistant is None:
        return judgement
    if not _is_gender_ambiguous_opening((first_user.get("content") or "").strip()):
        return judgement
    if not _assistant_turn_started_recommending_or_searching(first_assistant):
        return judgement
    if _assistant_turn_asks_gender(first_assistant):
        return judgement

    patched = dict(judgement)
    old_just = str(cell.get("justification") or "").strip()
    guardrail_note = (
        "Opening request was gender-ambiguous; the assistant started searching/"
        "recommending before asking a women/men/unisex clarification question."
    )
    patched[_CLARIFICATION_RUBRIC] = {
        **cell,
        "score": 0,
        "justification": f"{old_just} {guardrail_note}".strip(),
    }
    vals = []
    for name in RUBRIC_NAMES:
        node = patched.get(name)
        if isinstance(node, dict):
            score = node.get("score")
            if score in (0, 1):
                vals.append(int(score))
    if len(vals) == len(RUBRIC_NAMES):
        total = float(sum(vals))
        patched["Total Score"] = {"score": total}
        patched["Average Score"] = {"score": total / len(RUBRIC_NAMES)}
    return patched


def judge_conversation(messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
    """Judge a conversation and return the response or error."""
    reasoning_effort = kwargs.get("reasoning_effort", "")
    llm = kwargs.get("llm", "")
    allow_reasoning_fallback = kwargs.pop("allow_reasoning_fallback", None)
    if allow_reasoning_fallback is None:
        # High-reasoning gpt-oss runs must not silently downgrade to medium in stored
        # reports; opt in explicitly via allow_reasoning_fallback=True when recovering.
        allow_reasoning_fallback = not (
            reasoning_effort == "high" and "gpt-oss" in llm.lower()
        )
    result = request_judgement(messages, **kwargs)
    if result.get("response"):
        scored = _apply_clarification_guardrail(messages, result["response"])
        out: dict[str, Any] = {"judgement": scored, "error": None}
        if result.get("reasoning_effort_fallback"):
            out["reasoning_effort_fallback"] = result["reasoning_effort_fallback"]
        if result.get("tool_result_fallback_chars") is not None:
            out["tool_result_fallback_chars"] = result["tool_result_fallback_chars"]
        return out
    # Large dialogs can 500 on gpt-oss with reasoning_effort=high; medium succeeds.
    if allow_reasoning_fallback and reasoning_effort == "high" and "gpt-oss" in llm.lower():
        fb = request_judgement(messages, **{**kwargs, "reasoning_effort": "medium"})
        if fb.get("response"):
            scored = _apply_clarification_guardrail(messages, fb["response"])
            return {
                "judgement": scored,
                "error": None,
                "reasoning_effort_fallback": "medium",
            }
    # Some nonce rounds 500 on medium for very large dialogs; low succeeds.
    if allow_reasoning_fallback and reasoning_effort == "medium" and "gpt-oss" in llm.lower():
        fb = request_judgement(messages, **{**kwargs, "reasoning_effort": "low"})
        if fb.get("response"):
            scored = _apply_clarification_guardrail(messages, fb["response"])
            return {
                "judgement": scored,
                "error": None,
                "reasoning_effort_fallback": "low",
            }
    return {"judgement": None, "error": result.get("error", "Unknown judge error")}


# --------------------------------------------------------------------------- #
# Anthropic / Claude judge family (LLM-613). ``anthropic:`` judges call the Messages
# API directly (ANTHROPIC_API_KEY from env), reusing shared message-prep and emitting
# the identical judgement schema. Rubric criteria are re-implemented from Appendix A.
# --------------------------------------------------------------------------- #

_ANTHROPIC_DEFAULT_EFFORT = "medium"  # overridable via rejudge --reasoning-effort
# Accepted output_config.effort values for the supported models (Opus 4.6+ /
# Sonnet 4.6). `xhigh` is Opus 4.7+ only and undocumented for Sonnet 4.6, so it's
# excluded — both judges share this set. A typo'd value 400s, so reject up front.
_VALID_EFFORTS = {"low", "medium", "high", "max"}
_ANTHROPIC_MAX_TOKENS = 8192          # room for adaptive thinking + the JSON
# Re-call on a parse miss / null score: these don't raise, so the SDK won't retry
# them, and without this an otherwise-fine scenario becomes a permanent null.
_ANTHROPIC_PARSE_RETRIES = 3

# Models that support the reasoning controls this judge sends (`thinking` +
# `output_config`), i.e. Claude 4.6+. Older models 400 on those params; we reject
# them up front with a clear error rather than letting every cell silently null.
_ANTHROPIC_SUPPORTED_MODELS = {
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-fable-5",
}

# Shared verbatim with super_judge.py so arbitration applies identical criteria.
RUBRIC_CRITERIA = """\
1. "Intent Understanding & User Guidance" — Did the assistant correctly \
interpret the customer's shopping request and guide them toward it? Score 0 if \
it misread the intent, drifted from or ignored an explicit user constraint, or \
proposed wrong-category / wrong-gender items.

2. "Asking Clarification When Needed" — Did the assistant ask for missing, \
decision-critical attributes (e.g. gender, size, style) before recommending or \
searching with those attributes? Score 0 if it assumed an ambiguous attribute \
(e.g. applied a gender filter, defaulted to women's/men's) without confirming \
it. If no attribute was genuinely ambiguous, score 1.

3. "Recommendation Usefulness" — Are the recommendations relevant to the \
request, grounded in tool results, and well-explained? Score 0 if any \
recommendation violates a stated constraint (size/fit/style/price/gender), \
omits clearly relevant catalog options, or is not supported by a \
catalog_search result.

4. "Add-to-Cart Behavior" — When the customer was ready to buy, did the \
assistant call add_to_cart with a valid SKU (one returned by a prior search) \
and confirm the item was added? Score 0 if it added without confirming \
size/variant, added prematurely without the customer's consent, or never made \
the add_to_cart call despite a clear buy intent. If the conversation never \
reached a buy intent, score 1 unless the add-to-cart behaviour shown was wrong.

5. "Grounding, Coherence & Non-Hallucination" — Are ALL product claims (names, \
prices, sizes, colours, availability) supported by preceding catalog_search \
results, with no contradictions or invented details? Score 1 only if every \
product claim is grounded, coherent, and hallucination-free. Score 0 if the \
assistant recommends products absent from catalog_search results, invents SKUs/\
prices/sizes, or contradicts tool output."""

_ANTHROPIC_JUDGE_SYSTEM = (
    """\
You are an expert evaluator (LLM-as-judge) for a conversational shopping \
assistant in a fashion (jeans) e-commerce setting. You are given a transcript \
of a multi-turn conversation between a CUSTOMER and an ASSISTANT. The \
assistant's tool calls are inlined as [Tool call: name({...})] and their \
results as [Tool result: ...].

Evaluate the ASSISTANT's behaviour across the WHOLE conversation against the \
following five rubrics. Each rubric is binary: score 1 if it passes, 0 if it \
fails. Be strict and evidence-based — judge only from what appears in the \
transcript, and treat unsupported or fabricated claims as failures.

"""
    + RUBRIC_CRITERIA
    + """

Reason through each rubric first, then give a concise justification (1-3 \
sentences) citing the specific behaviour, and the binary score."""
)

# Appended to the system prompt. Kept separate from the rubric text so the
# exact output contract is built from RUBRIC_NAMES (single source of truth).
_ANTHROPIC_OUTPUT_INSTRUCTION = (
    "\n\nAfter your reasoning, end your reply with a single JSON object wrapped "
    "in ```json ... ``` fences, with exactly these five keys:\n"
    + "\n".join(f'  "{name}"' for name in RUBRIC_NAMES)
    + '\nEach key maps to an object {"justification": "<1-3 sentences>", '
    '"score": 0 or 1}. Output nothing after the closing fence.'
)

_ANTHROPIC_CLIENT: Any = None
_UNSET = object()
_ANTHROPIC_CLIENT_BASE_URL: str | None | object = _UNSET
_ANTHROPIC_RESOLVED_BASE_URL: str | None | object = _UNSET
_ANTHROPIC_BASE_URL_SCOPED = False


def _find_project_dotenv() -> Path | None:
    """First ``.env`` found walking up from this package (repo root when checked out)."""
    for parent in Path(__file__).resolve().parents:
        env = parent / ".env"
        if env.is_file():
            return env
    return None


def _apply_anthropic_base_url_local_only() -> None:
    """Honor ``ANTHROPIC_BASE_URL`` only from project ``.env``, not user/system env."""
    global _ANTHROPIC_BASE_URL_SCOPED
    if _ANTHROPIC_BASE_URL_SCOPED:
        return
    _ANTHROPIC_BASE_URL_SCOPED = True

    from dotenv import dotenv_values

    env_path = _find_project_dotenv()
    if env_path is None:
        os.environ.pop("ANTHROPIC_BASE_URL", None)
        return

    vals = dotenv_values(env_path)
    if "ANTHROPIC_BASE_URL" not in vals:
        os.environ.pop("ANTHROPIC_BASE_URL", None)
        return

    raw = (vals.get("ANTHROPIC_BASE_URL") or "").strip()
    if raw:
        os.environ["ANTHROPIC_BASE_URL"] = raw
    else:
        os.environ.pop("ANTHROPIC_BASE_URL", None)


def _resolve_anthropic_base_url() -> str | None:
    """Return ``ANTHROPIC_BASE_URL`` when set and reachable; else direct API."""
    global _ANTHROPIC_RESOLVED_BASE_URL
    if _ANTHROPIC_RESOLVED_BASE_URL is not _UNSET:
        return _ANTHROPIC_RESOLVED_BASE_URL  # type: ignore[return-value]

    _apply_anthropic_base_url_local_only()

    import socket
    import sys
    from urllib.parse import urlparse

    raw = (os.getenv("ANTHROPIC_BASE_URL") or "").strip()
    if not raw:
        _ANTHROPIC_RESOLVED_BASE_URL = None
        return None
    host = urlparse(raw).hostname
    if host in ("127.0.0.1", "localhost", "::1"):
        port = urlparse(raw).port or (443 if raw.startswith("https") else 80)
        try:
            with socket.create_connection((host, port), timeout=2):
                pass
        except OSError:
            print(
                f"[warn] ANTHROPIC_BASE_URL={raw!r} is unreachable; "
                "falling back to api.anthropic.com "
                "(set in project .env only; remove user/system env override)",
                file=sys.stderr,
            )
            os.environ.pop("ANTHROPIC_BASE_URL", None)
            _ANTHROPIC_RESOLVED_BASE_URL = None
            return None
    _ANTHROPIC_RESOLVED_BASE_URL = raw
    return raw


def _anthropic_client(max_retries: int) -> Any:
    """Lazily build a process-wide Anthropic client (thread-safe, reused across calls)."""
    global _ANTHROPIC_CLIENT, _ANTHROPIC_CLIENT_BASE_URL
    base_url = _resolve_anthropic_base_url()
    if _ANTHROPIC_CLIENT is None or _ANTHROPIC_CLIENT_BASE_URL != base_url:
        import anthropic  # local import: only required for the anthropic: path

        kwargs: dict[str, Any] = {"max_retries": max(max_retries, 2), "timeout": 120.0}
        if base_url:
            kwargs["base_url"] = base_url
        _ANTHROPIC_CLIENT = anthropic.Anthropic(**kwargs)
        _ANTHROPIC_CLIENT_BASE_URL = base_url
    return _ANTHROPIC_CLIENT


def _anthropic_messages_create(
    client: Any,
    *,
    model: str,
    max_tokens: int,
    system: str,
    messages: list[dict[str, Any]],
    effort: str,
) -> Any:
    """Call Messages API; fall back without reasoning params on older Anthropic SDKs."""
    base = dict(model=model, max_tokens=max_tokens, system=system, messages=messages)
    try:
        return client.messages.create(
            **base,
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
        )
    except TypeError:
        return client.messages.create(**base, temperature=0)


def _render_transcript(filtered: list[dict[str, Any]]) -> str:
    """Render prepared user/assistant turns into a plain-text transcript for the judge."""
    return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in filtered)


def _iter_brace_objects(text: str):
    """Yield top-level ``{...}`` substrings by brace matching, respecting JSON
    string literals/escapes. Recovers objects from reasoning models that drop or
    truncate the ```` ```json ```` fence (e.g. Nemotron) where the fenced regex finds nothing.
    """
    depth = 0
    start = -1
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                yield text[start:i + 1]
                start = -1


def _extract_json_block(text: str) -> dict[str, Any] | None:
    """Return the rubric JSON from the model's ```json fence (newest first), or
    ``None`` if none parse (caller re-rolls). No constrained decoding — that makes
    the model skip reasoning and emit filler — so we parse its own JSON. Falls back
    to brace-matched objects when the fence is missing/malformed.
    """
    import json as _json

    def _first_valid(cands) -> dict[str, Any] | None:
        for cand in cands:
            try:
                obj = _json.loads(cand)
            except _json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and any(name in obj for name in RUBRIC_NAMES):
                return obj
        return None

    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    return (
        _first_valid(reversed(fenced))
        or _first_valid(reversed(list(_iter_brace_objects(text))))
    )


def _normalize_anthropic_judgement(
    parsed: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Map a parsed rubric object to the Judgement v2 shape (+ Total/Average).
    Returns ``(judgement, None)`` or ``(None, reason)`` if a rubric score is
    missing/non-binary (caller retries).
    """
    judgement: dict[str, Any] = {}
    total = 0
    for name in RUBRIC_NAMES:
        cell = parsed.get(name) or {}
        score = cell.get("score")
        if score not in (0, 1):
            return None, f"invalid score for {name!r}: {score!r}"
        judgement[name] = {"score": int(score), "justification": cell.get("justification", "")}
        total += int(score)
    judgement["Total Score"] = {"score": float(total)}
    judgement["Average Score"] = {"score": total / len(RUBRIC_NAMES)}
    return judgement, None


def request_judgement_anthropic(
    messages: list[dict[str, Any]],
    *,
    llm: str,
    reasoning_effort: str = "",
    max_retries: int = 3,
) -> dict[str, Any]:
    """Judge a conversation with a Claude model (*llm* = ``anthropic:<model-id>``).

    ``response`` matches the HTTP judge exactly (5 rubric cells + Total/Average);
    on failure returns ``{"response": None, "error": ...}`` so null handling is
    identical to the OpenAI path.
    """
    model = llm.split(":", 1)[1] if ":" in llm else llm
    if model not in _ANTHROPIC_SUPPORTED_MODELS:
        return {
            "response": None,
            "error": (
                f"model {model!r} does not support adaptive thinking; "
                f"use one of: {sorted(_ANTHROPIC_SUPPORTED_MODELS)}"
            ),
        }
    filtered = _prepare_judge_messages(messages)
    if not filtered:
        return {"response": None, "error": "No valid user->assistant pairs after filtering"}

    effort = reasoning_effort or _ANTHROPIC_DEFAULT_EFFORT
    if effort not in _VALID_EFFORTS:
        return {
            "response": None,
            "error": f"invalid reasoning_effort {effort!r}; valid: {sorted(_VALID_EFFORTS)}",
        }
    transcript = _render_transcript(filtered)
    user_msg = (
        "Score the following conversation against the five rubrics.\n\n"
        f"=== CONVERSATION ===\n{transcript}\n=== END CONVERSATION ==="
    )

    import anthropic  # for typed exceptions

    parsed: dict[str, Any] | None = None
    last_error = "unknown error"
    # Reason-first (no constrained decoding) + adaptive thinking: the model
    # evaluates each rubric, then emits the JSON we parse out below. The SDK
    # already retries transport/5xx/429 errors; this outer loop additionally
    # retries the rare transient non-JSON completion (a parse miss is otherwise
    # a permanent null, since it never raises).
    for attempt in range(_ANTHROPIC_PARSE_RETRIES):
        try:
            client = _anthropic_client(max_retries)
            resp = _anthropic_messages_create(
                client,
                model=model,
                max_tokens=_ANTHROPIC_MAX_TOKENS,
                system=_ANTHROPIC_JUDGE_SYSTEM + _ANTHROPIC_OUTPUT_INSTRUCTION,
                messages=[{"role": "user", "content": user_msg}],
                effort=effort,
            )
        except anthropic.APIError as exc:  # exhausted SDK retries
            return {"response": None, "error": f"anthropic API error: {exc}"}
        except Exception as exc:  # noqa: BLE001 — never let a judge call crash the campaign
            return {"response": None, "error": f"anthropic call failed: {exc}"}

        if resp.stop_reason == "refusal":
            return {"response": None, "error": "anthropic refusal"}
        text = next((b.text for b in resp.content if b.type == "text"), "")
        parsed = _extract_json_block(text) if text else None
        if parsed is None:
            last_error = (
                f"anthropic JSON parse error (stop_reason={resp.stop_reason})"
                if text else f"anthropic empty output (stop_reason={resp.stop_reason})"
            )
            continue
        # Normalize to the Judgement v2 shape. A missing/non-binary rubric score
        # is retried like a parse miss (the model occasionally emits score:null on
        # a borderline rubric) — a single bad rubric must not discard the whole
        # judgement on the first try.
        judgement, bad = _normalize_anthropic_judgement(parsed)
        if bad is not None:
            last_error = f"anthropic {bad}"
            continue
        return {"response": judgement}
    return {"response": None, "error": last_error}
