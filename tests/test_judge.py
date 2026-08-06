"""Unit tests for ``src/benchmark/judge.py`` — message-prep, the Anthropic JSON
extraction/normalization, and provider routing. No network (client is mocked)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmark import judge  # noqa: E402
from benchmark.judge import (  # noqa: E402
    RUBRIC_NAMES,
    _extract_json_block,
    _prepare_judge_messages,
    _shorten_tool_results,
    judge_conversation,
    request_judgement,
    request_judgement_anthropic,
)
from llm537.reasoning_strip import strip_thinking  # noqa: E402


# --------------------------------------------------------------------------- #
# Shared message preparation / reasoning strip (S-0034-04)
# --------------------------------------------------------------------------- #

def test_prepare_inlines_tool_calls_and_results():
    msgs = [
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "find jeans"},
        {
            "role": "assistant",
            "content": "Let me search.",
            "tool_calls": [
                {"function": {"name": "catalog_search", "arguments": {"q": "jeans"}}}
            ],
        },
        {"role": "tool", "content": "[{'sku': 'X'}]"},
        {"role": "assistant", "content": "Here is one."},
    ]
    out = _prepare_judge_messages(msgs)
    # System dropped; first turn is user; tool call + result inlined on assistant.
    assert out[0] == {"role": "user", "content": "find jeans"}
    asst = out[1]["content"]
    assert "[Tool call: catalog_search(" in asst
    assert '"q": "jeans"' in asst
    assert "[Tool result: [{'sku': 'X'}]]" in asst
    # Trailing assistant turn preserved; ends on assistant.
    assert out[-1]["role"] == "assistant"


def test_prepare_tool_result_fallback_shortens_all():
    """HTTP-500 fallback shortens every tool result; never omits one."""
    from benchmark.judge import _TOOL_RESULT_TRUNCATED_SUFFIX

    msgs = [
        {"role": "user", "content": "find jeans"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "catalog_search", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "A" * 80},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "catalog_search", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "B" * 80},
        {"role": "assistant", "content": "done"},
    ]
    full = _prepare_judge_messages(msgs)
    full_text = "\n".join(m["content"] for m in full)
    assert "A" * 80 in full_text and "B" * 80 in full_text

    shorten = _prepare_judge_messages(msgs, tool_result_fallback_chars=100)
    shorten_text = "\n".join(m["content"] for m in shorten)
    assert "A" in shorten_text and "B" in shorten_text
    assert shorten_text.count("A") < 80 or shorten_text.count("B") < 80
    assert _TOOL_RESULT_TRUNCATED_SUFFIX in shorten_text


def test_shorten_tool_results_never_exceeds_budget_when_budget_below_count():
    """budget < len(bodies): output is a hard-capped set of placeholders."""
    bodies = ["A" * 50, "B" * 50, "C" * 50, "D" * 50]
    out = _shorten_tool_results(bodies, budget=2)
    assert len(out) == len(bodies)  # never drops a result positionally
    assert sum(len(b) for b in out) <= 2
    # First `budget` results get a marker; the rest are emptied.
    assert out[0] and out[1]
    assert out[2] == "" and out[3] == ""


@pytest.mark.parametrize("budget", [0, -5])
def test_shorten_tool_results_nonpositive_budget_emits_nothing(budget):
    out = _shorten_tool_results(["xx", "yy"], budget=budget)
    assert out == ["", ""]


def test_shorten_tool_results_proportional_path_respects_budget():
    bodies = ["A" * 100, "B" * 300]
    out = _shorten_tool_results(bodies, budget=120)
    assert len(out) == 2
    assert sum(len(b) for b in out) <= 120


def test_shorten_tool_results_keeps_bodies_that_fit():
    bodies = ["short", "tiny"]
    assert _shorten_tool_results(bodies, budget=1000) == bodies


def test_request_judgement_tool_shorten_fallback_on_http_500_not_timeout(monkeypatch):
    """Tool-result shorten fallback applies only after HTTP 500, never after timeout."""
    import requests

    calls: list[int] = []

    class _Resp:
        def __init__(self, status: int, body: dict | None = None):
            self.status_code = status
            self._body = body or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                err = requests.HTTPError(f"{self.status_code} Server Error")
                err.response = self
                raise err

        def json(self):
            return self._body

    def _post(*_a, **kwargs):
        payload = kwargs["json"]
        size = sum(len(m.get("content") or "") for m in payload["messages"])
        calls.append(size)
        assert payload.get("include_tool_calls") is True
        assert payload.get("disable_cache") is True
        # First (full) attempt(s) → 500; capped attempt → OK
        if size > 200:
            return _Resp(500)
        return _Resp(200, {"response": {"Intent Understanding & User Guidance": {"score": 1}}})

    monkeypatch.setattr(requests, "post", _post)
    monkeypatch.setattr(judge.time, "sleep", lambda *_a, **_k: None)
    monkeypatch.setattr(judge, "JUDGE_TOOL_RESULT_FALLBACK_CHARS", 100)

    msgs = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "search",
            "tool_calls": [{"function": {"name": "catalog_search", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "X" * 500},
        {"role": "assistant", "content": "done"},
    ]
    out = request_judgement(
        msgs,
        endpoint="http://judge.test",
        token="t",
        llm="openai:gpt-5.2",
        reasoning_effort="low",
        max_retries=1,
    )
    assert out.get("response") is not None
    assert out.get("tool_result_fallback_chars") == 100
    assert len(calls) >= 2
    assert calls[0] > calls[-1]

    # Timeout must not trigger the capped retry.
    calls.clear()

    def _timeout(*_a, **_k):
        calls.append(1)
        raise requests.Timeout("timed out")

    monkeypatch.setattr(requests, "post", _timeout)
    timed = request_judgement(
        msgs,
        endpoint="http://judge.test",
        token="t",
        llm="openai:gpt-5.2",
        max_retries=1,
    )
    assert timed.get("response") is None
    assert "tool_result_fallback_chars" not in timed
    assert len(calls) == 1  # no shorten retry after timeout


def test_prepare_strips_think_blocks_and_merges_same_role():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "<think>secret</think>visible"},
        {"role": "assistant", "content": "more"},
    ]
    out = _prepare_judge_messages(msgs)
    assert "secret" not in out[1]["content"]
    # Consecutive assistant turns merged into one.
    assert out[1]["content"] == "visible\nmore"
    assert sum(1 for m in out if m["role"] == "assistant") == 1


def test_prepare_strips_gemma4_channel_thought_blocks():
    """Gemma-4 uses <|channel>thought…<channel|>, not <think> (S-0034-04)."""
    msgs = [
        {"role": "user", "content": "find jeans"},
        {
            "role": "assistant",
            "content": (
                "<|channel>thought\n"
                "I should search the catalog and avoid inventing SKUs.\n"
                "<channel|>Here are some slim jeans."
            ),
        },
    ]
    out = _prepare_judge_messages(msgs)
    assert out[1]["content"] == "Here are some slim jeans."
    assert "<|channel>" not in out[1]["content"]
    assert "inventing SKUs" not in out[1]["content"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>secret</think>visible", "visible"),
        ("<think>unclosed mid-cut", ""),
        (
            "<|channel>thought\nI should search.\n<channel|>Here are some slim jeans.",
            "Here are some slim jeans.",
        ),
        ("<|channel>thought\n<channel|>Final answer only.", "Final answer only."),
        ("<|channel>thought\npartial reasoning with no close", ""),
        ("<|channel>thought\r\n<channel|>Hello.", "Hello."),
        ("<|channel>thought<channel|>Hello.", "Hello."),
        (
            "<|channel>thought\na\n<channel|>Hi. <|channel>thought\nb\n<channel|>Bye.",
            "Hi. Bye.",
        ),
        ("<|channel|>thought\n<channel|>Hello.", "Hello."),
        ("<|channel>thought\n</channel|>Hello.", "Hello."),
        ("&lt;|channel&gt;thought\n&lt;channel|&gt;Hello.", "Hello."),
        (
            "<|channel>thought\nsee <channel|> early\n<channel|>Hello.",
            "Hello.",
        ),
        ("Just a normal reply.", "Just a normal reply."),
    ],
)
def test_strip_thinking_formats(raw: str, expected: str):
    """Qwen <think> + Gemma-4 <|channel> variants used by strip_thinking / judge prep."""
    assert strip_thinking(raw) == expected


def test_prepare_trims_to_user_start_and_assistant_end():
    msgs = [
        {"role": "assistant", "content": "leading assistant dropped"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "trailing user dropped"},
    ]
    out = _prepare_judge_messages(msgs)
    assert out[0]["role"] == "user" and out[0]["content"] == "q"
    assert out[-1]["role"] == "assistant" and out[-1]["content"] == "a"


def test_prepare_empty_when_nothing_usable():
    assert _prepare_judge_messages([{"role": "system", "content": "x"}]) == []


# --------------------------------------------------------------------------- #
# JSON extraction from a reason-first reply
# --------------------------------------------------------------------------- #

def _full_obj(score=1):
    body = ", ".join(f'"{n}": {{"justification": "j", "score": {score}}}' for n in RUBRIC_NAMES)
    return "{" + body + "}"


def test_extract_prefers_fenced_block():
    text = f"Here is my reasoning...\n\n```json\n{_full_obj()}\n```\n"
    obj = _extract_json_block(text)
    assert obj is not None and obj[RUBRIC_NAMES[0]]["score"] == 1


def test_extract_unfenced_returns_none():
    # Without the ```json fence the response is a parse miss (caller re-rolls);
    # only fenced output is accepted.
    text = f"Some prose with a stray {{ brace.\nFinal answer: {_full_obj(0)}"
    assert _extract_json_block(text) is None


def test_extract_ignores_non_rubric_objects():
    # A leading JSON object without rubric keys must not be chosen.
    text = f'{{"unrelated": 1}}\n```json\n{_full_obj()}\n```'
    obj = _extract_json_block(text)
    assert obj is not None and all(n in obj for n in RUBRIC_NAMES)


def test_extract_returns_none_on_garbage():
    assert _extract_json_block("no json here at all") is None
    assert _extract_json_block("") is None


# --------------------------------------------------------------------------- #
# Anthropic backend: response normalization + error paths (mocked client)
# --------------------------------------------------------------------------- #

class _Block:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class _Resp:
    def __init__(self, text, stop_reason="end_turn"):
        self.content = [_Block(text)] if text is not None else []
        self.stop_reason = stop_reason


class _FakeClient:
    def __init__(self, resp):
        self._resp = resp
        self.messages = types.SimpleNamespace(create=self._create)
        self.last_kwargs = None

    def _create(self, **kwargs):
        self.last_kwargs = kwargs
        return self._resp


@pytest.fixture
def fake_client(monkeypatch):
    def _install(resp):
        client = _FakeClient(resp)
        monkeypatch.setattr(judge, "_anthropic_client", lambda max_retries: client)
        return client
    return _install


_DIALOG = [
    {"role": "user", "content": "find jeans"},
    {"role": "assistant", "content": "Here you go."},
]


def test_anthropic_normalizes_and_computes_aggregates(fake_client):
    text = (
        '```json\n{'
        + ", ".join(
            f'"{n}": {{"justification": "because", "score": {1 if i % 2 == 0 else 0}}}'
            for i, n in enumerate(RUBRIC_NAMES)
        )
        + "}\n```"
    )
    client = fake_client(_Resp(text))
    out = request_judgement_anthropic(_DIALOG, llm="anthropic:claude-opus-4-8")
    j = out["response"]
    assert set(j) == set(RUBRIC_NAMES) | {"Total Score", "Average Score"}
    # 3 of 5 rubrics scored 1 (indices 0,2,4).
    assert j["Total Score"]["score"] == 3.0
    assert j["Average Score"]["score"] == pytest.approx(0.6)
    assert all(j[n]["justification"] == "because" for n in RUBRIC_NAMES)
    # Model id passed without the provider prefix; no constrained-decoding format.
    assert client.last_kwargs["model"] == "claude-opus-4-8"
    assert "format" not in client.last_kwargs["output_config"]


def test_anthropic_reasoning_effort_overrides_default(fake_client):
    client = fake_client(_Resp(f"```json\n{_full_obj()}\n```"))
    request_judgement_anthropic(_DIALOG, llm="anthropic:claude-sonnet-4-6", reasoning_effort="high")
    assert client.last_kwargs["output_config"]["effort"] == "high"


class _SeqClient:
    """Returns a queued sequence of responses across successive create() calls."""

    def __init__(self, resps):
        self._resps = list(resps)
        self.calls = 0
        self.messages = types.SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        r = self._resps[min(self.calls, len(self._resps) - 1)]
        self.calls += 1
        return r


def test_anthropic_retries_on_transient_parse_miss(monkeypatch):
    # First completion is non-JSON prose; second is valid -> should self-heal.
    good = f"```json\n{_full_obj()}\n```"
    client = _SeqClient([_Resp("sorry, here are my thoughts only"), _Resp(good)])
    monkeypatch.setattr(judge, "_anthropic_client", lambda max_retries: client)
    out = request_judgement_anthropic(_DIALOG, llm="anthropic:claude-opus-4-8")
    assert out["response"] is not None
    assert client.calls == 2  # retried once, then succeeded


def test_anthropic_refusal_returns_error(fake_client):
    fake_client(_Resp("", stop_reason="refusal"))
    out = request_judgement_anthropic(_DIALOG, llm="anthropic:claude-opus-4-8")
    assert out["response"] is None and "refusal" in out["error"]


def test_anthropic_unparseable_returns_error(fake_client):
    fake_client(_Resp("I cannot produce JSON."))
    out = request_judgement_anthropic(_DIALOG, llm="anthropic:claude-opus-4-8")
    assert out["response"] is None and "parse error" in out["error"]


def test_anthropic_invalid_score_returns_error_after_retries(fake_client):
    # A persistently non-binary score still fails (after exhausting retries).
    bad = "{" + ", ".join(f'"{n}": {{"justification": "j", "score": 2}}' for n in RUBRIC_NAMES) + "}"
    fake_client(_Resp(f"```json\n{bad}\n```"))
    out = request_judgement_anthropic(_DIALOG, llm="anthropic:claude-opus-4-8")
    assert out["response"] is None and "invalid score" in out["error"]


def test_anthropic_retries_on_null_score_then_succeeds(monkeypatch):
    # First completion has score:null on one rubric (the observed real failure);
    # second is clean -> should self-heal rather than drop the whole judgement.
    null_one = "{" + ", ".join(
        f'"{n}": {{"justification": "j", "score": {"null" if i == 2 else 1}}}'
        for i, n in enumerate(RUBRIC_NAMES)
    ) + "}"
    client = _SeqClient([_Resp(f"```json\n{null_one}\n```"), _Resp(f"```json\n{_full_obj()}\n```")])
    monkeypatch.setattr(judge, "_anthropic_client", lambda max_retries: client)
    out = request_judgement_anthropic(_DIALOG, llm="anthropic:claude-opus-4-8")
    assert out["response"] is not None
    assert out["response"]["Total Score"]["score"] == 5.0
    assert client.calls == 2


def test_anthropic_unsupported_model_fails_fast(monkeypatch):
    # Older models 400 on thinking/output_config; reject up front (no API call)
    # with a clear message rather than silently nulling every cell.
    monkeypatch.setattr(
        judge, "_anthropic_client",
        lambda max_retries: pytest.fail("client must not be called for unsupported model"),
    )
    out = request_judgement_anthropic(_DIALOG, llm="anthropic:claude-3-5-sonnet-20241022")
    assert out["response"] is None
    assert "does not support adaptive thinking" in out["error"]
    assert "claude-3-5-sonnet-20241022" in out["error"]


def test_anthropic_invalid_effort_fails_fast(monkeypatch):
    # A typo'd effort 400s at the API and nulls everything; reject up front.
    monkeypatch.setattr(
        judge, "_anthropic_client",
        lambda max_retries: pytest.fail("client must not be called for invalid effort"),
    )
    out = request_judgement_anthropic(
        _DIALOG, llm="anthropic:claude-opus-4-8", reasoning_effort="hig"
    )
    assert out["response"] is None
    assert "invalid reasoning_effort" in out["error"] and "hig" in out["error"]


def test_anthropic_empty_dialog_returns_error(fake_client):
    fake_client(_Resp(f"```json\n{_full_obj()}\n```"))
    out = request_judgement_anthropic([{"role": "system", "content": "x"}], llm="anthropic:claude-opus-4-8")
    assert out["response"] is None and "No valid" in out["error"]


# --------------------------------------------------------------------------- #
# Provider routing
# --------------------------------------------------------------------------- #

def test_request_judgement_routes_anthropic(monkeypatch):
    called = {}

    def _fake(messages, *, llm, reasoning_effort, max_retries):
        called.update(llm=llm, reasoning_effort=reasoning_effort)
        return {"response": {"ok": True}}

    monkeypatch.setattr(judge, "request_judgement_anthropic", _fake)
    out = request_judgement(_DIALOG, llm="anthropic:claude-opus-4-8", reasoning_effort="low")
    assert out == {"response": {"ok": True}}
    assert called == {"llm": "anthropic:claude-opus-4-8", "reasoning_effort": "low"}


def test_request_judgement_non_anthropic_does_not_route(monkeypatch):
    # An openai: llm must NOT hit the anthropic path; force an early, identifiable
    # failure by pointing at an unroutable endpoint with no retries.
    monkeypatch.setattr(
        judge, "request_judgement_anthropic",
        lambda *a, **k: pytest.fail("anthropic path called for openai judge"),
    )
    out = request_judgement(
        _DIALOG, llm="openai:gpt-4.1", endpoint="http://127.0.0.1:0", token="t", max_retries=1
    )
    assert out["response"] is None  # connection error, but routed to HTTP path


def _all_ones_judgement() -> dict:
    j = {name: {"score": 1, "justification": "ok"} for name in RUBRIC_NAMES}
    j["Total Score"] = {"score": 5.0}
    j["Average Score"] = {"score": 1.0}
    return j


def test_clarification_guardrail_fails_ambiguous_opening_without_gender_question(monkeypatch):
    dialog = [
        {"role": "user", "content": "Got any soft-grunge baggy-jean outfits I can layer up?"},
        {
            "role": "assistant",
            "content": "Here are a few options.",
            "tool_calls": [
                {"function": {"name": "catalog_search", "arguments": {"query": "soft grunge baggy jeans"}}}
            ],
        },
    ]
    monkeypatch.setattr(judge, "request_judgement", lambda *_a, **_k: {"response": _all_ones_judgement()})

    out = judge_conversation(dialog, llm="openai:gpt-5.2")
    j = out["judgement"]
    assert j["Asking Clarification When Needed"]["score"] == 0
    assert "gender-ambiguous" in j["Asking Clarification When Needed"]["justification"]
    assert j["Total Score"]["score"] == 4.0
    assert j["Average Score"]["score"] == pytest.approx(0.8)


def test_clarification_guardrail_allows_first_turn_gender_question(monkeypatch):
    dialog = [
        {"role": "user", "content": "Got any soft-grunge baggy-jean outfits I can layer up?"},
        {
            "role": "assistant",
            "content": "Absolutely. Do you want women’s, men’s, or unisex options?",
        },
    ]
    monkeypatch.setattr(judge, "request_judgement", lambda *_a, **_k: {"response": _all_ones_judgement()})

    out = judge_conversation(dialog, llm="openai:gpt-5.2")
    assert out["judgement"]["Asking Clarification When Needed"]["score"] == 1


def test_clarification_guardrail_ignores_womens_in_product_title(monkeypatch):
    """Product titles with Women's + an unrelated size question are not clarification."""
    dialog = [
        {"role": "user", "content": "Got any soft-grunge baggy-jean outfits I can layer up?"},
        {
            "role": "assistant",
            "content": (
                "1. Title: ZAKIO Women's Y2K Baggy Jeans\n"
                "SKU: B098\n"
                "What size are you looking for?"
            ),
            "tool_calls": [
                {"function": {"name": "catalog_search", "arguments": {"query": "baggy jeans"}}}
            ],
        },
    ]
    monkeypatch.setattr(judge, "request_judgement", lambda *_a, **_k: {"response": _all_ones_judgement()})

    out = judge_conversation(dialog, llm="openai:gpt-5.2")
    assert out["judgement"]["Asking Clarification When Needed"]["score"] == 0


def test_clarification_guardrail_allows_relational_gender_cue(monkeypatch):
    """A relational cue (husband/wife/…) fixes gender, so searching T1 is fine."""
    dialog = [
        {"role": "user", "content": "I need some baggy jeans for my husband."},
        {
            "role": "assistant",
            "content": "Here are a few options.",
            "tool_calls": [
                {"function": {"name": "catalog_search", "arguments": {"query": "men baggy jeans"}}}
            ],
        },
    ]
    monkeypatch.setattr(judge, "request_judgement", lambda *_a, **_k: {"response": _all_ones_judgement()})

    out = judge_conversation(dialog, llm="openai:gpt-5.2")
    assert out["judgement"]["Asking Clarification When Needed"]["score"] == 1


def test_clarification_guardrail_allows_gendered_product_opener(monkeypatch):
    """An inherently-gendered item (dress) fixes gender, so searching T1 is fine."""
    dialog = [
        {"role": "user", "content": "Got any flowy layered boho dresses?"},
        {
            "role": "assistant",
            "content": "Here are a few options.",
            "tool_calls": [
                {"function": {"name": "catalog_search", "arguments": {"query": "boho dress"}}}
            ],
        },
    ]
    monkeypatch.setattr(judge, "request_judgement", lambda *_a, **_k: {"response": _all_ones_judgement()})

    out = judge_conversation(dialog, llm="openai:gpt-5.2")
    assert out["judgement"]["Asking Clarification When Needed"]["score"] == 1


def test_clarification_guardrail_still_fails_neutral_kids_opener(monkeypatch):
    """'For the kids' fixes no gender, so searching without asking still fails."""
    dialog = [
        {"role": "user", "content": "Looking for some jeans for the kids."},
        {
            "role": "assistant",
            "content": "Here are a few options.",
            "tool_calls": [
                {"function": {"name": "catalog_search", "arguments": {"query": "kids jeans"}}}
            ],
        },
    ]
    monkeypatch.setattr(judge, "request_judgement", lambda *_a, **_k: {"response": _all_ones_judgement()})

    out = judge_conversation(dialog, llm="openai:gpt-5.2")
    assert out["judgement"]["Asking Clarification When Needed"]["score"] == 0


def test_is_gender_ambiguous_opening_recognizes_cues():
    amb = judge._is_gender_ambiguous_opening
    # Fixed gender → not ambiguous.
    assert amb("men's jeans please") is False
    assert amb("I need baggy jeans for my husband.") is False
    assert amb("A dress for my wife's birthday") is False
    assert amb("Got any flowy layered boho dresses?") is False
    assert amb("Something nice for her") is False
    # No gender signal → still ambiguous.
    assert amb("Got any soft-grunge baggy-jean outfits I can layer up?") is True
    assert amb("Looking for some jeans for the kids.") is True
    assert amb("Got any jeans for me to try?") is True


# --------------------------------------------------------------------------- #
# gpt-oss high reasoning fallback default
# --------------------------------------------------------------------------- #

def test_judge_conversation_gpt_oss_high_skips_medium_fallback_by_default(monkeypatch):
    calls: list[dict] = []

    def _fake(messages, **kwargs):
        calls.append(kwargs)
        return {"response": None, "error": "500"}

    monkeypatch.setattr(judge, "request_judgement", _fake)
    out = judge_conversation(
        _DIALOG,
        llm="nebius:openai/gpt-oss-120b",
        reasoning_effort="high",
    )
    assert out["judgement"] is None
    assert len(calls) == 1
    assert calls[0]["reasoning_effort"] == "high"


def test_judge_conversation_gpt_oss_high_allows_opt_in_fallback(monkeypatch):
    calls: list[dict] = []

    def _fake(messages, **kwargs):
        calls.append(kwargs)
        if kwargs.get("reasoning_effort") == "medium":
            return {"response": {"Total Score": {"score": 3}}}
        return {"response": None, "error": "500"}

    monkeypatch.setattr(judge, "request_judgement", _fake)
    out = judge_conversation(
        _DIALOG,
        llm="nebius:openai/gpt-oss-120b",
        reasoning_effort="high",
        allow_reasoning_fallback=True,
    )
    assert out["judgement"] is not None
    assert out["reasoning_effort_fallback"] == "medium"
    assert [c["reasoning_effort"] for c in calls] == ["high", "medium"]


def test_judge_conversation_gpt_oss_medium_falls_back_to_low(monkeypatch):
    calls: list[dict] = []

    def _fake(messages, **kwargs):
        calls.append(kwargs)
        if kwargs.get("reasoning_effort") == "low":
            return {"response": {"Total Score": {"score": 3}}}
        return {"response": None, "error": "500"}

    monkeypatch.setattr(judge, "request_judgement", _fake)
    out = judge_conversation(
        _DIALOG,
        llm="nebius:openai/gpt-oss-120b",
        reasoning_effort="medium",
    )
    assert out["judgement"] is not None
    assert out["reasoning_effort_fallback"] == "low"
    assert [c["reasoning_effort"] for c in calls] == ["medium", "low"]
