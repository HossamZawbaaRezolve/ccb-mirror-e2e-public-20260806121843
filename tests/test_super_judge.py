"""Unit tests for super_judge.py — prompt building, normalization, routing, retry. No network."""

from __future__ import annotations

import pytest

from benchmark import super_judge as sj
from benchmark.judge import _extract_json_block, _iter_brace_objects
from benchmark.super_judge import (
    _build_user_message,
    _normalize_arbitration,
    _output_instruction,
    _render_opinions,
    family_of,
    request_arbitration,
)

_DIALOG = [
    {"role": "user", "content": "I want men's slim jeans size 32."},
    {"role": "assistant", "content": "Here is a women's slim jean."},
]
_INTENT = "Intent Understanding & User Guidance"
_GROUND = "Grounding, Coherence & Non-Hallucination"
_OPINIONS = {
    _INTENT: [
        ("Judge A", 0, "Wrong gender — user asked for men's."),
        ("Judge B", 1, "Found slim jeans in the right size."),
    ]
}


def _fence(obj_pairs: dict[str, tuple[int, str]]) -> str:
    body = ", ".join(
        f'"{name}": {{"justification": "{just}", "score": {score}}}'
        for name, (score, just) in obj_pairs.items()
    )
    return f"reasoning here...\n```json\n{{{body}}}\n```"


@pytest.fixture
def fake_backend(monkeypatch):
    """Install a scripted backend for *all* families; returns the recorder.

    ``script`` is a list whose items are either a string (returned as the model's
    text) or an Exception instance (raised), consumed one per backend call.
    """
    class Recorder:
        def __init__(self):
            self.script = []
            self.calls = []

        def __call__(self, system, user, model, effort, max_retries):
            self.calls.append({"system": system, "user": user, "model": model, "effort": effort})
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    rec = Recorder()
    monkeypatch.setattr(sj, "_BACKENDS", {k: rec for k in sj._BACKENDS})
    # Avoid real sleeps in the retry path.
    monkeypatch.setattr(sj.time, "sleep", lambda *_: None)
    return rec


# --------------------------------------------------------------------------- #
# Prompt building
# --------------------------------------------------------------------------- #

def test_output_instruction_lists_only_disputed_rubrics():
    instr = _output_instruction([_INTENT])
    assert _INTENT in instr
    assert "1 key(s)" in instr
    # Other rubrics must not be requested.
    assert _GROUND not in instr


def test_render_opinions_is_anonymized_and_ordered():
    text = _render_opinions(_OPINIONS)
    assert f'### Rubric: "{_INTENT}"' in text
    assert "Judge A scored 0:" in text
    assert "Judge B scored 1:" in text
    # No raw model/family names leak in.
    assert "claude" not in text.lower() and "gpt" not in text.lower()


def test_build_user_message_embeds_transcript_and_opinions():
    msg = _build_user_message("USER: hi\n\nASSISTANT: bye", _OPINIONS)
    assert "=== CONVERSATION ===" in msg
    assert "USER: hi" in msg
    assert "=== JUDGE OPINIONS (disputed rubrics) ===" in msg
    assert "Wrong gender" in msg


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #

def test_normalize_keeps_only_requested_rubrics():
    parsed = {
        _INTENT: {"score": 0, "justification": "x"},
        _GROUND: {"score": 1, "justification": "y"},  # not requested
    }
    out, err = _normalize_arbitration(parsed, [_INTENT])
    assert err is None
    assert set(out) == {_INTENT}
    assert out[_INTENT] == {"score": 0, "justification": "x"}
    # Partial judgement: no Total/Average synthesized.
    assert "Total Score" not in out


@pytest.mark.parametrize("bad", [None, 2, "1", 0.5])
def test_normalize_rejects_non_binary_score(bad):
    out, err = _normalize_arbitration({_INTENT: {"score": bad}}, [_INTENT])
    assert out is None
    assert _INTENT in err


def test_normalize_rejects_missing_rubric():
    out, err = _normalize_arbitration({_GROUND: {"score": 1}}, [_INTENT])
    assert out is None


@pytest.mark.parametrize("cell,expected", [(0, 0), (1, 1), (True, 1), (False, 0)])
def test_normalize_accepts_bare_score(cell, expected):
    """Some models emit {"<rubric>": 1} instead of {"score": 1}; accept it, don't crash."""
    out, err = _normalize_arbitration({_INTENT: cell}, [_INTENT])
    assert err is None
    assert out[_INTENT] == {"score": expected, "justification": ""}


@pytest.mark.parametrize("cell", ["1", 2, 0.5, None, [1]])
def test_normalize_rejects_malformed_cell_without_raising(cell):
    """A non-dict / non-binary cell returns an error tuple rather than raising."""
    out, err = _normalize_arbitration({_INTENT: cell}, [_INTENT])
    assert out is None and err


# --------------------------------------------------------------------------- #
# Family routing
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "llm,fam",
    [
        ("anthropic:claude-opus-4-8", "anthropic"),
        ("openai:gpt-5.2", "openai"),
        ("google:gemini-3.1-pro-preview", "google"),
        ("gemini:gemini-3.1-pro-preview", "google"),
        ("nebius:deepseek-ai/DeepSeek-V4-Pro", "nebius"),
        ("deepinfra:deepseek-ai/DeepSeek-V3.2", "deepinfra"),
    ],
)
def test_family_of(llm, fam):
    assert family_of(llm) == fam


def test_compat_model_id_keeps_org_path(fake_backend):
    """An org-namespaced model id (deepseek-ai/...) is passed through intact."""
    fake_backend.script = [_fence({_INTENT: (0, "x")})]
    request_arbitration(_DIALOG, _OPINIONS, llm="nebius:deepseek-ai/DeepSeek-V4-Pro")
    assert fake_backend.calls[0]["model"] == "deepseek-ai/DeepSeek-V4-Pro"


def test_family_of_rejects_unknown():
    with pytest.raises(ValueError):
        family_of("mistral:foo")


# --------------------------------------------------------------------------- #
# request_arbitration end-to-end (faked backend)
# --------------------------------------------------------------------------- #

def test_arbitration_success(fake_backend):
    fake_backend.script = [_fence({_INTENT: (0, "wrong gender")})]
    out = request_arbitration(_DIALOG, _OPINIONS, llm="openai:gpt-5.2", reasoning_effort="low")
    assert out["response"] == {_INTENT: {"score": 0, "justification": "wrong gender"}}
    # Disputed-only output contract + model id stripped of prefix.
    assert fake_backend.calls[0]["model"] == "gpt-5.2"
    assert _INTENT in fake_backend.calls[0]["system"]


def test_arbitration_retries_parse_miss_then_succeeds(fake_backend):
    fake_backend.script = ["no json here", _fence({_INTENT: (1, "ok")})]
    out = request_arbitration(_DIALOG, _OPINIONS, llm="anthropic:claude-opus-4-8")
    assert out["response"][_INTENT]["score"] == 1
    assert len(fake_backend.calls) == 2


def test_arbitration_retries_transient_exception_then_succeeds(fake_backend):
    fake_backend.script = [RuntimeError("Server disconnected"), _fence({_INTENT: (0, "x")})]
    out = request_arbitration(_DIALOG, _OPINIONS, llm="google:gemini-3.1-pro-preview")
    assert out["response"][_INTENT]["score"] == 0
    assert len(fake_backend.calls) == 2


def test_arbitration_exhausts_retries_returns_error(fake_backend):
    fake_backend.script = ["nope"] * sj._PARSE_RETRIES
    out = request_arbitration(_DIALOG, _OPINIONS, llm="openai:gpt-5.2")
    assert out["response"] is None
    assert "parse error" in out["error"]


def test_arbitration_persistent_exception_returns_error(fake_backend):
    fake_backend.script = [RuntimeError("boom")] * sj._PARSE_RETRIES
    out = request_arbitration(_DIALOG, _OPINIONS, llm="google:gemini-3.1-pro-preview")
    assert out["response"] is None
    assert "call failed" in out["error"]


def test_arbitration_no_disputed_rubrics_errors():
    out = request_arbitration(_DIALOG, {}, llm="openai:gpt-5.2")
    assert out["response"] is None
    assert "no disputed rubrics" in out["error"]


def test_arbitration_invalid_effort_errors():
    out = request_arbitration(_DIALOG, _OPINIONS, llm="openai:gpt-5.2", reasoning_effort="ultra")
    assert out["response"] is None
    assert "invalid reasoning_effort" in out["error"]


def test_arbitration_unknown_family_errors():
    out = request_arbitration(_DIALOG, _OPINIONS, llm="mistral:foo")
    assert out["response"] is None
    assert "unsupported super-judge llm" in out["error"]


def test_arbitration_empty_dialog_errors(fake_backend):
    out = request_arbitration([], _OPINIONS, llm="openai:gpt-5.2")
    assert out["response"] is None
    assert "No valid user->assistant pairs" in out["error"]


# --------------------------------------------------------------------------- #
# Robust JSON extraction (Nemotron-style reasoning models)
# --------------------------------------------------------------------------- #

def _obj(score: int = 1) -> str:
    return f'{{"{_INTENT}": {{"justification": "ok", "score": {score}}}}}'


def test_extract_json_block_fenced():
    text = f"reasoning...\n```json\n{_obj(0)}\n```"
    assert _extract_json_block(text)[_INTENT]["score"] == 0


def test_extract_json_block_unfenced():
    """Reasoning models sometimes drop the code fence entirely."""
    text = f"Here is my decision: {_obj(1)} done."
    assert _extract_json_block(text)[_INTENT]["score"] == 1


def test_extract_json_block_recovers_when_closing_fence_missing():
    """Truncated/garbled fence: brace matching still recovers the object."""
    text = f"thinking out loud...\n```json\n{_obj(0)}"  # no closing ```
    assert _extract_json_block(text)[_INTENT]["score"] == 0


def test_extract_json_block_ignores_braces_inside_strings():
    text = (
        f'{{"{_INTENT}": {{"justification": "uses {{curly}} braces", "score": 1}}}}'
    )
    out = _extract_json_block(text)
    assert out[_INTENT]["score"] == 1
    assert "{curly}" in out[_INTENT]["justification"]


def test_extract_json_block_picks_last_object():
    """When the model restates its answer, prefer the final object."""
    text = f"draft {_obj(1)} ... final answer {_obj(0)}"
    assert _extract_json_block(text)[_INTENT]["score"] == 0


def test_extract_json_block_returns_none_without_rubric():
    assert _extract_json_block('{"foo": 1}') is None
    assert _extract_json_block("no json at all") is None


def test_iter_brace_objects_handles_nesting_and_escapes():
    text = r'{"a": {"b": 1}} trailing {"c": "quote \" and {brace"}'
    objs = list(_iter_brace_objects(text))
    assert objs[0] == '{"a": {"b": 1}}'
    assert objs[1] == r'{"c": "quote \" and {brace"}'
