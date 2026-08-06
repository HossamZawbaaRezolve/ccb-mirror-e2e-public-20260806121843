"""Customer dialog mode — v2 golden vs v3 seed isolation."""

from __future__ import annotations

from types import SimpleNamespace

from benchmark.customer import (
    CUSTOMER_GOLDEN_DIALOG_PROMPT,
    CUSTOMER_SEED_DIALOG_PROMPT,
    END_MARKER,
    CustomerEmulationAgent,
    format_scenario_text,
)
from benchmark.conversation import _opening_user_messages


def test_golden_mode_uses_full_dialog_in_prompt() -> None:
    golden = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "follow up"},
    ]
    agent = CustomerEmulationAgent("m", "http://x", "k")
    prompt = agent.build_system_prompt(golden, dialog_mode="golden")
    assert CUSTOMER_GOLDEN_DIALOG_PROMPT.split("{scenario_text}")[0] in prompt
    assert format_scenario_text(golden) in prompt
    assert "Sample dialogue:" in prompt
    assert CUSTOMER_SEED_DIALOG_PROMPT.split("{scenario_text}")[0] not in prompt


def test_seed_mode_uses_opening_line_and_narrative() -> None:
    golden = [
        {"role": "user", "content": "Need a dress"},
        {"role": "assistant", "content": "legacy line must not appear"},
    ]
    agent = CustomerEmulationAgent("m", "http://x", "k")
    opener = _opening_user_messages(golden)
    prompt = agent.build_system_prompt(
        opener,
        "User wants a summer dress under $80.",
        dialog_mode="seed",
    )
    assert CUSTOMER_SEED_DIALOG_PROMPT.split("{scenario_text}")[0] in prompt
    assert "User: Need a dress" in prompt
    assert "legacy line must not appear" not in prompt
    assert "Persona / shopping intent" in prompt


def test_golden_mode_default_matches_v2_signature() -> None:
    golden = [{"role": "user", "content": "jeans"}]
    agent = CustomerEmulationAgent("m", "http://x", "k")
    # v2 call shape: build_system_prompt(golden_messages) only
    prompt = agent.build_system_prompt(golden)
    assert "Sample dialogue:" in prompt
    assert "User: jeans" in prompt


class _StubCompletions:
    def __init__(self, contents: list[str]) -> None:
        self._contents = list(contents)
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        message = SimpleNamespace(content=self._contents.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _agent_with_replies(contents: list[str]) -> tuple[CustomerEmulationAgent, _StubCompletions]:
    agent = CustomerEmulationAgent("m", "http://x", "k")
    completions = _StubCompletions(contents)
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return agent, completions


def test_generate_turn_strips_reasoning_channel() -> None:
    agent, _ = _agent_with_replies(
        ["<|channel>thought\nask about size\n<channel|>Do you have size 8?"]
    )
    assert agent.generate_turn("sys", []) == "Do you have size 8?"


def test_generate_turn_retries_when_reply_is_reasoning_only(monkeypatch) -> None:
    monkeypatch.setattr("benchmark.customer.time.sleep", lambda _s: None)
    agent, completions = _agent_with_replies(
        ["<|channel>thought\nno visible answer", "Any of these in navy?"]
    )
    assert agent.generate_turn("sys", []) == "Any of these in navy?"
    assert completions.calls == 2


def test_generate_turn_ends_dialog_instead_of_returning_empty(monkeypatch) -> None:
    """An empty turn would desync the dialog, so terminate cleanly instead."""
    monkeypatch.setattr("benchmark.customer.time.sleep", lambda _s: None)
    agent, completions = _agent_with_replies(
        ["<|channel>thought\na", "<think>b", ""]
    )
    assert agent.generate_turn("sys", []) == END_MARKER
    assert completions.calls == 3


def test_generate_turn_raises_api_error_instead_of_ending(monkeypatch) -> None:
    """Transport failures must surface; do not mask them as a clean dialog end."""
    monkeypatch.setattr("benchmark.customer.time.sleep", lambda _s: None)

    class _Boom:
        calls = 0

        def create(self, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("upstream 503")
            message = SimpleNamespace(content="<|channel>thought\nonly reasoning")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    agent = CustomerEmulationAgent("m", "http://x", "k")
    boom = _Boom()
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=boom))
    try:
        agent.generate_turn("sys", [])
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "503" in str(exc)
    assert boom.calls == 3
