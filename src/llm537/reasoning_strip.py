"""Strip model reasoning / thinking blocks from assistant text.

Supports:
- Qwen-style ``<think>...</think>`` (and unclosed ``<think>...`` tails)
- Gemma-4 channel thoughts ``<|channel>thought\\n...<channel|>`` (and
  common variants: extra pipe on open, XML-ish close, HTML-escaped tokens,
  multiple blocks, and a ``<channel|>`` that appears inside the thought body)
"""

from __future__ import annotations

import re

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>[\s\S]*", re.IGNORECASE)

# Gemma-4 open: <|channel> or <|channel|> (some decoders); HTML-escaped forms too.
_CHANNEL_OPEN_RE = re.compile(
    r"(?:<\|channel\|?>|&lt;\|channel\|?&gt;)",
    re.IGNORECASE,
)
# Close variants: <channel|>, </channel|>, </|channel|>, and HTML-escaped.
_CHANNEL_CLOSE_RE = re.compile(
    r"(?:</?channel\|>|</\|channel\|>|&lt;/?channel\|&gt;|&lt;/\|channel\|&gt;)\s*",
    re.IGNORECASE,
)


def _strip_channel_blocks(text: str) -> str:
    """Remove Gemma-4 ``<|channel>…<channel|>`` blocks (incl. variants).

    Each open is paired with the *last* close before the next open so an
    accidental ``<channel|>`` inside the thought body does not leave a leak,
    while consecutive channel blocks still strip independently.
    """
    while True:
        m_open = _CHANNEL_OPEN_RE.search(text)
        if not m_open:
            break
        start = m_open.start()
        after_open = m_open.end()
        m_next = _CHANNEL_OPEN_RE.search(text, after_open)
        region_end = m_next.start() if m_next else len(text)
        region = text[after_open:region_end]
        closes = list(_CHANNEL_CLOSE_RE.finditer(region))
        if closes:
            end = after_open + closes[-1].end()
            text = text[:start] + text[end:]
        else:
            # Unclosed channel: drop through end of this region (or EOS).
            text = text[:start] + text[region_end:]
    return text


def strip_thinking(text: str) -> str:
    """Remove reasoning blocks emitted by thinking / channel-reasoning models."""
    if not text:
        return ""
    text = _strip_channel_blocks(text)
    text = _THINK_RE.sub("", text)
    text = _THINK_UNCLOSED_RE.sub("", text)
    return text.strip()
