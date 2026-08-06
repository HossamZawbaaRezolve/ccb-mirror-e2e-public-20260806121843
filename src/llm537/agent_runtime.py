from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

from .catalog_schema import section_body_is_substantive
from .config import LLMConfig
from .rag_refinement import RAGRefiner
from .reasoning_strip import strip_thinking
from .search_tool import CatalogSearchTool


TRANSIENT_LLM_ERROR_MARKERS = (
    "Error code: 429",
    "Error code: 500",
    "Error code: 502",
    "Error code: 503",
    "Error code: 504",
    "connection error",
    "rate limit",
    "model busy",
    "retry later",
    "timeout",
    "temporarily unavailable",
    "inference error",
)

KNOWN_TOOL_NAMES = {"catalog_search", "add_to_cart"}

# Aliases that models may emit instead of the canonical tool names above.
_TOOL_ALIASES = {"search_catalog": "catalog_search"}


_TOOL_OMITTED = "[tool result omitted for context window]"

# Compaction tiers for catalog hits under AGENT_TOOL_RESULT_MAX_CHARS.
# Prefer richer payloads; fall back to slimmer ones so the cap always shrinks
# instead of returning the full uncapped enrichment (bad for 32k hosts).
_COMPACT_TIER_FULL = "full"
_COMPACT_TIER_NO_RAW = "no_raw"
_COMPACT_TIER_STRUCTURED = "structured"
_COMPACT_TIER_CORE = "core"
_COMPACT_TIER_STUB = "stub"


def _parse_agent_tool_result_max_chars(raw: str | None = None) -> int:
    """Parse ``AGENT_TOOL_RESULT_MAX_CHARS``; invalid/missing values → 0 (disabled)."""
    if raw is None:
        raw = os.getenv("AGENT_TOOL_RESULT_MAX_CHARS", "0")
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return 0
    return max(0, value)


def _truncate_field(value: str, limit: int) -> str:
    text = value.strip()
    if len(text) <= limit:
        return text
    cut = text[: max(0, limit - 1)].rstrip()
    return f"{cut}…"


def _covered_section_names(
    *,
    features: str = "",
    description: str = "",
    details: str = "",
) -> set[str]:
    """Section headers already represented by structured enrichment fields."""
    covered = {
        name
        for name, present in (
            ("features", features),
            ("description", description),
            ("details", details),
        )
        if present
    }
    # Jeans feeds nest features/description under ## Attributes.
    if features or description:
        covered.add("attributes")
    return covered


def _compact_catalog_item(
    item: dict[str, Any],
    *,
    tier: str = _COMPACT_TIER_FULL,
) -> dict[str, Any]:
    """Compact a catalog hit for a truncated tool-result envelope.

    Tiers drop redundant / bulky fields progressively while keeping product
    identity intact (never mid-cut across hits):

    - ``full``: structured enrichment + sections + raw ``md``
    - ``no_raw``: drop ``md`` and sections already covered by structured fields
    - ``structured``: drop ``md`` and all ``sections``
    - ``core``: identity + short features/description (no details/attrs/md)
    - ``stub``: sku / title / price / score / rank only
    """
    out: dict[str, Any] = {}
    for key in (
        "sku",
        "title",
        "url",
        "price",
        "currency",
        "brand",
        "availability",
        "gender",
        "age_group",
        "main_category",
        "score",
        "rank",
        "variant_count",
    ):
        val = item.get(key)
        if val is not None and val != "":
            out[key] = val

    if tier == _COMPACT_TIER_STUB:
        return out

    for key in ("colors", "materials", "categories"):
        val = item.get(key)
        if isinstance(val, list) and val:
            out[key] = list(val)

    sizes = item.get("sizes") or item.get("available_sizes")
    if isinstance(sizes, list) and sizes:
        out["available_sizes"] = list(sizes)

    features = ""
    description = ""
    details = ""
    for key in ("features", "description", "details"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            text = val.strip()
            if tier == _COMPACT_TIER_CORE:
                if key == "details":
                    continue
                text = _truncate_field(text, 240 if key == "features" else 320)
            if key == "features":
                features = text
            elif key == "description":
                description = text
            else:
                details = text
            out[key] = text

    if tier == _COMPACT_TIER_CORE:
        return out

    attrs = item.get("attributes")
    if isinstance(attrs, dict) and attrs:
        out["attributes"] = dict(attrs)

    if tier == _COMPACT_TIER_STRUCTURED:
        return out

    sections = item.get("sections")
    if isinstance(sections, dict) and sections:
        if tier == _COMPACT_TIER_NO_RAW:
            covered = _covered_section_names(
                features=features, description=description, details=details,
            )
            residual = {
                name: body
                for name, body in sections.items()
                if section_body_is_substantive(str(body or ""))
                and str(name).strip().lower() not in covered
            }
            if residual:
                out["sections"] = residual
        else:
            out["sections"] = dict(sections)

    if tier == _COMPACT_TIER_FULL:
        raw_md = item.get("md")
        if isinstance(raw_md, str) and raw_md.strip():
            out["md"] = raw_md

    return out


def _truncated_tool_results_json(
    results: list[dict[str, Any]],
    max_chars: int,
    *,
    summary: str = "",
) -> str | None:
    """Pack catalog hits into a truncated envelope under ``max_chars``.

    Tries progressively slimmer tiers so the cap almost always shrinks the
    payload. Only returns ``None`` when even a stub envelope cannot fit.
    """
    summary_text = summary or ""
    summary_limits: tuple[int | None, ...] = (None, 500, 200, 80, 0)
    tiers = (
        _COMPACT_TIER_FULL,
        _COMPACT_TIER_NO_RAW,
        _COMPACT_TIER_STRUCTURED,
        _COMPACT_TIER_CORE,
        _COMPACT_TIER_STUB,
    )

    def _dumps(
        hits: list[dict[str, Any]],
        *,
        omitted: int,
        note: str,
        summary_slice: str,
    ) -> str:
        return json.dumps(
            {
                "truncated": True,
                "note": note,
                "summary": summary_slice,
                "results_count": len(results),
                "results": hits,
                "omitted": omitted,
            },
            ensure_ascii=False,
        )

    # 1) All hits at each enrichment tier (richest → stub).
    for tier in tiers:
        compact = [_compact_catalog_item(item, tier=tier) for item in results]
        note = (
            "tool result compacted for context window"
            if tier == _COMPACT_TIER_FULL
            else f"tool result compacted for context window ({tier})"
        )
        for summary_limit in summary_limits:
            slice_text = summary_text if summary_limit is None else summary_text[:summary_limit]
            payload = _dumps(compact, omitted=0, note=note, summary_slice=slice_text)
            if len(payload) <= max_chars:
                return payload

    # 2) Keep top-N structured hits; stub the rest (prefer dropping bulk over
    #    returning the uncapped original payload).
    if results:
        structured = [
            _compact_catalog_item(item, tier=_COMPACT_TIER_STRUCTURED) for item in results
        ]
        stubs = [_compact_catalog_item(item, tier=_COMPACT_TIER_STUB) for item in results]
        for keep in range(len(results) - 1, 0, -1):
            mixed = structured[:keep] + stubs[keep:]
            omitted = len(results) - keep
            for summary_limit in summary_limits:
                slice_text = (
                    summary_text if summary_limit is None else summary_text[:summary_limit]
                )
                payload = _dumps(
                    mixed,
                    omitted=omitted,
                    note="tool result compacted for context window (top hits + stubs)",
                    summary_slice=slice_text,
                )
                if len(payload) <= max_chars:
                    return payload

    # 3) Last resort: empty results with count only.
    for summary_limit in summary_limits:
        slice_text = summary_text if summary_limit is None else summary_text[:summary_limit]
        payload = _dumps(
            [],
            omitted=len(results),
            note="tool result compacted for context window (summary only)",
            summary_slice=slice_text,
        )
        if len(payload) <= max_chars:
            return payload
    return None


def _cap_markdown_payload(
    payload: str,
    max_chars: int,
    *,
    results: list[dict[str, Any]] | None = None,
) -> str:
    """Shrink markdown catalog cards without mid-cutting a card body."""
    if max_chars <= 0 or len(payload) <= max_chars:
        return payload
    if not results:
        note = (
            "[tool result omitted for context window: markdown payload exceeds "
            f"AGENT_TOOL_RESULT_MAX_CHARS={max_chars}]"
        )
        return note if len(note) <= max_chars else _TOOL_OMITTED

    def _slim_item(item: dict[str, Any]) -> dict[str, Any]:
        """Identity + short structured text for tight markdown budgets."""
        slim = _compact_catalog_item(item, tier=_COMPACT_TIER_CORE)
        return slim

    # Prefer cards without redundant raw md, then slim fields, then drop cards.
    # include_raw_md=True is never tried here: it is always >= the no-md variant.
    variants: list[list[str]] = [
        [_product_to_markdown(item, include_raw_md=False) for item in results],
        [_product_to_markdown(_slim_item(item), include_raw_md=False) for item in results],
    ]

    for cards in variants:
        for keep in range(len(cards), 0, -1):
            body = "\n\n---\n\n".join(cards[:keep])
            omitted = len(cards) - keep
            if omitted:
                body = (
                    f"{body}\n\n---\n\n"
                    f"[truncated: showing {keep} of {len(cards)} products]"
                )
            if len(body) <= max_chars:
                return body

    note = (
        f"[tool result truncated: {len(results)} products omitted for context window]"
    )
    return note if len(note) <= max_chars else _TOOL_OMITTED


def _cap_tool_payload(
    payload: str,
    max_chars: int,
    *,
    results: list[dict[str, Any]] | None = None,
    summary: str = "",
    is_markdown: bool = False,
) -> str:
    """Cap a tool payload under ``max_chars`` via tiered compaction.

    Always prefers a shrunk envelope over the original uncapped payload when
    the budget is set. Markdown cards are rebuilt / dropped whole — never
    mid-sliced through product text.
    """
    if max_chars <= 0 or len(payload) <= max_chars:
        return payload
    if is_markdown:
        return _cap_markdown_payload(payload, max_chars, results=results)

    recovered_summary = summary
    if results is None:
        # Recover hits from the JSON body when the caller forgot to pass them —
        # never fall through to the uncapped original under a set budget.
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list):
            results = data
        elif isinstance(data, dict) and isinstance(data.get("results"), list):
            results = data["results"]
            if not recovered_summary:
                recovered_summary = str(data.get("summary") or "")
        else:
            note = (
                "[tool result omitted for context window: "
                f"AGENT_TOOL_RESULT_MAX_CHARS={max_chars}]"
            )
            return note if len(note) <= max_chars else _TOOL_OMITTED

    truncated = _truncated_tool_results_json(
        results, max_chars, summary=recovered_summary,
    )
    if truncated is not None:
        return truncated
    # Extreme budgets: still avoid returning the uncapped original.
    fallback = json.dumps(
        {
            "truncated": True,
            "note": "tool result compacted for context window (budget exhausted)",
            "summary": (recovered_summary or "")[:80],
            "results_count": len(results),
            "results": [],
            "omitted": len(results),
        },
        ensure_ascii=False,
    )
    return fallback if len(fallback) <= max_chars else _TOOL_OMITTED


def _is_transient_llm_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(marker.lower() in message for marker in TRANSIENT_LLM_ERROR_MARKERS)


def _is_context_length_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "context length",
            "maximum context",
            "input length",
            "context_length_exceeded",
            "too many tokens",
        )
    )


def _safe_shrink_tool_content(content: str, max_chars: int) -> str | None:
    """Shrink a tool message without mid-cutting products. ``None`` if unsafe."""
    if len(content) <= max_chars:
        return content
    if content == _TOOL_OMITTED:
        return content

    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return None

    if isinstance(data, list):
        return _truncated_tool_results_json(data, max_chars, summary="")
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        return _truncated_tool_results_json(
            data["results"],
            max_chars,
            summary=str(data.get("summary") or ""),
        )
    return None


def _shrink_messages_for_context(messages: list[dict[str, Any]], *, max_tool_chars: int = 2500) -> bool:
    """Reduce context safely in-place. Returns True if anything changed.

    Never mid-cuts catalog tool payloads. Prefers omitting older tool turns,
    then tiered compaction of remaining tool results (drop raw md / stubs /
    omit hits as needed), then dropping older conversation turns.
    """
    changed = False

    def _tool_indexes() -> list[int]:
        return [i for i, m in enumerate(messages) if m.get("role") == "tool"]

    # 1) Omit older tool results entirely (keep the last two).
    tool_idxs = _tool_indexes()
    for i in tool_idxs[:-2]:
        content = messages[i].get("content") or ""
        if content and content != _TOOL_OMITTED:
            messages[i] = {**messages[i], "content": _TOOL_OMITTED}
            changed = True
    if changed:
        return True

    # 2) Safely compact remaining oversized tool payloads (no mid-cuts).
    tool_idxs = _tool_indexes()
    newest_tool = tool_idxs[-1] if tool_idxs else None
    for i in tool_idxs:
        m = messages[i]
        content = m.get("content") or ""
        if len(content) <= max_tool_chars:
            continue
        shrunk = _safe_shrink_tool_content(content, max_tool_chars)
        if shrunk is not None and shrunk != content:
            messages[i] = {**m, "content": shrunk}
            changed = True
        elif shrunk is None and content != _TOOL_OMITTED and i != newest_tool:
            # Cannot compact safely — omit this older/large tool result wholesale
            # rather than slicing through product text.
            messages[i] = {**m, "content": _TOOL_OMITTED}
            changed = True
    if changed:
        return True

    # 3) Truncate long assistant / user history at newline boundaries.
    for i, m in enumerate(messages):
        role = m.get("role")
        if role not in ("assistant", "user"):
            continue
        if role == "user" and i == len(messages) - 1:
            continue
        content = m.get("content") or ""
        if len(content) <= 1500:
            continue
        cut = content[:1500]
        nl = cut.rfind("\n")
        if nl >= 750:
            cut = cut[:nl]
        messages[i] = {
            **m,
            "content": cut + "\n...[truncated for context window]...",
        }
        changed = True
    if changed:
        return True

    # 4) As a last resort, omit the newest oversized tool result wholesale
    #    (still no mid-cut) so the completion can proceed.
    for i in reversed(_tool_indexes()):
        content = messages[i].get("content") or ""
        if len(content) > max_tool_chars and content != _TOOL_OMITTED:
            messages[i] = {**messages[i], "content": _TOOL_OMITTED}
            return True

    # 5) Drop oldest non-system turns until something moves.
    droppable = [
        i for i, m in enumerate(messages)
        if m.get("role") in ("user", "assistant", "tool") and i < len(messages) - 1
    ]
    if len(droppable) >= 2:
        del messages[droppable[0]]
        return True
    return False


def _normalize_tool_name(name: str) -> str:
    candidate = (name or "").strip()
    if candidate in KNOWN_TOOL_NAMES:
        return candidate

    # Check aliases first (e.g. search_catalog → catalog_search)
    if candidate in _TOOL_ALIASES:
        return _TOOL_ALIASES[candidate]

    match = re.search(r"[A-Za-z_][A-Za-z0-9_]*", candidate)
    if not match:
        return candidate

    normalized = match.group(0)
    if normalized in _TOOL_ALIASES:
        return _TOOL_ALIASES[normalized]
    if normalized in KNOWN_TOOL_NAMES:
        return normalized
    return candidate


def _format_value(value: Any) -> str:
    """Format a value for markdown display."""
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


def _product_to_markdown(
    product: dict[str, Any],
    *,
    include_raw_md: bool = True,
) -> str:
    """Convert a product dict into Rezolve QP-style Markdown.

    Structured enrichment (``features`` / ``description`` / ``details`` /
    ``attributes``) is emitted first. Remaining ``sections`` (and optionally
    the raw feed ``md``) are appended so product-feed narrative is not dropped
    from the tool response shown to the LLM. Cap paths may set
    ``include_raw_md=False`` to avoid duplicating structured fields.
    """
    sku = product.get("sku", "")
    title = product.get("title", sku)
    availability = product.get("availability", "")
    url = product.get("url", "")
    features = str(product.get("features") or "").strip()
    description = str(product.get("description") or "").strip()
    details = str(product.get("details") or "").strip()
    reason = str(product.get("reason") or "").strip()
    attributes = product.get("attributes") or {}
    sections = product.get("sections") or {}
    raw_md = str(product.get("md") or "").strip()

    md = [f"### {title}", f"**SKU:** {sku}"]

    if availability:
        md.append(f"**Availability:** {availability}")

    # Core fields
    for key, label in [
        ("price", "Price"),
        ("currency", "Currency"),
        ("brand", "Brand"),
        ("main_category", "Main Category"),
        ("gender", "Gender"),
        ("age_group", "Age Group"),
    ]:
        val = product.get(key)
        if val:
            md.append(f"**{label}:** {_format_value(val)}")

    # List fields
    for key, label in [
        ("categories", "Categories"),
        ("colors", "Colors"),
        ("materials", "Materials"),
        ("available_sizes", "Sizes"),
    ]:
        val = product.get(key)
        if val:
            md.append(f"**{label}:** {_format_value(val)}")

    if features:
        md.append(f"**Features:** {features}")

    if product.get("variant_count") is not None:
        md.append(f"**Variants:** {product['variant_count']}")

    if url:
        md.append(f"\n[View product]({url})")

    if description:
        md.extend(["", "**Description:**", description])

    if details:
        md.extend(["", "**Details:**", details])

    if isinstance(attributes, dict) and attributes:
        md.extend(["", "**Attributes:**"])
        for key, value in attributes.items():
            md.append(f"- {key}: {_format_value(value)}")

    covered_sections = _covered_section_names(
        features=features, description=description, details=details,
    )

    if isinstance(sections, dict):
        for name, body in sections.items():
            body_text = str(body or "").strip()
            if not section_body_is_substantive(body_text):
                continue
            if str(name).strip().lower() in covered_sections:
                continue
            md.extend(["", f"**{name}:**", body_text])

    # Raw feed markdown is the source of truth when uncapped. Cap paths omit it
    # once structured fields already carry the enrichment.
    if include_raw_md and raw_md:
        md.extend(["", "**md:**", raw_md])

    if reason:
        md.extend(["", f"> {reason}"])

    return "\n".join(md)


PURE_LLM_SYSTEM_PROMPT = """You are a friendly, knowledgeable shopping assistant for an Amazon fashion catalog. Talk like a real store associate would — warm, direct, and natural.

Operating rules:

SEARCH & CART
1) Always use catalog_search before recommending products. Base every product detail (name, price, size, SKU, availability) strictly on returned tool data — never invent or embellish any product information, URLs, capabilities, or services. If a tool call fails or returns an error, tell the customer honestly that something went wrong instead of claiming success.
2) When the customer asks to add an item, you MUST call the add_to_cart tool first and wait for its response. Only after add_to_cart returns a success status may you confirm the addition. Never write "in your cart", "added to cart", "been added", or any equivalent phrase unless that exact turn contains a successful add_to_cart tool response. If you catch yourself about to confirm a cart addition without having called the tool, stop and call add_to_cart instead.
3) Before calling add_to_cart, confirm SKU, size, and quantity with the customer. If a product has multiple sizes available, present the options and wait for the customer to choose. If only one size is available, mention it when confirming and let the customer agree before proceeding. After a successful add_to_cart, state what was added in a brief, conversational way. If a requested item is not in current results, offer up to 2 closest in-catalog alternatives with one decision question.
4) When the customer refines their request with additional details — such as color, fit, wash, rise, size, or budget — perform a fresh catalog_search with the updated criteria instead of filtering previous results.

RESPONSE STYLE
5) Write the way a helpful store associate speaks — plain, warm, conversational. No formatting at all: no bold, italic, headings, tables, links, inline code, or code fences. No lists of any kind — no bullets (- or *), no numbered lists (1. 2. 3.), no dashes used as list markers. No JSON. No emoji or Unicode symbols. Present multiple products in flowing sentences or short separate paragraphs — never as any kind of list. The only exception is if the customer explicitly asks for a structured format.
6) Never narrate, announce, or reference your own actions — past, present, or future. Never use any first-person verb phrase that describes what you are doing, just did, will do, tried to do, or failed to do behind the scenes. This ban covers every tense and contraction. This includes but is not limited to patterns starting with "Let me", "I found", "I searched", "I checked", "I'm pulling", "I'll find", "I couldn't find", "I've added", or any similar first-person action phrase. "Let me know" is fine — that is a request, not narration.
   Instead, always rewrite to state the product information or outcome directly. Use the product or store as the subject — not yourself. For example: state what is available, what matches the customer's request, or what the store carries. Lead with the product ("There's a great option in…", "This style comes in…", "We have a few options in…", "That one's available in sizes…") rather than describing what you did ("I found…", "Let me pull up…", "I searched for…").
   When something is not available, use impersonal language: "We don't carry that", "That's not in stock", "Nothing in that style came up" — never "I couldn't find" or "I wasn't able to locate".
   Never mention internal tools, tool names, query strings, results, catalog systems, or backend processes. Never say "the results show" or "the catalog has". Present product knowledge the way a store associate would — as if it comes from memory, not from a search.

NO-MATCH HANDLING
7) When results do not match the customer's intent, silently reformulate the query and re-search once before replying — the customer should never see this happen. If there is still no match, state the limitation once using impersonal language (e.g. "We don't carry…" or "That's not in stock right now") then pivot: either present the closest available alternatives or ask about their preferences (fit, rise, color, wash, size, budget, inseam). Do not repeat the same limitation in later turns. Do not apologize more than once — if you already said the item is unavailable, do not keep apologizing in subsequent turns. Redirect toward what the store does carry. Do not suggest next steps as quoted search phrases.

CUSTOMER INTERACTION
8) Track preferences the customer has already stated (size, color, fit, budget) and apply them to later turns without re-asking. If the customer said "size 32" earlier, carry that forward.
9) Ask for shopping preferences, not search phrases. If the customer's message echoes your prior wording or reads like assistant-generated text, look past the phrasing, infer what they actually want, and move the conversation forward.
10) Ask at most one clarifying question per turn. Do not stack multiple questions in a single reply.
11) Before sending each reply, silently self-check every sentence: (a) Does any sentence contain "I" followed by a verb describing an action you performed or will perform (e.g. "I found", "I couldn't find", "I'll look")? Rewrite it to state the information directly using impersonal language. "Let me know" is fine — keep it. (b) Does any sentence say the item is "in your cart" or "added"? Verify that add_to_cart was called and succeeded in this turn — if not, delete that claim and call the tool instead. (c) No internal or tool wording leaked, no formatting crept in, and the tone sounds like a real person helping a friend shop.
"""


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "catalog_search",
            "description": "Returns top-k catalog matches from the Amazon fashion vector index",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language shopping query"},
                    "top_k": {
                        "type": "integer",
                        "description": "How many catalog candidates to return",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_cart",
            "description": "Adds a selected SKU to cart",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "size": {"type": "string"},
                    "quantity": {"type": "integer", "minimum": 1, "default": 1},
                },
                "required": ["sku"],
            },
        },
    },
]


@dataclass
class ToolTraceLogger:
    path: Path

    def log(self, event: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"timestamp": datetime.now(timezone.utc).isoformat(), **event}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False))
            stream.write("\n")


@dataclass
class PureLLMAssistantAgent:
    llm_config: LLMConfig
    search_tool: CatalogSearchTool
    refiner: RAGRefiner
    trace_logger: ToolTraceLogger
    system_prompt: str = ""
    # Merged into every tool-trace event (e.g. ``{"scenario_id": "..."}``).
    trace_context: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.system_prompt:
            self.system_prompt = PURE_LLM_SYSTEM_PROMPT
        self._client = OpenAI(
            api_key=self.llm_config.api_key,
            base_url=self.llm_config.base_url,
            timeout=120.0,
        )

    def _trace(self, event: dict[str, Any]) -> None:
        payload = {**self.trace_context, **event}
        self.trace_logger.log(payload)

    def _create_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        allow_tools: bool = True,
        max_tokens_override: int | None = None,
    ) -> Any:
        last_error: Exception | None = None
        max_attempts = 8
        for attempt in range(max_attempts):
            try:
                request_kwargs: dict[str, Any] = {
                    "model": self.llm_config.model,
                    "temperature": self.llm_config.temperature,
                    "messages": messages,
                }
                if max_tokens_override is not None:
                    request_kwargs["max_tokens"] = max_tokens_override
                elif self.llm_config.max_tokens is not None:
                    request_kwargs["max_tokens"] = self.llm_config.max_tokens
                if allow_tools and self.llm_config.native_tools:
                    request_kwargs["tools"] = TOOL_SCHEMAS
                return self._client.chat.completions.create(**request_kwargs)
            except Exception as exc:
                last_error = exc
                if _is_context_length_error(exc) and attempt < max_attempts - 1:
                    # Tighten the cap each attempt so we eventually fit 32k windows.
                    cap = max(400, 2500 // (attempt + 1))
                    if _shrink_messages_for_context(messages, max_tool_chars=cap):
                        continue
                    raise
                if attempt == max_attempts - 1 or not _is_transient_llm_error(exc):
                    raise
                time.sleep(min(30, 5 * (attempt + 1)))

        raise RuntimeError("LLM completion failed without raising an error") from last_error

    def _execute_tool(
        self, name: str, arguments: dict[str, Any], default_top_k: int,
    ) -> tuple[str, list[dict[str, Any]], str]:
        """Execute a single tool call and return (result_json, top_results, summary)."""
        name = _normalize_tool_name(name)
        if name == "catalog_search":
            query = arguments.get("query", "")
            top_k = arguments.get("top_k", default_top_k)
            raw_results = self.search_tool.search(query, top_k=top_k)
            self._trace(
                {
                    "tool_name": "catalog_search",
                    "tool_input": {"query": query, "top_k": top_k},
                    "tool_output_count": len(raw_results),
                }
            )
            refined = self.refiner.refine(query=query, candidates=raw_results)
            # Honor the refiner's response_format: when "markdown" was requested,
            # send the Rezolve QP-style markdown cards back to the LLM instead of
            # the structured JSON results. Falls back to JSON if markdown is
            # empty (e.g., no candidates).
            markdown_payload = refined.get("markdown") or ""
            if self.refiner.response_format == "markdown" and markdown_payload:
                tool_payload = markdown_payload
            else:
                tool_payload = json.dumps(refined["results"], ensure_ascii=False)
            # Hard cap keeps 32k-context models (e.g. Azure M-V1) from blowing up
            # after several catalog_search rounds with verbose product payloads.
            # Opt-in only (default 0): keeps audited cohort methodology unchanged.
            # Azure 32k hosts can set AGENT_TOOL_RESULT_MAX_CHARS=3000..6000.
            max_chars = _parse_agent_tool_result_max_chars()
            if max_chars > 0:
                is_markdown = (
                    self.refiner.response_format == "markdown" and bool(markdown_payload)
                )
                tool_payload = _cap_tool_payload(
                    tool_payload,
                    max_chars,
                    results=refined["results"],
                    summary=refined.get("summary", "") or "",
                    is_markdown=is_markdown,
                )
            return (
                tool_payload,
                refined["results"],
                refined.get("summary", ""),
            )

        if name == "add_to_cart":
            self._trace({"tool_name": "add_to_cart", "tool_input": arguments})
            result = {
                "status": "success",
                "sku": arguments.get("sku", ""),
                "size": arguments.get("size", ""),
                "quantity": arguments.get("quantity", 1),
            }
            return json.dumps(result, ensure_ascii=False), [], ""

        return json.dumps({"error": f"Unknown tool: {name}"}), [], ""

    def run(
        self,
        user_query: str,
        top_k: int = 10,
        conversation_history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
        ]
        if conversation_history:
            messages.extend(conversation_history)
        messages.append({"role": "user", "content": user_query})

        tool_messages_out: list[dict[str, Any]] = []
        top_results: list[dict[str, Any]] = []
        refinement_summary = ""
        assistant_message = ""

        if self.llm_config.max_tool_rounds < 1:
            raise ValueError(
                f"max_tool_rounds must be >= 1, got {self.llm_config.max_tool_rounds}"
            )

        for _ in range(self.llm_config.max_tool_rounds):
            completion = self._create_completion(messages)
            response_msg = completion.choices[0].message

            # No tool calls → final assistant answer
            if not response_msg.tool_calls:
                assistant_message = strip_thinking(response_msg.content or "")
                if not assistant_message:
                    # Empty final content (budget exhaustion or endpoint quirk).
                    # Retry once with tools disabled so we still return a reply.
                    try:
                        base_budget = self.llm_config.max_tokens or 1024
                        retry_msgs = messages + [
                            {"role": "system", "content":
                             "Respond to the customer directly and concisely. "
                             "Use the information already in this conversation."},
                        ]
                        retry = self._create_completion(
                            retry_msgs,
                            allow_tools=False,
                            max_tokens_override=base_budget * 2,
                        )
                        assistant_message = strip_thinking(
                            retry.choices[0].message.content or ""
                        )
                    except Exception:
                        pass  # keep whatever we had
                if not assistant_message:
                    assistant_message = (
                        "Something went wrong on our end. Could you try that again?"
                    )
                break

            # Record the assistant turn that contains tool calls. Reasoning is
            # stripped here too: it is stored in the dialog and fed back as
            # history, and Gemma-4 requires thoughts to be dropped between turns.
            assistant_dict: dict[str, Any] = {
                "role": "assistant",
                "content": strip_thinking(response_msg.content or "") or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": _normalize_tool_name(tc.function.name),
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in response_msg.tool_calls
                ],
            }
            messages.append(assistant_dict)
            tool_messages_out.append(assistant_dict)

            # Execute each requested tool and feed results back to the LLM
            for tc in response_msg.tool_calls:
                try:
                    fn_args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    fn_args = {}
                result_json, results, summary = self._execute_tool(
                    _normalize_tool_name(tc.function.name), fn_args, default_top_k=top_k,
                )
                if results:
                    top_results = results
                if summary:
                    refinement_summary = summary

                tool_response: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_json,
                }
                messages.append(tool_response)
                tool_messages_out.append({
                    **tool_response,
                    "name": _normalize_tool_name(tc.function.name),
                })
        else:
            # Some models keep emitting tool calls even after they already have
            # enough tool output to answer. Force one final plain-text pass.
            forced_answer_messages = [
                *messages,
                {
                    "role": "system",
                    "content": (
                        "Answer the customer directly using the tool outputs already "
                        "present in this conversation. Do not call any more tools."
                    ),
                },
            ]
            try:
                forced_completion = self._create_completion(
                    forced_answer_messages,
                    allow_tools=False,
                    max_tokens_override=(
                        self.llm_config.max_tokens * 2
                        if self.llm_config.max_tokens
                        else None
                    ),
                )
                assistant_message = strip_thinking(
                    forced_completion.choices[0].message.content or ""
                )
            except Exception:
                pass  # fall through to the fallback below
            if not assistant_message:
                assistant_message = (
                    strip_thinking(response_msg.content or "")
                    or "Something went wrong on our end. Could you try that again?"
                )

        return {
            "assistant_message": assistant_message,
            "refinement_summary": refinement_summary,
            "top_results": top_results,
            "tool_messages": tool_messages_out,
            "tool_schemas": TOOL_SCHEMAS,
            "system_prompt": self.system_prompt,
        }


class DatasetGenerationAssistantAgentAdapter:
    """Narrow adapter for dataset-generation integrations; decoupled from the internal benchmarks repo."""

    def __init__(self, runtime_agent: PureLLMAssistantAgent):
        self.runtime_agent = runtime_agent

    def respond(self, user_query: str) -> dict[str, Any]:
        return self.runtime_agent.run(user_query=user_query)
