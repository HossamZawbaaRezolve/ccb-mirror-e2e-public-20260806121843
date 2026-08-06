"""Tests for catalog schema, search tool, and agent tool-result formatting.

Covers the catalog → search → agent-payload path:

- `md`-field extraction / product mapping (jeans inline markers vs fashion
  ``##`` section headers)
- catalog search thread safety and metadata reranking
- AGENT_TOOL_RESULT_MAX_CHARS parsing and safe JSON / markdown truncation
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from llm537.agent_runtime import (
    _TOOL_OMITTED,
    PureLLMAssistantAgent,
    _cap_tool_payload,
    _compact_catalog_item,
    _parse_agent_tool_result_max_chars,
    _product_to_markdown,
    _shrink_messages_for_context,
    _truncated_tool_results_json,
)
from llm537.catalog_schema import (
    _to_product,
    categories_from_title,
    colors_from_title,
    extract_all_md_sections,
    extract_detail_attributes,
    extract_md_enrichment,
    extract_md_field,
    extract_md_section,
    gender_from_department,
    section_body_is_substantive,
    sizes_from_title,
)
from llm537.search_tool import CatalogSearchTool

# ---------------------------------------------------------------------------
# Fixtures / sample feeds
# ---------------------------------------------------------------------------

FASHION_MD = """# Volkswagen White Crying Bus T-Shirt (Medium)
**SKU:** B079J6WGYY
**store:** Volkswagen
**main_category:** AMAZON FASHION
**priceInfo:** price: 19.95, currency: USD

## Features
- 100% Cotton
- Pull On closure
- Machine Wash

## Description
This classic white, 100% preshrunk heavyweight cotton t-shirt is a walking tribute to the late Jerry Garcia.

## Details
- Is Discontinued By Manufacturer: No
- Department: mens
- Manufacturer: Volkswagen Driver Gear
- Material: Cotton
- Color: White
- Size: Medium
- Age Range (Description): Adult
- Style: Casual
"""

JEANS_MD = """# 'CDB's Boys Stretchy Skinny Jeans '
**SKU:** JN-CDB-1VLNWD6V
**Availability:** IN_STOCK
**brands:** Private Label
**categories:** apparel > bottoms > pants > jeans
**audience:** genders: male, ageGroups: adult
**colorInfo:** colors: Blue - Medium Wash
**materials:** cotton, elastane
**availableSizes:** W36/L32, W34/L34
**priceInfo:** :  price: 90.95, currency: USD

[View product](https://example.com/products/JN-CDB-1VLNWD6V)

## Attributes
**features:** Stretch fabric, five-pocket styling
**description:** Classic skinny fit jeans for boys.
"""

JEANS_MD_EMPTY_ATTRIBUTES = """# Empty Attrs Jeans
**SKU:** JN-EMPTY
**brands:** Private Label
**priceInfo:** price: 10.00, currency: USD

## Attributes
**features:**
**description:**
"""

FASHION_MD_NO_DESCRIPTION = """# Bullko Men's Dress Casual Genuine Leather Belt Classic Buckle Size:34-36in Blue
**SKU:** B00WW9OMWO
**main_category:** AMAZON FASHION
**priceInfo:** price: 19.99, currency: USD

## Features
- Buckle closure
- Genuine leather construction
"""


# ---------------------------------------------------------------------------
# catalog_schema
# ---------------------------------------------------------------------------


def test_extract_md_field_jeans_inline_marker() -> None:
    assert extract_md_field(JEANS_MD, "brands") == "Private Label"
    assert extract_md_field(JEANS_MD, "features") == "Stretch fabric, five-pocket styling"


def test_extract_md_field_does_not_leak_next_marker_when_value_empty() -> None:
    assert extract_md_field(JEANS_MD_EMPTY_ATTRIBUTES, "features") == ""
    assert extract_md_field(JEANS_MD_EMPTY_ATTRIBUTES, "description") == ""


def test_extract_md_section_fashion_header() -> None:
    assert "100% Cotton" in extract_md_section(FASHION_MD, "Features")
    assert "Jerry Garcia" in extract_md_section(FASHION_MD, "Description")
    assert "Department: mens" in extract_md_section(FASHION_MD, "Details")


def test_extract_md_section_missing_header_returns_empty() -> None:
    assert extract_md_section(JEANS_MD, "Details") == ""


def test_extract_md_enrichment_prefers_inline_marker_then_falls_back_to_section() -> None:
    assert extract_md_enrichment(JEANS_MD, "features", "Features") == "Stretch fabric, five-pocket styling"
    assert "100% Cotton" in extract_md_enrichment(FASHION_MD, "features", "Features")


def test_extract_detail_attributes_parses_key_values() -> None:
    attrs = extract_detail_attributes(FASHION_MD)
    assert attrs["Department"] == "mens"
    assert attrs["Material"] == "Cotton"
    assert attrs["Color"] == "White"
    assert attrs["Size"] == "Medium"


def test_extract_all_md_sections_preserves_every_header() -> None:
    sections = extract_all_md_sections(FASHION_MD)
    assert set(sections) == {"Features", "Description", "Details"}
    assert "100% Cotton" in sections["Features"]


def test_gender_from_department_handles_common_labels() -> None:
    assert gender_from_department("mens") == "male"
    assert gender_from_department("womens") == "female"
    assert gender_from_department("unisex-adult") == "unisex"
    assert gender_from_department("women") == "female"


def test_categories_from_title_extracts_gloves() -> None:
    assert categories_from_title(
        "Egowz High Visibility Nylon Latex Foam Coated Work Gloves(S, Red)"
    ) == ["Gloves"]
    assert categories_from_title("Women's Summer Casual Maxi Dress") == ["Dress"]
    assert categories_from_title("Classic Cotton T-Shirt Medium") == ["T-Shirt"]
    # "Short Sleeve" must never become category Shorts.
    assert categories_from_title(
        "The 1 for U 100% Cotton Short Sleeve Nightgown with Pockets"
    ) == []
    # Mid-title "Dress" adjective must not beat trailing product noun.
    assert categories_from_title(
        "Bullko Men's Dress Casual Genuine Leather Belt Classic Buckle Size:34-36in Blue"
    ) == ["Belt"]
    # Ambiguous mid-title Ring must not become a category fact.
    assert (
        categories_from_title(
            "Classic 18K Rose Gold Plated Ring with Champagne Diamond Fashion Pendant"
        )
        == []
    )
    # Trailing Dress is accepted.
    assert categories_from_title("Women's Cocktail Party Swing Dress") == ["Dress"]
    # Occasion language after "for" must not beat the real product noun.
    assert categories_from_title(
        "Men Genuine Leather Belts, Fashion & Classic Design for Dress and Casual (Size 38)"
    ) == ["Belt"]


def test_no_field_marker_leakage_or_invented_defaults() -> None:
    """Structured fields must stay empty or feed-grounded — never invented."""
    # Empty jeans attributes must not leak the next **marker:** into the value.
    assert extract_md_field(JEANS_MD_EMPTY_ATTRIBUTES, "features") == ""
    assert extract_md_field(JEANS_MD_EMPTY_ATTRIBUTES, "description") == ""

    # Rose/gold finish language mid-title is not garment color.
    assert colors_from_title(
        "Classic 18K Rose Gold Plated Ring with Champagne Diamond Fashion Pendant"
    ) == []

    # Parenthetical garment color is trusted.
    assert "red" in colors_from_title("Work Gloves(S, Red)")
    assert "silver" in colors_from_title(
        "whoinshop Women's Sleeveless Bodycon Glitter Club Party Midi Dress (S, Silver)"
    )
    # Jewelry finish parentheses / plated language must not leak metal as color.
    assert colors_from_title("Bow Tie Necklace (18 inch silver plated chain)") == []
    assert (
        colors_from_title(
            "Dndty 14K Gold Plated Bead Ball Bracelets (Gold-3 pcs Small Beads Bracelets)"
        )
        == []
    )
    # Trailing "Blue" remains a confident free-title color.
    assert "blue" in colors_from_title(
        "Bullko Men's Dress Casual Genuine Leather Belt Size:34-36in Blue"
    )

    product = _to_product(
        "B00WW9OMWO",
        {
            "title": "Bullko Men's Dress Casual Genuine Leather Belt Size:34-36in Blue",
            "url": "",
            "price": 19.99,
            "md": FASHION_MD_NO_DESCRIPTION,
        },
    )
    assert product.availability == ""
    assert product.brand != "Unknown"
    assert "AMAZON FASHION" not in product.categories
    assert product.description == ""
    # Manufacturer is not used as brand when store/title brand exists.
    assert product.brand == "Bullko"
    # Materials come from features text, not invented.
    assert product.materials == ["leather"]


def test_sizes_from_title_avoids_mid_title_large_false_positive() -> None:
    assert sizes_from_title("Large Carry-On Travel Bag Black") == []
    assert sizes_from_title("Result Core Men's Soft Shell II Gilet Red 3XL") == ["3XL"]
    assert sizes_from_title("Belt Size:34-36in Blue") == ["34-36in"]
    assert sizes_from_title("Sweater (Grayish Violet Small)") == ["Small"]
    assert sizes_from_title("Women Floral Tank Top with Lace Trim XX-Large Pink") == ["XXL"]
    assert sizes_from_title("Mens 4X-Large Tall Long Sleeve Shirt") == ["4XL"]
    assert sizes_from_title("Cocktail Party Swing Dress D19017-XXL White") == ["XXL"]
    assert sizes_from_title("Men's RTFM t-shirt Large Slate") == ["Large"]
    assert sizes_from_title("Skinny Fit Cropped Denim Jean Pants Blue M (US 10)") == ["M"]
    assert sizes_from_title("Cargo Pants, Midnight Blue, 44W x 30L") == ["44W X 30L"]


def test_to_product_fashion_populates_structured_and_section_fields() -> None:
    product = _to_product(
        "B079J6WGYY",
        {
            "title": "Volkswagen White Crying Bus T-Shirt (Medium)",
            "url": "",
            "price": 19.95,
            "md": FASHION_MD,
            "variant_count": 3,
        },
    )
    assert product.brand == "Volkswagen"
    assert "100% Cotton" in product.features
    assert "Jerry Garcia" in product.description  # explicit ## Description wins
    assert "Department: mens" in product.details
    assert product.gender == "male"
    assert product.age_group == "adult"  # from Age Range (Description): Adult
    assert "cotton" in [m.lower() for m in product.materials]
    assert "white" in [c.lower() for c in product.colors]
    assert "Medium" in product.available_sizes
    assert product.main_category == "AMAZON FASHION"
    assert "AMAZON FASHION" not in product.categories  # marketplace label ≠ taxonomy
    assert product.categories == ["Casual"]  # Style facet only
    assert product.availability == ""  # fashion feed has no Availability marker
    assert product.currency == "USD"
    assert product.attributes["Department"] == "mens"
    assert product.md == FASHION_MD
    assert product.variant_count == 3


def test_to_product_fashion_leaves_description_empty_when_section_missing() -> None:
    title = "Bullko Men's Dress Casual Genuine Leather Belt Classic Buckle Size:34-36in Blue"
    product = _to_product(
        "B00WW9OMWO",
        {"title": title, "url": "", "price": 19.99, "md": FASHION_MD_NO_DESCRIPTION},
    )
    assert product.brand == "Bullko"
    assert product.gender == "male"
    assert product.age_group == ""  # no Age Range / audience cue — do not invent adult
    assert product.availability == ""
    assert "blue" in [c.lower() for c in product.colors]
    assert "leather" in [m.lower() for m in product.materials]
    assert product.available_sizes == ["34-36in"]
    assert "Buckle closure" in product.features
    # No ## Description in feed — stay empty rather than synthesizing one.
    assert product.description == ""
    assert product.main_category == "AMAZON FASHION"
    assert product.categories == ["Belt"]


def test_to_product_jeans_still_works_unchanged() -> None:
    product = _to_product("JN-CDB-1VLNWD6V", {"title": "Jeans", "url": "", "price": 90.95, "md": JEANS_MD})
    assert product.brand == "Private Label"
    assert product.features == "Stretch fabric, five-pocket styling"
    assert product.description == "Classic skinny fit jeans for boys."
    assert product.gender == "male"
    assert product.age_group == "adult"
    assert product.materials == ["cotton", "elastane"]
    assert product.availability == "IN_STOCK"
    assert product.currency == "USD"
    assert product.details == ""
    assert product.attributes == {}
    assert product.md == JEANS_MD


def test_to_product_search_payload_preserves_all_useful_fields() -> None:
    product = _to_product(
        "B079J6WGYY",
        {"title": "T-Shirt", "url": "", "price": 19.95, "md": FASHION_MD, "variant_count": 2},
    )
    payload = product.search_payload()
    for key in (
        "details",
        "attributes",
        "sections",
        "md",
        "main_category",
        "features",
        "description",
        "variant_count",
    ):
        assert key in payload
    assert payload["md"] == FASHION_MD
    assert payload["attributes"]["Material"] == "Cotton"
    assert payload["sections"]["Description"]
    assert payload["variant_count"] == 2
    assert payload["description"]


def test_retrieval_text_dedupes_covered_sections_and_raw_md() -> None:
    fashion = _to_product(
        "B079J6WGYY",
        {"title": "T-Shirt", "url": "", "price": 19.95, "md": FASHION_MD},
    )
    fashion_text = fashion.retrieval_text()
    assert "features:" in fashion_text
    assert "100% Cotton" in fashion_text
    assert fashion_text.lower().count("jerry garcia") == 1
    assert "md:" not in fashion_text
    # Covered ## Features / ## Description / ## Details are not re-appended.
    assert "\nFeatures:" not in fashion_text
    assert "\nDescription:" not in fashion_text

    jeans = _to_product(
        "JN-CDB-1VLNWD6V",
        {
            "title": "CDB's Boys Stretchy Skinny Jeans",
            "url": "",
            "price": 90.95,
            "md": JEANS_MD,
        },
    )
    jeans_text = jeans.retrieval_text()
    assert "Stretch fabric" in jeans_text
    assert jeans_text.lower().count("stretch fabric") == 1
    assert "Attributes:" not in jeans_text
    assert "md:" not in jeans_text


def test_metadata_search_text_dedupes_jeans_attributes() -> None:
    from llm537.search_tool import metadata_search_text

    product = _to_product(
        "JN-CDB-1VLNWD6V",
        {
            "title": "CDB's Boys Stretchy Skinny Jeans",
            "url": "",
            "price": 90.95,
            "md": JEANS_MD,
        },
    )
    text = metadata_search_text(product.search_payload()).lower()
    assert text.count("stretch fabric") == 1
    assert "classic skinny fit" in text
    assert text.count("classic skinny fit jeans for boys.") == 1


def test_section_body_is_substantive_skips_empty_field_markers() -> None:
    assert not section_body_is_substantive("")
    assert not section_body_is_substantive("**features:** **description:**")
    assert not section_body_is_substantive("**features:**\n**description:**")
    assert section_body_is_substantive("**features:** Stretch fabric")
    assert section_body_is_substantive("Machine wash cold")


def test_retrieval_text_skips_empty_attributes_without_raw_md_dup() -> None:
    product = _to_product(
        "JN-EMPTY",
        {
            "title": "Empty Attrs Jeans",
            "url": "",
            "price": 10.0,
            "md": JEANS_MD_EMPTY_ATTRIBUTES,
        },
    )
    text = product.retrieval_text()
    assert "Attributes:" not in text
    assert "md:" not in text
    assert "Private Label" in text

    from llm537.search_tool import metadata_search_text

    ranked = metadata_search_text(product.search_payload())
    assert "**features:**" not in ranked
    assert "Private Label" in ranked


def test_product_to_markdown_skips_empty_attributes_stub() -> None:
    card = _product_to_markdown(
        {
            "sku": "JN-EMPTY",
            "title": "Empty Attrs Jeans",
            "features": "",
            "description": "",
            "sections": {"Attributes": "**features:** **description:**"},
            "md": JEANS_MD_EMPTY_ATTRIBUTES,
        },
        include_raw_md=False,
    )
    assert "**Attributes:**" not in card
    assert "**SKU:** JN-EMPTY" in card


# ---------------------------------------------------------------------------
# search_tool
# ---------------------------------------------------------------------------


class _FakeEmbeddings:
    """Simulates txtai SQLite re-entrancy failure without a real index."""

    def __init__(self) -> None:
        self._active = False
        self._guard = threading.Lock()

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        with self._guard:
            if self._active:
                raise RuntimeError("Recursive use of cursors not allowed")
            self._active = True
        try:
            time.sleep(0.02)
            return [("sku-1", 0.9)]
        finally:
            with self._guard:
                self._active = False


def test_catalog_search_serializes_concurrent_calls(tmp_path) -> None:
    tool = CatalogSearchTool(
        embeddings=_FakeEmbeddings(),  # type: ignore[arg-type]
        metadata_by_sku={"sku-1": {"sku": "sku-1", "title": "Test"}},
        index_lock_path=tmp_path / "search.lock",
    )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(tool.search, f"query-{i}", 5) for i in range(12)]
        results = [f.result() for f in futures]

    assert len(results) == 12
    assert all(r[0]["sku"] == "sku-1" for r in results)


def test_interprocess_search_lock_blocks_second_holder(tmp_path) -> None:
    from llm537.search_tool import _interprocess_search_lock

    lock_path = tmp_path / "proc.lock"
    held = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with _interprocess_search_lock(lock_path, timeout_s=5.0):
            held.set()
            release.wait(timeout=5.0)

    t = threading.Thread(target=holder)
    t.start()
    assert held.wait(timeout=2.0)
    try:
        with pytest.raises(TimeoutError):
            with _interprocess_search_lock(lock_path, timeout_s=0.3):
                pass
    finally:
        release.set()
        t.join(timeout=2.0)


def test_pid_liveness_detects_current_and_missing_process() -> None:
    from llm537.search_tool import _pid_is_alive

    assert _pid_is_alive(os.getpid()) is True
    assert _pid_is_alive(4_000_000_000) is False


class _OrderedEmbeddings:
    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        # Vector order prefers sku-weak; metadata md should promote sku-strong.
        return [("sku-weak", 0.91), ("sku-strong", 0.90)][:top_k]


def test_catalog_search_reranks_with_metadata_enrichment(tmp_path) -> None:
    tool = CatalogSearchTool(
        embeddings=_OrderedEmbeddings(),  # type: ignore[arg-type]
        metadata_by_sku={
            "sku-weak": {
                "sku": "sku-weak",
                "title": "Generic Shirt",
                "features": "",
                "md": "# Generic Shirt",
            },
            "sku-strong": {
                "sku": "sku-strong",
                "title": "Trail Jacket",
                "features": "waterproof shell",
                "md": "## Features\n- waterproof hiking shell",
            },
        },
        index_lock_path=tmp_path / "search.lock",
    )
    results = tool.search("waterproof hiking jacket", top_k=2)
    assert results[0]["sku"] == "sku-strong"
    assert "waterproof" in results[0]["features"]


# ---------------------------------------------------------------------------
# agent_runtime tool-result capping
# ---------------------------------------------------------------------------


def test_parse_invalid_env_returns_zero() -> None:
    assert _parse_agent_tool_result_max_chars("abc") == 0
    assert _parse_agent_tool_result_max_chars("-5") == 0


def test_truncate_json_keeps_all_products_or_returns_none() -> None:
    results = [
        {"sku": "A", "title": "Alpha", "description": "short"},
        {"sku": "B", "title": "Beta", "features": "Stretch fabric"},
    ]
    out = _truncated_tool_results_json(results, 20_000, summary="Best match")
    assert out is not None
    parsed = json.loads(out)
    assert parsed["truncated"] is True
    assert parsed["omitted"] == 0
    assert {item["sku"] for item in parsed["results"]} == {"A", "B"}
    assert parsed["results"][1]["features"] == "Stretch fabric"


def test_truncate_json_drops_raw_md_when_budget_requires() -> None:
    long_md = "## Features\n- 100% Cotton\n\n## Description\n" + ("word " * 400)
    results = [
        {
            "sku": "A",
            "title": "Alpha Tee",
            "features": "100% Cotton; Pull On closure",
            "description": "A short description.",
            "details": "Department: mens",
            "attributes": {"Department": "mens"},
            "sections": {"Features": "100% Cotton", "Care": "Machine wash cold"},
            "md": long_md,
        }
    ]
    out = _truncated_tool_results_json(results, 900, summary="top hit")
    assert out is not None
    assert len(out) <= 900
    parsed = json.loads(out)
    assert parsed["truncated"] is True
    hit = parsed["results"][0]
    assert hit["sku"] == "A"
    assert hit["features"] == "100% Cotton; Pull On closure"
    assert "md" not in hit


def test_truncate_json_returns_slim_envelope_when_budget_is_tiny() -> None:
    results = [{"sku": "A", "title": "Alpha", "description": "x" * 8000}]
    out = _truncated_tool_results_json(results, 400, summary="Best match")
    assert out is not None
    assert len(out) <= 400
    parsed = json.loads(out)
    assert parsed["truncated"] is True
    assert parsed["results_count"] == 1
    if parsed["results"]:
        assert "md" not in parsed["results"][0]
        assert parsed["results"][0]["sku"] == "A"


def test_cap_tool_payload_shrinks_instead_of_keeping_original() -> None:
    results = [{"sku": "A", "description": "z" * 5000, "md": "raw " * 2000}]
    full = json.dumps(results, ensure_ascii=False)
    out = _cap_tool_payload(full, 250, results=results, summary="s", is_markdown=False)
    assert out != full
    assert len(out) <= 250
    parsed = json.loads(out)
    assert parsed["truncated"] is True
    assert parsed["results_count"] == 1


def test_cap_tool_payload_recovers_results_when_none() -> None:
    results = [{"sku": "A", "description": "z" * 5000, "md": "raw " * 2000}]
    full = json.dumps(results, ensure_ascii=False)
    out = _cap_tool_payload(full, 250, results=None, summary="s", is_markdown=False)
    assert out != full
    assert len(out) <= 250
    parsed = json.loads(out)
    assert parsed["truncated"] is True
    assert parsed["results_count"] == 1

    # Non-JSON / non-recoverable payloads omit instead of returning uncapped text.
    raw = "not-json " + ("x" * 500)
    omitted = _cap_tool_payload(raw, 80, results=None, is_markdown=False)
    assert omitted != raw
    assert len(omitted) <= 80
    assert "omitted" in omitted.lower() or omitted == _TOOL_OMITTED


def test_cap_tool_payload_markdown_rebuilds_without_mid_slice() -> None:
    results = [
        {
            "sku": f"SKU-{i}",
            "title": f"Item {i}",
            "features": "cotton blend stretch denim",
            "description": "A comfortable everyday jean. " * 40,
            "md": "# Item\n" + ("para " * 200),
        }
        for i in range(3)
    ]
    cards = "\n\n---\n\n".join(_product_to_markdown(item) for item in results)
    out = _cap_tool_payload(cards, 800, results=results, is_markdown=True)
    assert out != cards
    assert len(out) <= 800
    assert "**md:**" not in out
    assert "### Item" in out
    # Whole cards only — no mid-card ellipsis marker from byte slicing.
    assert "\n...[truncated for context window]..." not in out


def test_truncate_json_keeps_full_enrichment_when_budget_allows() -> None:
    long_md = "## Features\n- 100% Cotton\n\n## Description\n" + ("word " * 200)
    results = [
        {
            "sku": "A",
            "title": "Alpha Tee",
            "features": "100% Cotton; Pull On closure; Machine Wash",
            "details": "Department: mens",
            "md": long_md,
            "description": "A short description.",
            "attributes": {"Department": "mens", "Material": "Cotton"},
            "sections": {"Features": "100% Cotton"},
        }
    ]
    out = _truncated_tool_results_json(results, 20_000, summary="top hit")
    assert out is not None
    parsed = json.loads(out)
    assert parsed["truncated"] is True
    assert parsed["results"]
    hit = parsed["results"][0]
    assert hit["features"] == "100% Cotton; Pull On closure; Machine Wash"
    assert hit["details"] == "Department: mens"
    assert hit["md"] == long_md
    assert hit["attributes"]["Material"] == "Cotton"
    assert hit["sections"]["Features"] == "100% Cotton"


def test_compact_catalog_item_preserves_full_enrichment_fields() -> None:
    long_md = "## Features\n- 100% Cotton\n\n## Description\n" + ("detail " * 150)
    item = {
        "sku": "B079J6WGYY",
        "title": "Volkswagen White Crying Bus T-Shirt",
        "price": 19.95,
        "brand": "Volkswagen",
        "score": 0.9,
        "colors": ["white", "black", "navy", "red", "green", "blue"],
        "available_sizes": ["XS", "S", "M", "L", "XL", "XXL", "3XL", "4XL", "5XL"],
        "materials": ["cotton"],
        "features": "100% Cotton; Pull On closure",
        "description": "Jerry Garcia tribute tee.",
        "details": "- Department: mens",
        "attributes": {"Department": "mens", "Material": "Cotton"},
        "sections": {"Features": "100% Cotton"},
        "md": long_md,
    }
    compact = _compact_catalog_item(item)
    assert compact["features"] == "100% Cotton; Pull On closure"
    assert compact["description"] == "Jerry Garcia tribute tee."
    assert compact["details"] == "- Department: mens"
    assert compact["attributes"] == {"Department": "mens", "Material": "Cotton"}
    assert compact["sections"] == {"Features": "100% Cotton"}
    assert compact["md"] == long_md
    assert compact["colors"] == item["colors"]
    assert compact["available_sizes"] == item["available_sizes"]
    assert compact["materials"] == ["cotton"]

    slim = _compact_catalog_item(item, tier="no_raw")
    assert "md" not in slim
    assert "sections" not in slim  # Features covered by structured field
    assert slim["features"] == "100% Cotton; Pull On closure"


def test_product_to_markdown_preserves_features_details_and_raw_md() -> None:
    product = {
        "sku": "B079J6WGYY",
        "title": "Volkswagen White Crying Bus T-Shirt (Medium)",
        "price": 19.95,
        "currency": "USD",
        "brand": "Volkswagen",
        "features": "100% Cotton; Pull On closure",
        "description": "Jerry Garcia tribute tee.",
        "details": "- Department: mens",
        "attributes": {"Department": "mens"},
        "sections": {
            "Features": "100% Cotton; Pull On closure",
            "Description": "Jerry Garcia tribute tee.",
            "Details": "- Department: mens",
            "Care": "Machine wash cold",
        },
        "md": "# Volkswagen Tee\n## Care\nMachine wash cold",
        "variant_count": 3,
    }
    card = _product_to_markdown(product)
    assert "**Features:** 100% Cotton; Pull On closure" in card
    assert "**Description:**" in card
    assert "Jerry Garcia tribute tee." in card
    assert "**Details:**" in card
    assert "Department: mens" in card
    assert "**Care:**" in card
    assert "Machine wash cold" in card
    assert "**md:**" in card
    assert "# Volkswagen Tee" in card
    assert "**Variants:** 3" in card

    slim = _product_to_markdown(product, include_raw_md=False)
    assert "**md:**" not in slim
    assert "**Features:** 100% Cotton; Pull On closure" in slim
    assert "**Care:**" in slim


def test_shrink_messages_omits_old_tools_before_touching_newest() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "tool", "content": json.dumps([{"sku": "OLD", "md": "old " * 1000}])},
        {"role": "tool", "content": json.dumps([{"sku": "MID", "md": "mid " * 1000}])},
        {
            "role": "tool",
            "content": json.dumps(
                [{"sku": "NEW", "features": "100% Cotton", "md": "## Features\n- 100% Cotton"}]
            ),
        },
        {"role": "user", "content": "which one?"},
    ]
    assert _shrink_messages_for_context(messages, max_tool_chars=200) is True
    assert messages[2]["content"] == _TOOL_OMITTED
    assert "100% Cotton" in messages[4]["content"] or messages[4]["content"] == _TOOL_OMITTED


def test_shrink_messages_never_mid_cuts_json_tool_payload() -> None:
    huge = [{"sku": "A", "description": "z" * 5000, "features": "leather belt"}]
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "content": json.dumps(huge)},
        {"role": "user", "content": "q"},
    ]
    _shrink_messages_for_context(messages, max_tool_chars=300)
    content = messages[1]["content"]
    assert "\n...[truncated for context window]..." not in content
    # Either safely compacted (possibly slimmer tier) or omitted wholesale.
    if content != _TOOL_OMITTED:
        parsed = json.loads(content)
        assert parsed["truncated"] is True
        assert len(content) <= 300
        if parsed["results"]:
            assert parsed["results"][0]["sku"] == "A"
            # Never keep the full multi-KB description under a tiny budget.
            desc = parsed["results"][0].get("description", "")
            assert len(desc) < 5000


def _reply(content: str, tool_calls=None) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_tool_call_turn_stores_reasoning_free_content() -> None:
    """Gemma-4 channel reasoning must not survive into the stored dialog."""
    agent = object.__new__(PureLLMAssistantAgent)
    agent.llm_config = SimpleNamespace(max_tool_rounds=3)
    agent.system_prompt = "sys"

    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="catalog_search", arguments='{"query": "jeans"}'),
    )
    replies = [
        _reply(
            "<|channel>thought\nI should search the catalog.\n<channel|>Let me look.",
            tool_calls=[tool_call],
        ),
        _reply("<|channel>thought\n<channel|>Here are the jeans."),
    ]
    agent._create_completion = lambda *a, **k: replies.pop(0)
    agent._execute_tool = lambda *a, **k: ("[]", [], "")

    out = agent.run("find jeans")

    assert out["assistant_message"] == "Here are the jeans."
    stored = [m for m in out["tool_messages"] if m["role"] == "assistant"]
    assert stored[0]["content"] == "Let me look."


def test_tool_call_turn_with_only_reasoning_stores_null_content() -> None:
    """Reasoning-only preamble collapses to null, matching the existing shape."""
    agent = object.__new__(PureLLMAssistantAgent)
    agent.llm_config = SimpleNamespace(max_tool_rounds=3)
    agent.system_prompt = "sys"

    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="catalog_search", arguments="{}"),
    )
    replies = [
        _reply("<|channel>thought\nsearching now", tool_calls=[tool_call]),
        _reply("Found them."),
    ]
    agent._create_completion = lambda *a, **k: replies.pop(0)
    agent._execute_tool = lambda *a, **k: ("[]", [], "")

    out = agent.run("find jeans")

    stored = [m for m in out["tool_messages"] if m["role"] == "assistant"]
    assert stored[0]["content"] is None


def test_rag_refine_strips_channel_reasoning_before_json_parse(monkeypatch) -> None:
    """Gemma-style channel thoughts must not make the JSON path fall to heuristic."""
    from llm537.config import LLMConfig
    from llm537.rag_refinement import RAGRefiner

    payload = (
        "<|channel>thought\nrank by fit\n<channel|>"
        '{"summary": "best jeans", "ranked_skus": ["SKU-1"], '
        '"reasons_by_sku": {"SKU-1": "match"}}'
    )
    message = SimpleNamespace(content=payload)
    completion = SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class _Client:
        def __init__(self, *a, **k):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kw: completion)
            )

    monkeypatch.setattr("llm537.rag_refinement.OpenAI", _Client)
    refiner = RAGRefiner(
        llm_config=LLMConfig(
            model="m", base_url="http://x", api_key="k", temperature=0.0
        )
    )
    out = refiner._llm_refine(
        "slim jeans",
        [{"sku": "SKU-1", "score": 0.9, "title": "Slim Jeans"}],
    )
    assert out["summary"] == "best jeans"
    assert out["ranked_skus"] == ["SKU-1"]
    assert out["reasons_by_sku"]["SKU-1"] == "match"
