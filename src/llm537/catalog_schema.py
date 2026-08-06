from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


FIELD_PATTERN = r"\*\*{field}:\*\*[ \t]*(.*?)(?=\n[ \t]*\*\*[^*\n]+:\*\*|\Z)"

# Fashion-feed `md` puts multi-paragraph content under markdown section headers
# (``## Features``, ``## Description``, ``## Details``) instead of the
# single-line ``**field:**`` markers the jeans feed uses. A section runs until
# the next ``## `` header or end of text.
SECTION_PATTERN = r"^##[ \t]*{header}[ \t]*\n(.*?)(?=\n##[ \t]|\Z)"
SECTION_HEADER_PATTERN = re.compile(r"^##[ \t]*(.+?)[ \t]*$", re.MULTILINE)
DETAIL_ATTR_PATTERN = re.compile(r"^-\s*([^:\n]+):\s*(.+?)\s*$", re.MULTILINE)
# Jeans ``## Attributes`` bodies sometimes contain only empty ``**field:**``
# markers (``**features:** **description:**``) with no values.
_EMPTY_BOLD_FIELD_MARKER = re.compile(r"\*\*[^*\n]+:\*\*")

TITLE_AUDIENCE_PATTERN = re.compile(
    r"\b(women'?s|womens|women|men'?s|mens|men|boys?'?s?|girls?'?s?|unisex|male|female)\b",
    re.IGNORECASE,
)
TITLE_BRAND_BEFORE_AUDIENCE = re.compile(
    r"^(?P<brand>.+?)\s+(?:women'?s|womens|women|men'?s|mens|men|boys?'?s?|girls?'?s?|unisex)\b",
    re.IGNORECASE,
)
COLOR_TOKEN_PATTERN = re.compile(
    r"\b(black|white|red|blue|green|yellow|pink|purple|orange|brown|grey|gray|"
    r"navy|beige|khaki|ivory|cream|gold|silver|maroon|teal|olive|coral|burgundy|"
    r"tan|charcoal|rose|mint|lavender|turquoise|magenta|cyan|violet|indigo|peach|"
    r"salmon|wine|champagne|nude|multi|multicolor|camo|camouflage|"
    r"grayish\s+violet|navy\s+blue|light\s+blue|dark\s+blue|light\s+pink|"
    r"hot\s+pink|off\s+white|heather\s+gray|heather\s+grey)\b",
    re.IGNORECASE,
)
# These color words often appear in brand/finish names ("Rose Gold Plated",
# "GoldCut") rather than as the garment color. Allow them from structured
# Color attrs / parentheses only — not from a free title scan.
_AMBIGUOUS_TITLE_COLORS = frozenset(
    {
        "gold",
        "silver",
        "rose",
        "wine",
        "cream",
        "nude",
        "champagne",
        "ivory",
        "tan",
        "coral",
        "mint",
        "lavender",
        "multi",
        "multicolor",
    }
)
SIZE_EXPLICIT_PATTERN = re.compile(
    r"\b(XXS|XS|XXL|XXXL|2XL|3XL|4XL|XL|One Size|Small|Medium|Large)\b",
    re.IGNORECASE,
)
SIZE_SPELLED_XL_PATTERN = re.compile(
    r"\b((?:\d+)?X{1,3}-?Large|X-Large)\b",
    re.IGNORECASE,
)
SIZE_PREFIX_PATTERN = re.compile(r"Size[:\s]*([0-9A-Za-z\/.-]+)", re.IGNORECASE)
SIZE_IN_PARENS_PATTERN = re.compile(
    r"\(([^)]*\b(?:XXS|XS|S|M|L|XL|XXL|XXXL|2XL|3XL|4XL|Small|Medium|Large|One Size)\b[^)]*)\)",
    re.IGNORECASE,
)
SIZE_TRAILING_PATTERN = re.compile(
    r"\b(XXS|XS|XXL|XXXL|2XL|3XL|4XL|XL|One Size|Small|Medium|Large|S|M|L)\s*$",
    re.IGNORECASE,
)
SIZE_DASH_PATTERN = re.compile(
    r"[-/](XXS|XS|S|M|L|XL|XXL|XXXL|2XL|3XL|4XL)\b",
    re.IGNORECASE,
)
SIZE_BEFORE_COLOR_PATTERN = re.compile(
    r"\b(XXS|XS|XXL|XXXL|2XL|3XL|4XL|XL|One Size|Small|Medium|Large)\s+"
    r"(?=(?:black|white|red|blue|green|yellow|pink|purple|orange|brown|grey|gray|"
    r"navy|beige|khaki|ivory|cream|gold|silver|maroon|teal|olive|coral|burgundy|"
    r"tan|charcoal|rose|mint|lavender|slate|burgundy)\b)",
    re.IGNORECASE,
)
SIZE_US_LETTER_PATTERN = re.compile(
    r"\b(XXS|XS|S|M|L|XL|XXL|XXXL|2XL|3XL|4XL)\s*\(\s*US\s*\d+",
    re.IGNORECASE,
)
SIZE_WAIST_LENGTH_PATTERN = re.compile(r"\b(\d{2}W\s*x\s*\d{2}L)\b", re.IGNORECASE)
MATERIAL_PATTERN = re.compile(
    r"(?i)(\d+%\s+)?"
    r"(cotton|polyester|wool|silk|nylon|elastane|spandex|leather|linen|rayon|"
    r"viscose|acrylic|fleece|denim|modal|tencel|cashmere|suede|canvas|mesh|"
    r"polyurethane|pvc|rubber|neoprene|satin|chiffon|velvet|jersey|microfleece|"
    r"other fibers)"
)
AGE_FROM_TEXT_PATTERN = re.compile(
    r"\b(adults?|teens?|kids?|children|youth|juniors?|infants?|babys?|toddlers?|"
    r"boys?'?s?|girls?'?s?)\b",
    re.IGNORECASE,
)

# Detail keys that are useful category facets for fashion products.
_CATEGORY_ATTR_KEYS = (
    "Style",
    "Occasion",
    "Sport",
    "Sport Type",
    "Shirt form type",
    "Pattern",
)

# Fashion feed has no jeans-style ``**categories:**`` path. Product type often
# appears as a noun in the title (e.g. "Work Gloves", "Maxi Dress"). Longer /
# more specific patterns are listed first so "t-shirt" wins over "shirt".
_PRODUCT_TYPE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{pattern}\b", re.IGNORECASE), canonical)
    for pattern, canonical in (
        (r"t-?shirts?", "T-Shirt"),
        (r"sweatshirts?", "Sweatshirt"),
        (r"hoodies?", "Hoodie"),
        (r"cardigans?", "Cardigan"),
        (r"sweaters?", "Sweater"),
        (r"blouses?", "Blouse"),
        (r"polos?", "Polo"),
        (r"camisoles?", "Camisole"),
        (r"tunics?", "Tunic"),
        (r"tank\s+tops?", "Tank Top"),
        (r"tanks?", "Tank"),
        (r"tees?", "Tee"),
        (r"shirts?", "Shirt"),
        (r"dresses|dress", "Dress"),
        (r"skirts?", "Skirt"),
        (r"jeans?", "Jeans"),
        (r"leggings?", "Leggings"),
        (r"trousers?", "Trousers"),
        (r"chinos?", "Chinos"),
        (r"shorts", "Shorts"),  # require trailing s — do not match "Short Sleeve"
        (r"pants?", "Pants"),
        (r"jumpsuits?", "Jumpsuit"),
        (r"rompers?", "Romper"),
        (r"overalls?", "Overalls"),
        (r"blazers?", "Blazer"),
        (r"jackets?", "Jacket"),
        (r"pea\s*coats?", "Peacoat"),
        (r"trench(?:es|\s*coats?)?", "Trench Coat"),
        (r"parkas?", "Parka"),
        (r"raincoats?", "Raincoat"),
        (r"windbreakers?", "Windbreaker"),
        (r"coats?", "Coat"),
        (r"gilets?", "Gilet"),
        (r"vests?", "Vest"),
        (r"suits?", "Suit"),
        (r"swimsuits?", "Swimsuit"),
        (r"bikinis?", "Bikini"),
        (r"lingerie", "Lingerie"),
        (r"bras?", "Bra"),
        (r"underwear", "Underwear"),
        (r"pajamas|pyjamas", "Pajamas"),
        (r"robes?", "Robe"),
        (r"kimonos?", "Kimono"),
        (r"gloves?", "Gloves"),
        (r"mittens?", "Mittens"),
        (r"socks?", "Socks"),
        (r"belts?", "Belt"),
        (r"scar(?:f|ves)", "Scarf"),
        (r"shawls?", "Shawl"),
        (r"ponchos?", "Poncho"),
        (r"headbands?", "Headband"),
        (r"beanies?", "Beanie"),
        (r"hats?", "Hat"),
        (r"caps?", "Cap"),
        (r"sunglasses?", "Sunglasses"),
        (r"sneakers?", "Sneakers"),
        (r"sandals?", "Sandals"),
        (r"slippers?", "Slippers"),
        (r"boots?", "Boots"),
        (r"heels?", "Heels"),
        (r"loafers?", "Loafers"),
        (r"flats?", "Flats"),
        (r"shoes?", "Shoes"),
        (r"backpacks?", "Backpack"),
        (r"wallets?", "Wallet"),
        (r"purses?", "Purse"),
        (r"bags?", "Bag"),
        (r"necklaces?", "Necklace"),
        (r"earrings?", "Earrings"),
        (r"rings?", "Ring"),
        (r"watches|watch", "Watch"),
        (r"ties?", "Tie"),
        (r"tops?", "Top"),
    )
)

# Short/ambiguous product nouns that also appear mid-title as adjectives or
# brand tokens. Only accept them when the match sits near the end of the title.
_AMBIGUOUS_PRODUCT_TYPES = frozenset(
    {
        "Top",
        "Tee",
        "Tie",
        "Cap",
        "Ring",
        "Bag",
        "Suit",
        "Tank",
        "Flats",
        "Heels",
        "Watch",
        "Bra",
        # Often an adjective ("Dress Casual", "Dress Shirt") mid-title.
        "Dress",
        "Shirt",
        "Pants",
    }
)
_AMBIGUOUS_TYPE_TAIL_CHARS = 28
# Product-type hits after these prepositions are usually occasion/use language
# ("Belts for Dress and Casual"), not the SKU's product noun.
_PRODUCT_TYPE_SKIP_PREFIX = re.compile(
    r"(?i)\b(?:for|and|or|with|to|from|as)\s+$"
)


def section_body_is_substantive(text: str) -> bool:
    """Return True when a section body has content beyond empty field markers.

    Empty jeans ``## Attributes`` stubs like ``**features:** **description:**``
    are treated as non-substantive so they do not block raw-``md`` fallback
    logic or pollute retrieval / ranking text.
    """
    if not text or not str(text).strip():
        return False
    without_markers = _EMPTY_BOLD_FIELD_MARKER.sub(" ", str(text))
    # Drop leftover punctuation / whitespace; any alphanumeric residue counts.
    residue = re.sub(r"[^\w]+", "", without_markers, flags=re.UNICODE)
    return bool(residue)


def extract_md_field(md_text: str, field_name: str) -> str:
    """Extract a jeans-style ``**field:**`` inline value from ``md_text``.

    The lookahead requires a leading ``\\n`` before the next ``**...**``
    marker, so the "consume up to (but not including) the next marker" part
    must not itself swallow that newline -- otherwise an empty value (e.g.
    ``**features:**\\n**description:**``) leaks the *next* field's marker
    into this field's captured value instead of stopping at it.
    """
    if not md_text:
        return ""

    pattern = FIELD_PATTERN.format(field=re.escape(field_name))
    match = re.search(pattern, md_text, flags=re.DOTALL)
    if not match:
        return ""
    return " ".join(match.group(1).strip().split())


def extract_md_section_raw(md_text: str, header_name: str) -> str:
    """Extract a fashion-style ``## Header`` section body, preserving newlines."""
    if not md_text:
        return ""

    pattern = SECTION_PATTERN.format(header=re.escape(header_name))
    match = re.search(pattern, md_text, flags=re.DOTALL | re.MULTILINE)
    if not match:
        return ""
    return match.group(1).strip()


def extract_md_section(md_text: str, header_name: str) -> str:
    """Extract a fashion-style ``## Header`` section body from ``md_text``."""
    raw = extract_md_section_raw(md_text, header_name)
    return " ".join(raw.split()) if raw else ""


def format_feature_bullets(raw_section: str) -> str:
    """Turn a ``## Features`` body into a stable ``a; b; c`` string."""
    if not raw_section:
        return ""
    items: list[str] = []
    for line in raw_section.splitlines():
        text = line.strip().lstrip("-").strip()
        if text:
            items.append(" ".join(text.split()))
    if items:
        return "; ".join(items)
    return " ".join(raw_section.split())


def extract_all_md_sections(md_text: str) -> dict[str, str]:
    """Return every ``## Header`` body in *md_text*, keyed by header name."""
    if not md_text:
        return {}

    sections: dict[str, str] = {}
    for header in SECTION_HEADER_PATTERN.findall(md_text):
        name = header.strip()
        raw = extract_md_section_raw(md_text, name)
        if not raw:
            continue
        if name.lower() == "features":
            sections[name] = format_feature_bullets(raw)
        else:
            sections[name] = " ".join(raw.split())
    return sections


def extract_md_enrichment(md_text: str, bold_field: str, section_header: str) -> str:
    """Prefer jeans-style ``**field:**`` markers, else fashion ``## Header`` bodies."""
    inline = extract_md_field(md_text, bold_field)
    if inline:
        return inline
    raw = extract_md_section_raw(md_text, section_header)
    if not raw:
        return ""
    if section_header.lower() == "features":
        return format_feature_bullets(raw)
    return " ".join(raw.split())


def extract_detail_attributes(md_text: str) -> dict[str, str]:
    """Parse ``- Key: Value`` bullets from the fashion ``## Details`` section."""
    body = extract_md_section_raw(md_text, "Details")
    if not body:
        return {}

    attrs: dict[str, str] = {}
    for match in DETAIL_ATTR_PATTERN.finditer(body):
        key = match.group(1).strip()
        value = " ".join(match.group(2).strip().split())
        if key and value and key not in attrs:
            attrs[key] = value
    return attrs


def split_values(text: str, separators: tuple[str, ...] = (",", "|")) -> list[str]:
    normalized = text
    for separator in separators:
        normalized = normalized.replace(separator, ",")
    values = [value.strip() for value in normalized.split(",")]
    return [value for value in values if value]


def extract_gender(audience: str) -> str:
    match = re.search(r"genders:\s*([a-zA-Z]+)", audience)
    return match.group(1).lower() if match else ""


def extract_age_group(audience: str) -> str:
    match = re.search(r"ageGroups:\s*([a-zA-Z]+)", audience)
    return match.group(1).lower() if match else ""


def extract_color(color_info: str) -> str:
    match = re.search(r"colors:\s*(.*)", color_info)
    return match.group(1).strip() if match else color_info.strip()


def extract_currency(price_info: str) -> str:
    match = re.search(r"currency:\s*([A-Z]{3})", price_info)
    return match.group(1) if match else ""


def _attr_get(attrs: dict[str, str], *names: str) -> str:
    """Case-insensitive lookup across one or more Detail attribute keys."""
    by_lower = {key.lower(): value for key, value in attrs.items()}
    for name in names:
        value = by_lower.get(name.lower())
        if value:
            return value
    return ""


def _dedupe_preserve(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def _normalize_color(token: str) -> str:
    color = " ".join(token.lower().split())
    if color in {"multi", "multicolor"}:
        return "multicolor"
    if color in {"grey", "heather grey"}:
        return color.replace("grey", "gray")
    if color == "grayish violet":
        return "grayish violet"
    return color


def _normalize_size(token: str) -> str:
    text = token.strip().rstrip(",.;")
    compact = re.sub(r"[-\s]", "", text.lower())
    spelled = {
        "xlarge": "XL",
        "xxlarge": "XXL",
        "xxxlarge": "XXXL",
        "2xlarge": "2XL",
        "3xlarge": "3XL",
        "4xlarge": "4XL",
        "small": "Small",
        "medium": "Medium",
        "large": "Large",
        "onesize": "One Size",
    }
    if compact in spelled:
        return spelled[compact]
    if text.upper() in {"XXS", "XS", "S", "M", "L", "XL", "XXL", "XXXL", "2XL", "3XL", "4XL"}:
        return text.upper()
    if text.lower() == "one size":
        return "One Size"
    if text.lower() in {"small", "medium", "large"}:
        return text.capitalize()
    return text


def gender_from_department(department: str) -> str:
    """Map fashion Detail ``Department`` values onto jeans-style gender labels."""
    text = department.lower().strip()
    if not text:
        return ""
    if any(token in text for token in ("women", "woman", "female", "ladies", "girl", "damen")):
        return "female"
    if any(token in text for token in ("herren",)):
        return "male"
    if re.search(r"\b(men|mens|male|man|boys?)\b", text):
        return "male"
    if "uni-sex" in text or "unisex" in text:
        return "unisex"
    return ""


def age_group_from_range(age_range: str) -> str:
    """Normalize fashion Detail ``Age Range (Description)`` values."""
    text = age_range.lower().strip()
    if not text:
        return ""
    if "adult" in text:
        return "adult"
    if "teen" in text:
        return "teen"
    if any(token in text for token in ("kid", "child", "youth", "junior")):
        return "kids"
    if any(token in text for token in ("infant", "baby", "toddler")):
        return "infant"
    return text


def gender_from_text(text: str) -> str:
    """Infer gender from free text (title / department-like phrases)."""
    raw = text or ""
    if re.search(r"\bwoman\b", raw, flags=re.IGNORECASE):
        return "female"
    match = TITLE_AUDIENCE_PATTERN.search(raw)
    if not match:
        return ""
    token = match.group(1).lower().replace("'", "")
    if token.startswith("women") or token in {"female", "woman"} or token.startswith("girl"):
        return "female"
    if token.startswith("men") or token == "male" or token.startswith("boy"):
        return "male"
    if token == "unisex":
        return "unisex"
    return ""


def age_group_from_text(text: str) -> str:
    """Infer age group from free text when Detail/audience fields are absent."""
    match = AGE_FROM_TEXT_PATTERN.search(text or "")
    if not match:
        return ""
    token = match.group(1).lower().replace("'", "")
    if token.startswith("adult"):
        return "adult"
    if token.startswith("teen"):
        return "teen"
    if token.startswith(("kid", "child", "youth", "junior", "boy", "girl")):
        return "kids"
    if token.startswith(("infant", "baby", "toddler")):
        return "infant"
    return ""


def brand_from_title(title: str) -> str:
    """Use the leading brand phrase before an audience word in the title."""
    match = TITLE_BRAND_BEFORE_AUDIENCE.match((title or "").strip())
    if not match:
        return ""
    brand = match.group("brand").strip(" -–|:/")
    # Reject overly long "brands" that are really product descriptions.
    if not brand or len(brand) > 60 or len(brand.split()) > 6:
        return ""
    return brand


def colors_from_text(text: str) -> list[str]:
    """Extract known color words from text, preserving first-seen order."""
    found: list[str] = []
    for match in COLOR_TOKEN_PATTERN.finditer(text or ""):
        found.append(_normalize_color(match.group(1)))
    return _dedupe_preserve(found)


def colors_from_title(title: str) -> list[str]:
    """Extract high-confidence color cues from a title.

    Parenthetical colors are trusted only from compact size/color variant
    blobs (e.g. ``(S, Red)``, ``(XXL, Lilac Rose)``). Long jewelry/option
    parentheses and finish language (``silver plated``, ``14K Gold Plated``)
    are ignored so metal/finish does not leak as garment color. Free-title
    colors come only from the trailing segment after the last comma (or the
    last ~40 characters). Ambiguous finish/brand/gem words never come from a
    free-title scan.
    """
    text = title or ""
    paren_colors: list[str] = []
    for match in re.finditer(r"\(([^)]+)\)", text):
        paren_colors.extend(_colors_from_variant_paren(match.group(1)))
    if paren_colors:
        return _dedupe_preserve(_drop_plated_metals(text, paren_colors))

    if "," in text:
        trailing = text.split(",")[-1].strip()
    else:
        trailing = text[-40:] if len(text) > 40 else text
    found = colors_from_text(trailing)
    confident = [c for c in found if c not in _AMBIGUOUS_TITLE_COLORS]
    return _dedupe_preserve(_drop_plated_metals(text, confident))


def _paren_looks_like_finish(paren: str) -> bool:
    """True when parentheses describe metal/finish rather than garment color."""
    return bool(
        re.search(
            r"(?i)\b(plated|karat|carat|sterling|stainless|inch|chain|gauge|mm|pcs?|beads?)\b",
            paren or "",
        )
    )


def _part_is_size_cue(part: str) -> bool:
    text = (part or "").strip()
    if not text or len(text) > 24:
        return False
    return bool(
        re.fullmatch(
            r"(?i)(?:XXS|XS|XXL|XXXL|2XL|3XL|4XL|XL|S|M|L|Small|Medium|Large|One Size|"
            r"\d{1,2}(?:W)?(?:\s*x\s*\d{1,2}L)?|\d{1,2})",
            text,
        )
        or re.match(
            r"(?i)(?:XXS|XS|XXL|XXXL|2XL|3XL|4XL|XL|Small|Medium|Large|One Size)\b",
            text,
        )
    )


def _colors_from_variant_paren(paren: str) -> list[str]:
    """Colors from a size/color variant parenthesis only.

    Requires at least one size-like comma/slash part so blobs like
    ``(Gold-3 pcs Small Beads…)`` cannot promote finish metal to a color fact.
    """
    if not paren or _paren_looks_like_finish(paren):
        return []
    parts = [part.strip() for part in re.split(r"[,/]", paren) if part.strip()]
    if len(parts) < 2:
        # Compact variant codes like ``0980-Silver-3XL``.
        dash_parts = [part.strip() for part in paren.split("-") if part.strip()]
        if len(dash_parts) >= 3:
            parts = dash_parts
    if len(parts) < 2:
        return [c for c in colors_from_text(paren) if c not in _AMBIGUOUS_TITLE_COLORS]
    size_parts = [part for part in parts if _part_is_size_cue(part)]
    if not size_parts:
        return [c for c in colors_from_text(paren) if c not in _AMBIGUOUS_TITLE_COLORS]
    color_parts = [part for part in parts if part not in size_parts]
    found: list[str] = []
    for part in color_parts:
        # Reject descriptive option text posing as a color token.
        if len(part) > 40 or re.search(r"(?i)\b(pcs?|beads?|bracelets?|necklace|chain)\b", part):
            continue
        found.extend(colors_from_text(part))
    return found


def _drop_plated_metals(title: str, colors: list[str]) -> list[str]:
    """Drop gold/silver/rose when title uses plated-metal or eyewear-frame language."""
    if not colors:
        return colors
    if re.search(
        r"(?i)\b(?:\d+\s*k(?:arat)?\s+)?(?:rose\s+)?gold\s+plated\b|\bsilver\s+plated\b|"
        r"\b(?:glasses|eyeglasses|sunglasses|frames?|lens(?:es)?)\b",
        title or "",
    ):
        return [c for c in colors if c not in {"gold", "silver", "rose"}]
    return colors


def sizes_from_title(title: str) -> list[str]:
    """Extract size cues from a fashion title with low false-positive rate."""
    text = title or ""

    match = SIZE_PREFIX_PATTERN.search(text)
    if match:
        return [_normalize_size(match.group(1))]

    spelled = SIZE_SPELLED_XL_PATTERN.search(text)
    if spelled:
        return [_normalize_size(spelled.group(1))]

    waist = SIZE_WAIST_LENGTH_PATTERN.search(text)
    if waist:
        return [re.sub(r"\s+", " ", waist.group(1).upper())]

    us_letter = SIZE_US_LETTER_PATTERN.search(text)
    if us_letter:
        return [_normalize_size(us_letter.group(1))]

    paren = SIZE_IN_PARENS_PATTERN.search(text)
    if paren:
        inner = paren.group(1)
        labeled = SIZE_EXPLICIT_PATTERN.findall(inner)
        if labeled:
            return _dedupe_preserve([_normalize_size(item) for item in labeled])
        short = re.findall(r"\b(XXS|XS|S|M|L|XL|XXL|XXXL|2XL|3XL|4XL)\b", inner, flags=re.I)
        if short:
            return _dedupe_preserve([_normalize_size(item) for item in short])

    dash = SIZE_DASH_PATTERN.search(text)
    if dash:
        return [_normalize_size(dash.group(1))]

    before_color = SIZE_BEFORE_COLOR_PATTERN.search(text)
    if before_color:
        return [_normalize_size(before_color.group(1))]

    # Only accept free-floating size tokens at the end of the title. Matching
    # "Large"/"Small" mid-title ("Large Carry-On Bag") is a common false positive.
    trailing = SIZE_TRAILING_PATTERN.search(text.strip())
    if trailing:
        return [_normalize_size(trailing.group(1))]
    return []


def materials_from_text(text: str) -> list[str]:
    """Extract fabric/material mentions from features/md free text."""
    found: list[str] = []
    for match in MATERIAL_PATTERN.finditer(text or ""):
        material = match.group(2).lower()
        if material == "other fibers":
            continue
        found.append(material)
    return _dedupe_preserve(found)


def categories_from_title(title: str) -> list[str]:
    """Extract product-type categories that literally appear in the title.

    Prefers the match that ends furthest right (product noun near the end),
    breaking ties by longer/more specific span so ``T-Shirt`` wins over nested
    ``Shirt``. Skips hits after ``for``/``and``/… (occasion language). Ambiguous
    short nouns (``Top``, ``Ring``, …) are only accepted when that match sits
    near the end of the title — avoids mid-title leakage into tool payloads
    that the agent would treat as facts.
    """
    text = title or ""
    best: tuple[int, int, str] | None = None  # (end, length, canonical)
    for pattern, canonical in _PRODUCT_TYPE_PATTERNS:
        for match in pattern.finditer(text):
            prefix = text[: match.start()]
            if _PRODUCT_TYPE_SKIP_PREFIX.search(prefix):
                continue
            candidate = (match.end(), match.end() - match.start(), canonical)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    if not best:
        return []
    end, _length, canonical = best
    if canonical in _AMBIGUOUS_PRODUCT_TYPES:
        if end < max(0, len(text) - _AMBIGUOUS_TYPE_TAIL_CHARS):
            return []
    return [canonical]


def build_categories(
    inline_categories: list[str],
    attributes: dict[str, str],
    title: str = "",
) -> list[str]:
    """Build the product taxonomy list — never confuse with ``main_category``.

    - Jeans feed: ``**categories:** apparel > bottoms > pants > jeans``
    - Fashion feed: no taxonomy path; use Detail facets (Style, Occasion, …)
      and, if still empty, product-type nouns that appear in the title
      (e.g. ``Gloves``). ``main_category`` is a separate marketplace label
      and must not be copied here.
    """
    categories = list(inline_categories)
    for key in _CATEGORY_ATTR_KEYS:
        value = _attr_get(attributes, key)
        if not value:
            continue
        # Some fashion Detail values are tag soups ("Bead,Gold Plated,Beads").
        # Keep only short, human taxonomy tokens — drop plated/finish noise.
        for part in split_values(value):
            token = part.strip()
            if not token or len(token) > 40:
                continue
            if re.search(r"(?i)\b(plated|karat|carat|pcs?|beads?|beaded)\b", token):
                continue
            if token not in categories:
                categories.append(token)
    if not categories:
        categories.extend(categories_from_title(title))
    return _dedupe_preserve(categories)


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return split_values(value)
    return []


def _first_nonempty_list(*candidates: list[str]) -> list[str]:
    for candidate in candidates:
        if candidate:
            return candidate
    return []


def _first_nonempty_str(*candidates: str) -> str:
    for candidate in candidates:
        if candidate:
            return candidate
    return ""


@dataclass(frozen=True)
class ProductDocument:
    sku: str
    title: str
    url: str
    price: float
    currency: str
    availability: str
    brand: str
    categories: list[str]
    gender: str
    age_group: str
    colors: list[str]
    materials: list[str]
    available_sizes: list[str]
    features: str
    description: str
    details: str
    main_category: str = ""
    attributes: dict[str, str] = field(default_factory=dict)
    sections: dict[str, str] = field(default_factory=dict)
    md: str = ""
    variant_count: int | None = None

    def retrieval_text(self) -> str:
        categories = ", ".join(self.categories)
        colors = ", ".join(self.colors)
        sizes = ", ".join(self.available_sizes)
        materials = ", ".join(self.materials)
        attribute_text = "; ".join(f"{key}: {value}" for key, value in self.attributes.items())
        parts = [
            f"title: {self.title}",
            f"brand: {self.brand}",
            f"main_category: {self.main_category}",
            f"categories: {categories}",
            f"gender: {self.gender}",
            f"age_group: {self.age_group}",
            f"colors: {colors}",
            f"sizes: {sizes}",
            f"materials: {materials}",
            f"price: {self.price:.2f} {self.currency}",
            f"features: {self.features}",
            f"description: {self.description}",
            f"details: {self.details}",
            f"attributes: {attribute_text}",
        ]
        covered = {
            name
            for name, present in (
                ("features", self.features),
                ("description", self.description),
                ("details", self.details),
            )
            if present
        }
        # Jeans feeds nest features/description under ## Attributes.
        if self.features or self.description:
            covered.add("attributes")
        residual_sections = False
        for name, body in self.sections.items():
            text = str(body or "").strip()
            if not section_body_is_substantive(text):
                continue
            if str(name).strip().lower() in covered:
                continue
            residual_sections = True
            parts.append(f"{name}: {text}")
        # Keep raw feed markdown only as a last resort when neither structured
        # catalog fields nor residual sections carry useful content — otherwise
        # jeans/fashion feeds are triple-indexed (fields + sections + md).
        has_catalog_signal = bool(
            self.brand
            or self.categories
            or self.colors
            or self.materials
            or self.available_sizes
            or self.gender
            or self.age_group
            or self.features
            or self.description
            or self.details
            or self.attributes
            or residual_sections
        )
        if self.md.strip() and not has_catalog_signal:
            parts.append(f"md: {self.md.strip()}")
        return "\n".join(part for part in parts if not part.endswith(": "))

    def search_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sku": self.sku,
            "title": self.title,
            "url": self.url,
            "price": self.price,
            "currency": self.currency,
            "availability": self.availability,
            "brand": self.brand,
            "main_category": self.main_category,
            "categories": self.categories,
            "gender": self.gender,
            "age_group": self.age_group,
            "colors": self.colors,
            "materials": self.materials,
            "available_sizes": self.available_sizes,
            "features": self.features,
            "description": self.description,
            "details": self.details,
            "attributes": self.attributes,
            "sections": self.sections,
            "md": self.md,
        }
        if self.variant_count is not None:
            payload["variant_count"] = self.variant_count
        return payload


def _to_product(sku: str, payload: dict[str, Any]) -> ProductDocument:
    md = str(payload.get("md") or "")
    title = str(payload.get("title") or "").strip()
    audience = extract_md_field(md, "audience")
    color_info = extract_md_field(md, "colorInfo")
    price_info = extract_md_field(md, "priceInfo")
    attributes = extract_detail_attributes(md)
    sections = extract_all_md_sections(md)
    main_category = extract_md_field(md, "main_category")

    features = extract_md_enrichment(md, "features", "Features")
    # Description is only taken from an explicit jeans `**description:**` marker
    # or fashion `## Description` section — never synthesized from title/features.
    description = extract_md_enrichment(md, "description", "Description")
    details = extract_md_section(md, "Details")

    # Brand: prefer explicit brand/store markers. Do NOT use Manufacturer — that
    # is often a different legal entity from the selling brand. Leave empty when
    # no real brand signal exists (never invent "Unknown").
    brand = _first_nonempty_str(
        extract_md_field(md, "brands"),
        extract_md_field(md, "store"),
        _attr_get(attributes, "Brand", "Brand Name"),
        brand_from_title(title),
    )
    if brand.strip().lower() in {"unknown", "n/a", "na", "none", "null"}:
        brand = ""

    categories = build_categories(
        [c for c in split_values(extract_md_field(md, "categories"), (">",))],
        attributes,
        title=title,
    )

    department = _attr_get(attributes, "Department", "Department name", "Suggested Users")
    gender = _first_nonempty_str(
        extract_gender(audience),
        gender_from_department(department),
        gender_from_text(title),
    )

    age_group = _first_nonempty_str(
        extract_age_group(audience),
        age_group_from_range(_attr_get(attributes, "Age Range (Description)")),
        age_group_from_text(department),
        age_group_from_text(title),
    )

    colors = _first_nonempty_list(
        [_normalize_color(c) for c in split_values(extract_color(color_info))],
        [_normalize_color(c) for c in _as_str_list(_attr_get(attributes, "Color"))],
        [_normalize_color(c) for c in _as_str_list(payload.get("colors"))],
        colors_from_title(title),
    )
    materials = _first_nonempty_list(
        [m.lower() for m in split_values(extract_md_field(md, "materials"))],
        [m.lower() for m in _as_str_list(_attr_get(attributes, "Material", "Fabric Type"))],
        materials_from_text(features),
        # Do not scan free title text for materials — too many false positives
        # (e.g. brand/finish words). Features / Material attrs are the grounded
        # sources.
    )
    available_sizes = _first_nonempty_list(
        [_normalize_size(s) for s in split_values(extract_md_field(md, "availableSizes"))],
        # Intentionally exclude ``Special size type`` — values like "petite" /
        # "Plus-Size" / "Long" are fit classes, not SKU sizes, and would leak
        # into available_sizes as false facts for the agent.
        [_normalize_size(s) for s in _as_str_list(_attr_get(attributes, "Size", "SIZE"))],
        [_normalize_size(s) for s in _as_str_list(payload.get("sizes"))],
        sizes_from_title(title),
    )

    # Only the explicit jeans/fashion Availability marker — never invent stock status.
    availability = extract_md_field(md, "Availability")

    variant_raw = payload.get("variant_count")
    variant_count: int | None
    try:
        variant_count = int(variant_raw) if variant_raw is not None else None
    except (TypeError, ValueError):
        variant_count = None

    return ProductDocument(
        sku=sku,
        title=title,
        url=str(payload.get("url") or "").strip(),
        price=float(payload.get("price", 0.0) or 0.0),
        currency=extract_currency(price_info),
        availability=availability,
        brand=brand,
        categories=categories,
        gender=gender,
        age_group=age_group,
        colors=_dedupe_preserve(colors),
        materials=_dedupe_preserve(materials),
        available_sizes=_dedupe_preserve(available_sizes),
        features=features,
        description=description,
        details=details,
        main_category=main_category,
        attributes=attributes,
        sections=sections,
        md=md,
        variant_count=variant_count,
    )


def load_products(feed_path: Path, limit: int | None = None) -> list[ProductDocument]:
    if not feed_path.exists():
        # Lazy validation: most flows don't need the raw feed (they reuse the
        # prebuilt txtai index). Only callers that actually load products see
        # this error, with a clear hint about the most common cause.
        raise FileNotFoundError(
            f"Product feed not found at {feed_path}.\n"
            "Run `dvc pull` first to fetch DVC-tracked data "
            "(see docs/dvc-data-workflow.md), or set FASHION_FEED_PATH / "
            "AMAZON_JEANS_FEED_PATH to a valid file."
        )
    with feed_path.open("r", encoding="utf-8") as stream:
        raw_data: dict[str, dict[str, Any]] = json.load(stream)

    products: list[ProductDocument] = []
    for index, (sku, payload) in enumerate(raw_data.items()):
        if limit is not None and index >= limit:
            break
        products.append(_to_product(sku, payload))
    return products
