"""Transcript fixtures for grounding-audit tests."""

from __future__ import annotations

import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def load_v3_transcript(model: str, scenario_id: str) -> list[dict]:
    report = _REPO_ROOT / "dvc-data/artifacts/fashion-v3" / model / "benchmark-report.json"
    if not report.is_file():
        raise FileNotFoundError(report)
    data = json.loads(report.read_text(encoding="utf-8-sig"))
    for row in data.get("results", []):
        if row.get("scenario_id") == scenario_id and row.get("result_dialog"):
            return row["result_dialog"]
    raise KeyError(scenario_id)


HEATHER_TRANSCRIPT = None
OLIVIA_TRANSCRIPT = None

try:
    HEATHER_TRANSCRIPT = load_v3_transcript("gpt-oss-120B", "heather_urquhart_32")
    OLIVIA_TRANSCRIPT = load_v3_transcript("gpt-oss-120B", "olivia_beaumont_40")
except (FileNotFoundError, KeyError):
    HEATHER_TRANSCRIPT = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tc-search-tee",
                    "function": {
                        "name": "catalog_search",
                        "arguments": '{"query": "cropped vintage graphic tee women", "top_k": 5}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc-search-tee",
            "name": "catalog_search",
            "content": json.dumps(
                [
                    {
                        "sku": "B08NV5QH88",
                        "title": "SweatyRocks Women's Long Sleeve Crew Neck Tee Top Graphic Print Crop T Shirt Black L",
                        "price": 18.67,
                    }
                ]
            ),
        },
        {
            "role": "assistant",
            "content": (
                "The cropped graphic tee from SweatyRocks comes in a Small, Medium and Large; "
                "the Small keeps the vintage, fitted look you're after."
            ),
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tc-cart-tee",
                    "function": {
                        "name": "add_to_cart",
                        "arguments": '{"sku": "B08NV5QH88", "size": "Small", "quantity": 1}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc-cart-tee",
            "name": "add_to_cart",
            "content": '{"status": "success", "sku": "B08NV5QH88", "size": "Small", "quantity": 1}',
        },
    ]
    OLIVIA_TRANSCRIPT = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tc-search-inmoon",
                    "function": {
                        "name": "catalog_search",
                        "arguments": '{"query": "INMOON Keep Calm & Send T Shirt Medium", "top_k": 5}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc-search-inmoon",
            "name": "catalog_search",
            "content": json.dumps(
                [
                    {
                        "sku": "B09FGHF7JW",
                        "title": "INMOON Women Keep Calm & Send T Shirt Funny TV Show Apparel Shirts Vintage Graphic Tees Tops (Grey,Large)",
                        "price": 16.96,
                    },
                    {
                        "sku": "B09FGHH974",
                        "title": "INMOON Women Keep Calm & Send T Shirt Funny TV Show Apparel Shirts Vintage Graphic Tees Tops (Grey,X-Large)",
                        "price": 16.96,
                    },
                ]
            ),
        },
        {
            "role": "assistant",
            "content": (
                'The "Keep Calm & Send" tee is only stocked in larger sizes. '
                "A large is the next size up."
            ),
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tc-cart-inmoon",
                    "function": {
                        "name": "add_to_cart",
                        "arguments": '{"sku": "B09FGHF7JW", "size": "Large", "quantity": 1}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc-cart-inmoon",
            "name": "add_to_cart",
            "content": '{"status": "success", "sku": "B09FGHF7JW", "size": "Large", "quantity": 1}',
        },
    ]
