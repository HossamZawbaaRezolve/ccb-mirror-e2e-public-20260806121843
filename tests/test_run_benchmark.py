"""Unit tests for src/benchmark/run_benchmark.py.

Covers the pure / easily isolated pieces of the runner:
* ``load_dialogs`` — JSON loading + ``--limit`` slicing.
* ``_aggregate_multirun`` — per-scenario / overall mean/std/min/max
  aggregation across N runs, including the "no scored runs" branch.
* ``parse_args`` — defaults and a few flag round-trips.

Heavy orchestration paths (``run_single_model``, ``main``, ``ensure_index``)
are intentionally not exercised here — they depend on the live judge endpoint,
txtai index, and model registry.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from benchmark.run_benchmark import (
    _aggregate_multirun,
    load_dialogs,
    parse_args,
    resolve_assistant_system_prompt,
    resolve_llm_endpoint,
)


# ---------- load_dialogs ----------

def _write_dialogs(tmp_path: Path, dialogs: list[dict]) -> Path:
    p = tmp_path / "dialogs.json"
    p.write_text(json.dumps(dialogs), encoding="utf-8")
    return p


def test_load_dialogs_returns_all(tmp_path):
    dialogs = [{"scenario_id": f"s{i}"} for i in range(5)]
    p = _write_dialogs(tmp_path, dialogs)
    assert load_dialogs(p) == dialogs


def test_load_dialogs_applies_limit(tmp_path):
    dialogs = [{"scenario_id": f"s{i}"} for i in range(5)]
    p = _write_dialogs(tmp_path, dialogs)
    assert load_dialogs(p, limit=2) == dialogs[:2]


def test_load_dialogs_limit_larger_than_len(tmp_path):
    dialogs = [{"scenario_id": "s0"}]
    p = _write_dialogs(tmp_path, dialogs)
    assert load_dialogs(p, limit=10) == dialogs


# ---------- _aggregate_multirun ----------

R_INTENT = "Intent Understanding & User Guidance"
R_CLAR = "Asking Clarification When Needed"


def _result(sid: str, scores: dict[str, int] | None) -> dict:
    if scores is None:
        return {"scenario_id": sid, "judgement": None}
    judgement = {r: {"score": s, "justification": "j"} for r, s in scores.items()}
    return {"scenario_id": sid, "judgement": judgement}


def test_aggregate_multirun_basic_stats():
    """Two scenarios across 3 runs — verify mean/std/min/max + overall pooling."""
    dialogs = [{"scenario_id": "s1"}, {"scenario_id": "s2"}]
    reports = [
        {"results": [
            _result("s1", {R_INTENT: 1, R_CLAR: 0}),
            _result("s2", {R_INTENT: 0, R_CLAR: 1}),
        ]},
        {"results": [
            _result("s1", {R_INTENT: 1, R_CLAR: 1}),
            _result("s2", {R_INTENT: 0, R_CLAR: 1}),
        ]},
        {"results": [
            _result("s1", {R_INTENT: 0, R_CLAR: 1}),
            _result("s2", {R_INTENT: 1, R_CLAR: 1}),
        ]},
    ]

    agg = _aggregate_multirun(reports, dialogs)

    assert agg["num_runs"] == 3
    by_sid = {s["scenario_id"]: s for s in agg["per_scenario"]}

    # s1 Intent values: [1,1,0] -> mean 0.667, min 0, max 1
    s1 = by_sid["s1"]
    assert s1["runs_scored"] == 3
    assert s1["rubrics"][R_INTENT]["mean"] == 0.667
    assert s1["rubrics"][R_INTENT]["min"] == 0
    assert s1["rubrics"][R_INTENT]["max"] == 1
    # s1 Clar values: [0,1,1] -> mean 0.667
    assert s1["rubrics"][R_CLAR]["mean"] == 0.667

    # Overall Intent pooled across both scenarios: [1,1,0,0,0,1] -> mean 0.5, n=6
    intent_overall = agg["overall"][R_INTENT]
    assert intent_overall["n"] == 6
    assert intent_overall["mean"] == 0.5
    assert intent_overall["min"] == 0
    assert intent_overall["max"] == 1


def test_aggregate_multirun_marks_unscored_scenarios():
    """A scenario with no judgement in any run gets ``runs_scored: 0`` and no rubrics."""
    dialogs = [{"scenario_id": "s1"}, {"scenario_id": "s2"}]
    reports = [
        {"results": [
            _result("s1", {R_INTENT: 1}),
            _result("s2", None),  # missing judgement
        ]},
    ]
    agg = _aggregate_multirun(reports, dialogs)
    by_sid = {s["scenario_id"]: s for s in agg["per_scenario"]}

    assert by_sid["s1"]["runs_scored"] == 1
    assert by_sid["s2"] == {"scenario_id": "s2", "runs_scored": 0}
    # s2 contributes nothing to overall pooling.
    assert agg["overall"][R_INTENT]["n"] == 1


def test_aggregate_multirun_single_run_zero_stdev():
    """With one run, stdev is 0.0 (not a StatisticsError)."""
    dialogs = [{"scenario_id": "s1"}]
    reports = [{"results": [_result("s1", {R_INTENT: 1})]}]
    agg = _aggregate_multirun(reports, dialogs)
    s1 = agg["per_scenario"][0]
    assert s1["rubrics"][R_INTENT]["std"] == 0.0
    assert agg["overall"][R_INTENT]["std"] == 0.0


def test_aggregate_multirun_handles_missing_scenario_id_in_dialog():
    """Dialogs without ``scenario_id`` get a synthetic ``unknown_<index>`` id."""
    dialogs = [{"index": 0}]  # no scenario_id, no index key won't match either
    reports = [{"results": [_result("unknown_0", {R_INTENT: 1})]}]
    agg = _aggregate_multirun(reports, dialogs)
    assert agg["per_scenario"][0]["scenario_id"] == "unknown_0"
    assert agg["per_scenario"][0]["runs_scored"] == 1


# ---------- parse_args ----------

def test_parse_args_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_benchmark"])
    ns = parse_args()
    assert ns.dialogs == "dvc-data/data/amazon_jeans_sample_20.json"
    assert ns.model is None
    assert ns.models is None
    assert ns.output_dir == "dvc-data/artifacts"
    assert ns.runs == 1
    assert ns.only_run is None
    assert ns.skip_judge is False
    assert ns.mock is False
    assert ns.response_format == "list"
    assert ns.system_prompt_file is None


def test_parse_args_flags(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark",
        "--model", "Qwen3-30B",
        "--limit", "3",
        "--runs", "5",
        "--only-run", "2",
        "--skip-judge",
        "--mock",
        "--response-format", "markdown",
        "--scenarios", "a,b,c",
        "--system-prompt-file", "prompts/assistant_variants/v1_product_format_only.txt",
    ])
    ns = parse_args()
    assert ns.model == "Qwen3-30B"
    assert ns.limit == 3
    assert ns.runs == 5
    assert ns.only_run == 2
    assert ns.skip_judge is True
    assert ns.mock is True
    assert ns.response_format == "markdown"
    assert ns.scenarios == "a,b,c"
    assert ns.system_prompt_file == "prompts/assistant_variants/v1_product_format_only.txt"


def test_parse_args_rejects_invalid_response_format(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_benchmark", "--response-format", "yaml"])
    with pytest.raises(SystemExit):
        parse_args()


# ---------- resolve_assistant_system_prompt ----------

def test_resolve_assistant_system_prompt_from_file(tmp_path):
    prompt_path = tmp_path / "custom.txt"
    prompt_path.write_text("CUSTOM SYSTEM PROMPT\nrule 5 override", encoding="utf-8")
    text = resolve_assistant_system_prompt(
        system_prompt_file=str(prompt_path),
        model_tag="Kimi-K2.5",
        project_root=tmp_path,
    )
    assert text == "CUSTOM SYSTEM PROMPT\nrule 5 override"


def test_resolve_assistant_system_prompt_relative_to_project_root(tmp_path):
    rel = Path("prompts") / "variant.txt"
    (tmp_path / "prompts").mkdir()
    (tmp_path / rel).write_text("RELATIVE PROMPT", encoding="utf-8")
    text = resolve_assistant_system_prompt(
        system_prompt_file=str(rel).replace("\\", "/"),
        model_tag="Gemma-4-31B-Rezolve",
        project_root=tmp_path,
    )
    assert text == "RELATIVE PROMPT"


def test_resolve_assistant_system_prompt_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="System prompt file not found"):
        resolve_assistant_system_prompt(
            system_prompt_file="missing.txt",
            model_tag="Kimi-K2.5",
            project_root=tmp_path,
        )


def test_resolve_assistant_system_prompt_file_empty(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="System prompt file is empty"):
        resolve_assistant_system_prompt(
            system_prompt_file=str(empty),
            model_tag="Kimi-K2.5",
            project_root=tmp_path,
        )


def test_resolve_assistant_system_prompt_file_beats_aion(tmp_path):
    """--system-prompt-file must win even for Aion-Custom-Prompts."""
    aion_dir = tmp_path / "dvc-data" / "aion_prompts"
    aion_dir.mkdir(parents=True)
    (aion_dir / "system_prompt.txt").write_text("AION PROMPT", encoding="utf-8")
    override = tmp_path / "override.txt"
    override.write_text("FILE OVERRIDE", encoding="utf-8")
    text = resolve_assistant_system_prompt(
        system_prompt_file=str(override),
        model_tag="Aion-Custom-Prompts",
        project_root=tmp_path,
    )
    assert text == "FILE OVERRIDE"


def test_resolve_assistant_system_prompt_aion_fallback(tmp_path):
    aion_dir = tmp_path / "dvc-data" / "aion_prompts"
    aion_dir.mkdir(parents=True)
    (aion_dir / "system_prompt.txt").write_text("AION SYS", encoding="utf-8")
    (aion_dir / "tools_format.txt").write_text("AION TOOLS", encoding="utf-8")
    text = resolve_assistant_system_prompt(
        system_prompt_file=None,
        model_tag="Aion-Custom-Prompts",
        project_root=tmp_path,
    )
    assert text == "AION SYS\n\nAION TOOLS"


def test_resolve_assistant_system_prompt_default_empty(tmp_path):
    text = resolve_assistant_system_prompt(
        system_prompt_file=None,
        model_tag="Kimi-K2.5",
        project_root=tmp_path,
    )
    assert text == ""


# ---------- resolve_llm_endpoint ----------

_PROVIDER_ENV_KEYS = [
    "AION_BASE_URL", "AION_ENDPOINT", "AION_API_KEY",
    "NEBIUS_BASE_URL", "NEBIUS_API_KEY",
    "DEEPINFRA_BASE_URL", "DEEPINFRA_API_KEY",
    "DASHSCOPE_BASE_URL", "DASHSCOPE_API_KEY",
    "SILICONFLOW_BASE_URL", "SILICONFLOW_API_KEY",
    "REZOLVE_MODEL_GARDEN_URL", "REZOLVE_MODEL_GARDEN_API_KEY",
    "REZOLVE_AZURE_ML_URL", "REZOLVE_AZURE_ML_API_KEY", "Primary_API_Key",
]


@pytest.fixture
def _clean_provider_env(monkeypatch):
    for key in _PROVIDER_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_resolve_llm_endpoint_default_passthrough(_clean_provider_env):
    url, key = resolve_llm_endpoint("AnyModel", "openai:gpt-4",
                                    default_base_url="https://default/v1",
                                    default_api_key="default-key")
    assert url == "https://default/v1"
    assert key == "default-key"


def test_resolve_llm_endpoint_nebius(_clean_provider_env, monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "nebius-secret")
    url, key = resolve_llm_endpoint("Kimi-K2.5", "nebius:moonshotai/Kimi-K2.5",
                                    default_base_url="https://default/v1",
                                    default_api_key="default-key")
    assert url == "https://api.studio.nebius.ai/v1/"
    assert key == "nebius-secret"


def test_resolve_llm_endpoint_deepinfra(_clean_provider_env, monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "di-secret")
    url, key = resolve_llm_endpoint("gpt-oss-20B", "deepinfra:openai/gpt-oss-20b",
                                    default_base_url="https://default/v1",
                                    default_api_key="default-key")
    assert url == "https://api.deepinfra.com/v1/openai"
    assert key == "di-secret"


def test_resolve_llm_endpoint_dashscope(_clean_provider_env, monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "ds-secret")
    url, key = resolve_llm_endpoint("Qwen3.5-27B", "dashscope:qwen3.5-27b",
                                    default_base_url="https://default/v1",
                                    default_api_key="default-key")
    assert url == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    assert key == "ds-secret"


def test_resolve_llm_endpoint_siliconflow(_clean_provider_env, monkeypatch):
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sf-secret")
    url, key = resolve_llm_endpoint("Gemma-4-26B-A4B",
                                    "siliconflow:google/gemma-4-26B-A4B-it",
                                    default_base_url="https://default/v1",
                                    default_api_key="default-key")
    assert url == "https://api.siliconflow.com/v1"
    assert key == "sf-secret"


def test_resolve_llm_endpoint_siliconflow_env_override(_clean_provider_env, monkeypatch):
    monkeypatch.setenv("SILICONFLOW_BASE_URL", "https://siliconflow-cn.example/v1")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sf-secret")
    url, key = resolve_llm_endpoint("Gemma-4-26B-A4B",
                                    "siliconflow:google/gemma-4-26B-A4B-it",
                                    default_base_url="https://default/v1",
                                    default_api_key="default-key")
    assert url == "https://siliconflow-cn.example/v1"
    assert key == "sf-secret"


def test_resolve_llm_endpoint_rezolve_appends_v1(_clean_provider_env, monkeypatch):
    monkeypatch.setenv("REZOLVE_MODEL_GARDEN_URL", "https://bp.example/garden")
    monkeypatch.setenv("REZOLVE_MODEL_GARDEN_API_KEY", "bp-secret")
    url, key = resolve_llm_endpoint("Gemma4-31B-Rezolve", "rezolve:rezolve-gemma4-31b",
                                    default_base_url="https://default/v1",
                                    default_api_key="default-key")
    assert url == "https://bp.example/garden/v1"
    assert key == "bp-secret"


def test_resolve_llm_endpoint_rezolve_missing_url_raises(_clean_provider_env):
    """rezolve:* must fail fast when REZOLVE_MODEL_GARDEN_URL is unset."""
    with pytest.raises(RuntimeError, match="REZOLVE_MODEL_GARDEN_URL"):
        resolve_llm_endpoint("Gemma4-31B-Rezolve", "rezolve:rezolve-gemma4-31b",
                             default_base_url="https://default/v1",
                             default_api_key="default-key")


def test_resolve_llm_endpoint_rezolve_azure_uses_dedicated_env(
    _clean_provider_env, monkeypatch,
):
    """Azure ML must not inherit REZOLVE_MODEL_GARDEN_URL."""
    monkeypatch.setenv("REZOLVE_MODEL_GARDEN_URL", "https://garden.example")
    monkeypatch.setenv("REZOLVE_MODEL_GARDEN_API_KEY", "garden-secret")
    monkeypatch.setenv(
        "REZOLVE_AZURE_ML_URL",
        "<rezolve-azure-ml-endpoint>",
    )
    monkeypatch.setenv("REZOLVE_AZURE_ML_API_KEY", "azure-secret")
    url, key = resolve_llm_endpoint(
        "Rezolve-Toolcalling-M-V1-Azure",
        "rezolve-azure:rezolve-oss-20b-ft",
        default_base_url="https://default/v1",
        default_api_key="default-key",
    )
    assert url == (
        "<rezolve-azure-ml-endpoint>/v1"
    )
    assert key == "azure-secret"


def test_resolve_llm_endpoint_rezolve_azure_primary_api_key_fallback(
    _clean_provider_env, monkeypatch,
):
    monkeypatch.setenv(
        "REZOLVE_AZURE_ML_URL",
        "<rezolve-azure-ml-endpoint>",
    )
    monkeypatch.setenv("Primary_API_Key", "primary-secret")
    url, key = resolve_llm_endpoint(
        "Rezolve-Toolcalling-M-V1-Azure",
        "rezolve-azure:rezolve-oss-20b-ft",
        default_base_url="https://default/v1",
        default_api_key="default-key",
    )
    assert url.endswith("/v1")
    assert key == "primary-secret"


def test_resolve_llm_endpoint_rezolve_azure_missing_key_raises(
    _clean_provider_env, monkeypatch,
):
    """Must not silently inherit the agent API key."""
    monkeypatch.setenv(
        "REZOLVE_AZURE_ML_URL",
        "<rezolve-azure-ml-endpoint>",
    )
    with pytest.raises(RuntimeError, match="REZOLVE_AZURE_ML_API_KEY"):
        resolve_llm_endpoint(
            "Rezolve-Toolcalling-M-V1-Azure",
            "rezolve-azure:rezolve-oss-20b-ft",
            default_base_url="https://default/v1",
            default_api_key="default-key",
        )


def test_resolve_llm_endpoint_rezolve_azure_missing_url_raises(_clean_provider_env, monkeypatch):
    """rezolve-azure:* must not fall back to the garden URL."""
    monkeypatch.setenv("REZOLVE_MODEL_GARDEN_URL", "https://garden.example")
    with pytest.raises(RuntimeError, match="REZOLVE_AZURE_ML_URL"):
        resolve_llm_endpoint(
            "Rezolve-Toolcalling-M-V1-Azure",
            "rezolve-azure:rezolve-oss-20b-ft",
            default_base_url="https://default/v1",
            default_api_key="default-key",
        )


def test_resolve_llm_endpoint_aion(_clean_provider_env, monkeypatch):
    monkeypatch.setenv("AION_API_KEY", "aion-secret")
    url, key = resolve_llm_endpoint("Aion", "aion:fooModel",
                                    default_base_url="https://default/v1",
                                    default_api_key="default-key")
    assert url == "https://llms.testflight-aion.xyz/v1"
    assert key == "aion-secret"


def test_resolve_llm_endpoint_aion_endpoint_alias_and_v1_append(_clean_provider_env, monkeypatch):
    monkeypatch.setenv("AION_ENDPOINT", "https://aion.example/api")
    url, key = resolve_llm_endpoint("Aion-Custom-Prompts", "aion:fooModel",
                                    default_base_url="https://default/v1",
                                    default_api_key="default-key")
    assert url == "https://aion.example/api/v1"
    assert key == "default-key"

