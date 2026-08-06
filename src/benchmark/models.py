"""Model registry and resolution helpers."""

from __future__ import annotations

MODEL_REGISTRY: dict[str, str] = {
    "gpt-oss-20B": "deepinfra:openai/gpt-oss-20b",
    "gpt-oss-120B": "nebius:openai/gpt-oss-120b",
    "Qwen3-30B": "nebius:Qwen/Qwen3-30B-A3B-Instruct-2507",
    "Kimi-K2.5": "deepinfra:moonshotai/Kimi-K2.5",
    "Kimi-K2.5-Nebius": "nebius:moonshotai/Kimi-K2.5",
    "Aion": "rezolve-aion-gpt-oss-20b-r4-2e",
    "Aion-Custom-Prompts": "rezolve-aion-gpt-oss-20b-r4-2e",
    "Gemma4-31B": "deepinfra:google/gemma-4-31b-it",
    "Gemma4-31B-Rezolve": "rezolve:rezolve-gemma4-31b",
    "Gemma-4-31B-Rezolve": "rezolve:rezolve-general-conversational-l-v2-preview",
    "Kimi-K2.6": "nebius:moonshotai/Kimi-K2.6",
    "Kimi-K2.6-Rezolve": "rezolve:rezolve-kimi-k26",
    "Rezolve-Toolcalling-M-V1": "rezolve:rezolve-oss-20b-ft",
    # Same checkpoint as M-V1, but a distinct provider prefix so routing uses
    # REZOLVE_AZURE_ML_* (not the shared garden URL).
    "Rezolve-Toolcalling-M-V1-Azure": "rezolve-azure:rezolve-oss-20b-ft",
    "Rezolve-Toolcalling-L-V1": "rezolve:rezolve-general-toolcalling-l-v1",
    "Rezolve-Omni-Toolcalling-L-V1": "rezolve:rezolve-omni-toolcalling-l-v1",
    "Rezolve-Conversational-M-V1": "rezolve:rezolve-general-conversational-m-v1",
    "Rezolve-Conversational-L-V1": "rezolve:rezolve-general-conversational-l-v1",
    "Gemma-3-27B": "nebius:google/gemma-3-27b-it",
    "Gemma-4-26B-A4B": "siliconflow:google/gemma-4-26B-A4B-it",
    "Gemma-4-26B-A4B-Rezolve": "rezolve:rezolve-general-conversational-m-v2-preview",
    "Qwen3.5-35B-A3B": "dashscope:qwen3.5-35b-a3b",
    "Qwen3.5-27B": "dashscope:qwen3.5-27b",
    "Qwen3-32B": "nebius:Qwen/Qwen3-32B",
    "Qwen3.5-122B-A10B": "dashscope:qwen3.5-122b-a10b",
    "Qwen3.5-122B-A10B-Rezolve": "rezolve:rezolve-qwen3.5-122b-a10b",
    # DeepInfra variants of the above (kept for the original _incomplete cohort)
    "Qwen3.5-35B-A3B-DI": "deepinfra:Qwen/Qwen3.5-35B-A3B",
    "Qwen3.5-27B-DI": "deepinfra:Qwen/Qwen3.5-27B",
    "Qwen3.5-122B-A10B-DI": "deepinfra:Qwen/Qwen3.5-122B-A10B",
}


def resolve_model(model_key: str) -> tuple[str, str]:
    """Return (model_tag, model_id) from a registry key or raw model id."""
    if model_key in MODEL_REGISTRY:
        return model_key, MODEL_REGISTRY[model_key]
    tag = model_key.replace("/", "_").replace(":", "_").replace(" ", "_")
    return tag, model_key
