from __future__ import annotations

"""
Drop-in adapter layer for the internal dataset-generation pipeline AssistantAgent wiring.

This module keeps an integration-friendly boundary:
- accepts a plain user message
- runs catalog search + RAG refinement
- returns assistant text and tool traces

When the internal benchmarks repo source is available, wrap this adapter with the project-specific
AssistantAgent interface (constructor signature and return payload can be mapped there).
"""

from pathlib import Path
import sys

from dotenv import load_dotenv

def _ensure_src_on_path(project_root: Path) -> None:
    src = project_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

def build_adapter(project_root: Path):
    _ensure_src_on_path(project_root)
    load_dotenv(project_root / ".env")
    from llm537.agent_runtime import (
        DatasetGenerationAssistantAgentAdapter,
        PureLLMAssistantAgent,
        ToolTraceLogger,
    )
    from llm537.config import AppConfig
    from llm537.rag_refinement import RAGRefiner
    from llm537.search_tool import CatalogSearchTool
    from llm537.txtai_index import load_txtai_index

    config = AppConfig.from_env(project_root=project_root)

    embeddings = load_txtai_index(config)
    search_tool = CatalogSearchTool.from_files(
        embeddings=embeddings, metadata_path=config.paths.metadata_path
    )
    refiner = RAGRefiner(llm_config=config.llm, mock_mode=not bool(config.llm.api_key))
    runtime_agent = PureLLMAssistantAgent(
        llm_config=config.llm,
        search_tool=search_tool,
        refiner=refiner,
        trace_logger=ToolTraceLogger(config.paths.trace_path),
    )
    return DatasetGenerationAssistantAgentAdapter(runtime_agent)
