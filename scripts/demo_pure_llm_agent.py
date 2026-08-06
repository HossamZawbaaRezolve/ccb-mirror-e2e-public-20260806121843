from __future__ import annotations

import argparse
from pathlib import Path
import sys

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm537.agent_runtime import (
    DatasetGenerationAssistantAgentAdapter,
    PureLLMAssistantAgent,
    ToolTraceLogger,
)
from llm537.config import AppConfig
from llm537.rag_refinement import RAGRefiner
from llm537.search_tool import CatalogSearchTool
from llm537.txtai_index import load_txtai_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pure-LLM agent demo")
    parser.add_argument("--env-file", type=str, default=".env", help="Path to dotenv file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv(args.env_file)
    config = AppConfig.from_env(project_root=PROJECT_ROOT)

    embeddings = load_txtai_index(config)
    search_tool = CatalogSearchTool.from_files(
        embeddings=embeddings, metadata_path=config.paths.metadata_path
    )
    refiner = RAGRefiner(llm_config=config.llm, mock_mode=not bool(config.llm.api_key))
    runtime_agent = PureLLMAssistantAgent(
        llm_config=config.llm,
        search_tool=search_tool,
        refiner=refiner,
        trace_logger=ToolTraceLogger(path=config.paths.trace_path),
    )

    adapter = DatasetGenerationAssistantAgentAdapter(runtime_agent=runtime_agent)
    query = "Find me black skinny jeans for women under 90 dollars"
    response = adapter.respond(query)

    print("User:", query)
    print("\nAssistant:")
    print(response["assistant_message"])
    print("\nRefinement summary:")
    print(response["refinement_summary"])
    print(f"\nTool traces written to: {config.paths.trace_path}")


if __name__ == "__main__":
    main()
