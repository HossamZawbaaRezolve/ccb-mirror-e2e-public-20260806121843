from __future__ import annotations

import argparse
from pathlib import Path
import sys

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm537.config import AppConfig
from llm537.rag_refinement import RAGRefiner
from llm537.search_tool import CatalogSearchTool
from llm537.txtai_index import load_txtai_index

EVAL_QUERIES = [
    "women black skinny jeans",
    "men grey skinny fit jeans",
    "blue distressed jeans machine wash",
    "organic cotton men's jeans",
    "pull on jeans for women",
]


def _top_n_skus(results: list[dict], n: int = 3) -> list[str]:
    return [result.get("sku") for result in results[:n]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RAG refinement quality")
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

    print("RAG refinement offline evaluation")
    print(f"Refinement mode: {'mock' if refiner.mock_mode else 'llm'}")
    for query in EVAL_QUERIES:
        initial = search_tool.search(query=query, top_k=10)
        refined = refiner.refine(query=query, candidates=initial)
        print(f"\nQuery: {query}")
        print(f"  initial_top3={_top_n_skus(initial)}")
        print(f"  refined_top3={_top_n_skus(refined['results'])}")
        print(f"  summary={refined['summary']}")


if __name__ == "__main__":
    main()
