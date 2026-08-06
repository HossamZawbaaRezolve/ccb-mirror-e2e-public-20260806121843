"""
LLM-537 open-source retrieval stack implementation.
"""

from .agent_runtime import TOOL_SCHEMAS, PURE_LLM_SYSTEM_PROMPT
from .config import AppConfig
from .catalog_schema import ProductDocument, load_products
from .search_tool import CatalogSearchTool
from .rag_refinement import RAGRefiner
from .txtai_index import build_txtai_index, load_txtai_index

__all__ = [
    "AppConfig",
    "CatalogSearchTool",
    "ProductDocument",
    "PURE_LLM_SYSTEM_PROMPT",
    "RAGRefiner",
    "TOOL_SCHEMAS",
    "build_txtai_index",
    "load_products",
    "load_txtai_index",
]
