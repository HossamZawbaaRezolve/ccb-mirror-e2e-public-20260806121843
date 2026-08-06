from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm537.catalog_schema import load_products
from llm537.config import AppConfig
from llm537.txtai_index import build_txtai_index, write_catalog_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build txtai index for Amazon jeans feed")
    parser.add_argument("--limit", type=int, default=None, help="Optional product limit for quick runs")
    parser.add_argument("--env-file", type=str, default=".env", help="Path to dotenv file")
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Rewrite catalog-metadata.json from the current schema without re-embedding",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv(args.env_file)

    config = AppConfig.from_env(project_root=PROJECT_ROOT)
    products = load_products(config.paths.feed_json_path, limit=args.limit)
    if args.metadata_only:
        path = write_catalog_metadata(products, config.paths.metadata_path)
        print("catalog metadata refresh completed")
        print(f"- feed_size: {len(products)}")
        print(f"- metadata_path: {path}")
        return

    settings = build_txtai_index(products=products, app_config=config)

    print("txtai index build completed")
    print(f"- feed_size: {settings['feed_size']}")
    print(f"- index_path: {settings['index_path']}")
    print(f"- metadata_path: {settings['metadata_path']}")
    print(f"- settings_path: {config.paths.settings_path}")


if __name__ == "__main__":
    main()
