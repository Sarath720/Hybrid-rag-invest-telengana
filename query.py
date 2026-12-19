"""Query pipeline CLI: hybrid retrieval + answer generation."""
from __future__ import annotations

import argparse
import logging
import sys

from rag.chain import HybridRAG
from rag.config import get_settings
from rag.exceptions import RAGError
from rag.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="Ask the Invest Telangana 2026 report")
    parser.add_argument("question", help="Your question")
    args = parser.parse_args(argv)
    try:
        rag = HybridRAG.from_settings(get_settings())
        result = rag.ask(args.question)
    except RAGError as exc:
        logger.error("%s", exc)
        return 1
    print(result.answer)
    for d in result.sources:
        print(f"  - {d.metadata.get('source')} p.{d.metadata.get('page_number')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
