"""Data ingestion pipeline: PDF -> fixed chunks -> embeddings -> FAISS + chunk store."""
from __future__ import annotations

import logging
import sys

from rag.chunking import fixed_chunk
from rag.config import Settings, get_settings
from rag.embeddings import get_embeddings
from rag.exceptions import RAGError
from rag.loader import load_pdf
from rag.logging_utils import setup_logging
from rag.vectorstore import build_index

logger = logging.getLogger(__name__)


def run_ingest(settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    docs = load_pdf(settings)
    chunks = fixed_chunk(docs, settings.chunk_size, settings.chunk_overlap)
    build_index(chunks, get_embeddings(settings), settings)
    return len(chunks)


def main() -> int:
    setup_logging()
    try:
        n = run_ingest()
    except RAGError as exc:
        logger.error("Ingestion failed: %s", exc)
        return 1
    print(f"Ingestion complete: {n} chunks indexed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
