"""Fixed-size chunking."""
from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

from .exceptions import IngestionError

logger = logging.getLogger(__name__)


def fixed_chunk(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split documents into fixed-size character chunks with constant overlap.

    ``separator=""`` makes CharacterTextSplitter cut strictly by length (true fixed chunking).
    """
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise IngestionError("Invalid chunk settings: need 0 <= overlap < size")
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    logger.info("Created %d chunks (size=%d, overlap=%d)", len(chunks), chunk_size, chunk_overlap)
    return chunks
