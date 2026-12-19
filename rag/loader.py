"""PDF loading with validation."""
from __future__ import annotations

import logging

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from .config import Settings
from .exceptions import IngestionError
from .security import validate_pdf

logger = logging.getLogger(__name__)


def load_pdf(settings: Settings) -> list[Document]:
    """Load the report PDF page-by-page as LangChain Documents."""
    path = validate_pdf(settings.pdf_path, settings.data_dir, settings.max_pdf_mb)
    try:
        pages = PyPDFLoader(str(path)).load()
    except Exception as exc:  # pypdf raises many types for malformed files
        raise IngestionError(f"Could not parse PDF: {exc}") from exc

    docs = []
    for page in pages:
        text = page.page_content.strip()
        if not text:
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.name,  # basename only: no local paths leaked to the UI
                    "page_number": int(page.metadata.get("page", 0)) + 1,
                },
            )
        )
    if not docs:
        raise IngestionError("PDF contains no extractable text (scanned image PDF?)")
    logger.info("Loaded %d non-empty pages from %s", len(docs), path.name)
    return docs
