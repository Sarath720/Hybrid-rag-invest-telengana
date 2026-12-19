"""Build, persist and safely reload the FAISS index plus the chunk store used by BM25.

FAISS.load_local unpickles data, which is unsafe on untrusted files. We therefore verify
file digests (optionally HMAC-signed via INDEX_SIGNING_KEY) *before* enabling deserialization,
and store chunks as JSON (never pickle).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .config import Settings
from .exceptions import IndexIntegrityError, IndexNotFoundError, IngestionError
from .security import file_digest

logger = logging.getLogger(__name__)

INDEX_FILES = ("index.faiss", "index.pkl", "chunks.json")
MANIFEST = "manifest.json"


def build_index(chunks: list[Document], embeddings: Embeddings, settings: Settings) -> Path:
    if not chunks:
        raise IngestionError("No chunks to index")
    out = settings.index_dir
    try:
        out.mkdir(parents=True, exist_ok=True)
        store = FAISS.from_documents(chunks, embeddings)
        store.save_local(str(out))
        (out / "chunks.json").write_text(
            json.dumps(
                [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        manifest = {
            "embedding_model": settings.embedding_model,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "num_chunks": len(chunks),
            "digests": {n: file_digest(out / n, settings.index_signing_key) for n in INDEX_FILES},
        }
        (out / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    except OSError as exc:
        raise IngestionError(f"Could not write index: {exc}") from exc
    logger.info("Index saved to %s (%d chunks)", out, len(chunks))
    return out


def _verify(settings: Settings) -> dict:
    idx = settings.index_dir
    manifest_path = idx / MANIFEST
    if not manifest_path.is_file():
        raise IndexNotFoundError("No index found. Run `python ingest.py` first.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IndexIntegrityError("Index manifest is unreadable") from exc
    for name in INDEX_FILES:
        path = idx / name
        if not path.is_file():
            raise IndexNotFoundError(f"Index file missing: {name}. Re-run ingestion.")
        expected = manifest.get("digests", {}).get(name, "")
        actual = file_digest(path, settings.index_signing_key)
        if not expected or expected != actual:
            raise IndexIntegrityError(f"Integrity check failed for {name}; refusing to load")
    return manifest


def load_index(embeddings: Embeddings, settings: Settings) -> tuple[FAISS, list[Document]]:
    """Return (FAISS store, chunks) after verifying integrity."""
    manifest = _verify(settings)
    if manifest.get("embedding_model") != settings.embedding_model:
        raise IndexIntegrityError(
            "Index was built with a different embedding model; re-run ingestion."
        )
    try:
        # Safe only because digests were verified above.
        store = FAISS.load_local(
            str(settings.index_dir), embeddings, allow_dangerous_deserialization=True
        )
        raw = json.loads((settings.index_dir / "chunks.json").read_text(encoding="utf-8"))
        chunks = [Document(page_content=r["page_content"], metadata=r["metadata"]) for r in raw]
    except (OSError, ValueError, KeyError) as exc:
        raise IndexIntegrityError(f"Failed to load index: {exc}") from exc
    return store, chunks
