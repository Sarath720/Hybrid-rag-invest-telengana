"""Embedding model factory (local HuggingFace model, no API key required)."""
from __future__ import annotations

from langchain_core.embeddings import Embeddings

from .config import Settings
from .exceptions import IngestionError


def get_embeddings(settings: Settings) -> Embeddings:
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        raise IngestionError(f"Could not load embedding model: {exc}") from exc
