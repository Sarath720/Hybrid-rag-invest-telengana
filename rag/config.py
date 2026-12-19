"""Centralised, validated configuration. Secrets come only from the environment."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from .exceptions import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

VALID_PROVIDERS = {"none", "openai", "ollama"}


def _get_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if not lo <= value <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


def _get_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if not lo <= value <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    data_dir: Path = PROJECT_ROOT / "data"
    pdf_name: str = "Invest Telangana Global Summit 2026 Report.pdf"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 4
    bm25_weight: float = 0.4
    llm_provider: str = "none"
    llm_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    max_query_chars: int = 500
    max_pdf_mb: int = 50
    # repr=False keeps secrets out of logs / tracebacks
    openai_api_key: str = field(default="", repr=False)
    index_signing_key: str = field(default="", repr=False)

    @property
    def pdf_path(self) -> Path:
        return self.data_dir / self.pdf_name

    @property
    def vector_weight(self) -> float:
        return round(1.0 - self.bm25_weight, 4)

    def validate(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.llm_provider not in VALID_PROVIDERS:
            raise ConfigError(f"LLM_PROVIDER must be one of {sorted(VALID_PROVIDERS)}")
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ConfigError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        if not 0.0 <= self.bm25_weight <= 1.0:
            raise ConfigError("BM25_WEIGHT must be between 0 and 1")
        return self


def get_settings() -> Settings:
    """Build Settings from environment variables with validation."""
    return Settings(
        embedding_model=os.getenv("EMBEDDING_MODEL", Settings.embedding_model),
        chunk_size=_get_int("CHUNK_SIZE", 800, 100, 8000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 100, 0, 4000),
        top_k=_get_int("TOP_K", 4, 1, 20),
        bm25_weight=_get_float("BM25_WEIGHT", 0.4, 0.0, 1.0),
        llm_provider=os.getenv("LLM_PROVIDER", "none").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        index_signing_key=os.getenv("INDEX_SIGNING_KEY", ""),
    ).validate()
