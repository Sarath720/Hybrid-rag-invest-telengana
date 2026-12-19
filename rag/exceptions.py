"""Domain-specific exceptions so callers can handle failures precisely."""


class RAGError(Exception):
    """Base class for all application errors."""


class ConfigError(RAGError):
    """Invalid or missing configuration."""


class DataValidationError(RAGError):
    """Source file failed validation (missing, too large, not a PDF, bad path)."""


class IngestionError(RAGError):
    """Failure while loading, chunking or indexing documents."""


class IndexNotFoundError(RAGError):
    """No saved index exists yet; run ingestion first."""


class IndexIntegrityError(RAGError):
    """Saved index files failed the integrity check."""


class QueryValidationError(RAGError):
    """User query is empty, too long or otherwise invalid."""


class LLMError(RAGError):
    """LLM could not be created or failed to answer."""
