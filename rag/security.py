"""Security helpers: path confinement, file validation, input sanitisation, hashing."""
from __future__ import annotations

import hashlib
import hmac
import re
from pathlib import Path

from .exceptions import DataValidationError, QueryValidationError

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def resolve_within(base: Path, candidate: Path) -> Path:
    """Resolve ``candidate`` and ensure it stays inside ``base`` (blocks path traversal)."""
    base_r = base.resolve()
    cand_r = candidate.resolve()
    if base_r != cand_r and base_r not in cand_r.parents:
        raise DataValidationError("Path escapes the allowed data directory")
    return cand_r


def validate_pdf(path: Path, base_dir: Path, max_mb: int) -> Path:
    """Check existence, confinement, extension, size and the %PDF magic header."""
    safe = resolve_within(base_dir, path)
    if safe.suffix.lower() != ".pdf":
        raise DataValidationError("Source file must have a .pdf extension")
    if not safe.is_file():
        raise DataValidationError(
            f"PDF not found: {safe.name}. Place it in the data/ directory."
        )
    if safe.stat().st_size > max_mb * 1024 * 1024:
        raise DataValidationError(f"PDF exceeds the {max_mb} MB limit")
    with safe.open("rb") as fh:
        if fh.read(5) != b"%PDF-":
            raise DataValidationError("File is not a valid PDF (bad header)")
    return safe


def sanitize_query(query: str, max_chars: int) -> str:
    """Strip control characters, collapse whitespace and enforce length limits."""
    if not isinstance(query, str):
        raise QueryValidationError("Query must be text")
    cleaned = _CONTROL_CHARS.sub("", query)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise QueryValidationError("Query is empty")
    if len(cleaned) > max_chars:
        raise QueryValidationError(f"Query is too long (max {max_chars} characters)")
    return cleaned


def file_digest(path: Path, key: str = "") -> str:
    """SHA-256 of a file, or HMAC-SHA256 when a signing key is configured."""
    h = hmac.new(key.encode(), digestmod=hashlib.sha256) if key else hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()
