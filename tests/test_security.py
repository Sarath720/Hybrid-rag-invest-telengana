from pathlib import Path

import pytest

from rag.exceptions import DataValidationError, QueryValidationError
from rag.security import resolve_within, sanitize_query, validate_pdf


def test_sanitize_strips_control_and_whitespace():
    assert sanitize_query("  hi\x00   there \n", 50) == "hi there"


@pytest.mark.parametrize("bad", ["", "   ", "x" * 600])
def test_sanitize_rejects(bad):
    with pytest.raises(QueryValidationError):
        sanitize_query(bad, 500)


def test_path_traversal_blocked(tmp_path: Path):
    with pytest.raises(DataValidationError):
        resolve_within(tmp_path, tmp_path / ".." / "etc" / "passwd")


def test_validate_pdf_rejects_fake_pdf(tmp_path: Path):
    f = tmp_path / "a.pdf"
    f.write_bytes(b"not a pdf")
    with pytest.raises(DataValidationError):
        validate_pdf(f, tmp_path, 5)


def test_validate_pdf_accepts_header(tmp_path: Path):
    f = tmp_path / "a.pdf"
    f.write_bytes(b"%PDF-1.4 test")
    assert validate_pdf(f, tmp_path, 5) == f.resolve()
