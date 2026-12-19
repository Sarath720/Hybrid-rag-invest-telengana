import pytest

pytest.importorskip("langchain_text_splitters")
from langchain_core.documents import Document

from rag.chunking import fixed_chunk
from rag.exceptions import IngestionError


def test_fixed_size_and_ids():
    docs = [Document(page_content="a" * 2500, metadata={"page_number": 1})]
    chunks = fixed_chunk(docs, 1000, 100)
    assert all(len(c.page_content) <= 1000 for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))
    assert len(chunks) == 3


def test_invalid_overlap():
    with pytest.raises(IngestionError):
        fixed_chunk([Document(page_content="x")], 100, 100)
