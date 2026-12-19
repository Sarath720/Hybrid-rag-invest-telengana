import pytest

pytest.importorskip("faiss")
pytest.importorskip("rank_bm25")
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag.config import Settings
from rag.retrievers import build_hybrid_retriever


def test_hybrid_returns_keyword_match():
    chunks = [
        Document(page_content="Semiconductor MoU signed in Hyderabad", metadata={"chunk_id": 0}),
        Document(page_content="Agriculture exports overview", metadata={"chunk_id": 1}),
        Document(page_content="Renewable energy investments", metadata={"chunk_id": 2}),
    ]
    store = FAISS.from_documents(chunks, DeterministicFakeEmbedding(size=32))
    retriever = build_hybrid_retriever(store, chunks, Settings(top_k=2))
    docs = retriever.invoke("Semiconductor")
    assert any("Semiconductor" in d.page_content for d in docs)
