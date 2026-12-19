"""Hybrid retrieval: BM25 (keyword) + FAISS (semantic) fused with weighted Reciprocal Rank Fusion."""
from collections import defaultdict

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from .config import Settings
from .exceptions import RAGError


class WeightedRRFRetriever(BaseRetriever):
    """Merges several retrievers' rankings using weighted Reciprocal Rank Fusion."""

    retrievers: list[BaseRetriever]
    weights: list[float]
    top_k: int = 4
    rrf_c: int = 60

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        scores: dict = defaultdict(float)
        docs: dict = {}
        for retriever, weight in zip(self.retrievers, self.weights):
            results = retriever.invoke(query, config={"callbacks": run_manager.get_child()})
            for rank, doc in enumerate(results, start=1):
                key = doc.metadata.get("chunk_id", doc.page_content)
                scores[key] += weight / (self.rrf_c + rank)
                docs.setdefault(key, doc)
        ranked = sorted(scores, key=scores.get, reverse=True)
        return [docs[k] for k in ranked[: self.top_k]]


def build_hybrid_retriever(
    store: FAISS, chunks: list[Document], settings: Settings
) -> BaseRetriever:
    if not chunks:
        raise RAGError("Cannot build retriever: no chunks available")
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = settings.top_k
    dense = store.as_retriever(search_type="similarity", search_kwargs={"k": settings.top_k})
    return WeightedRRFRetriever(
        retrievers=[bm25, dense],
        weights=[settings.bm25_weight, settings.vector_weight],
        top_k=settings.top_k,
    )