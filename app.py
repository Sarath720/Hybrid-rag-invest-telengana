"""Streamlit UI for the Hybrid RAG assistant."""
from __future__ import annotations

from dataclasses import replace

import streamlit as st

from ingest import run_ingest
from rag.chain import HybridRAG
from rag.config import Settings, get_settings
from rag.exceptions import IndexNotFoundError, RAGError

st.set_page_config(page_title="Invest Telangana 2026 Assistant", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Loading index and models...")
def load_rag(top_k: int, bm25_weight: float) -> HybridRAG:
    settings: Settings = replace(get_settings(), top_k=top_k, bm25_weight=bm25_weight)
    return HybridRAG.from_settings(settings)


def sidebar() -> tuple[int, float]:
    st.sidebar.header("Retrieval settings")
    top_k = st.sidebar.slider("Top-K passages", 1, 10, 4)
    bm25 = st.sidebar.slider("BM25 weight (keyword)", 0.0, 1.0, 0.4, 0.1)
    st.sidebar.caption(f"Vector weight (semantic): {1 - bm25:.1f}")
    if st.sidebar.button("Rebuild index"):
        try:
            with st.spinner("Ingesting PDF..."):
                n = run_ingest()
            load_rag.clear()
            st.sidebar.success(f"Indexed {n} chunks")
        except RAGError as exc:
            st.sidebar.error(str(exc))
    return top_k, bm25


def main() -> None:
    st.title("📊 Invest Telangana Global Summit 2026 Assistant")
    st.caption("Hybrid RAG: BM25 keyword search + FAISS semantic search")
    top_k, bm25 = sidebar()

    try:
        rag = load_rag(top_k, bm25)
    except IndexNotFoundError:
        st.warning("No index yet. Put the PDF in `data/` and click **Rebuild index**.")
        return
    except RAGError as exc:
        st.error(str(exc))
        return

    question = st.chat_input("Ask about the summit report...")
    if not question:
        return
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching..."):
                result = rag.ask(question)
        except RAGError as exc:
            st.error(str(exc))
            return
        st.markdown(result.answer)
        if result.sources:
            with st.expander(f"Sources ({len(result.sources)})"):
                for d in result.sources:
                    st.markdown(f"**{d.metadata.get('source')} — page {d.metadata.get('page_number')}**")
                    st.text(d.page_content)  # st.text: never renders untrusted HTML/markdown


main()
