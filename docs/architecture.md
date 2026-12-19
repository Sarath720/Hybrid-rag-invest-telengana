# Architecture

```
PDF --validate--> PyPDFLoader --> CharacterTextSplitter(separator="", fixed size+overlap)
    --> HuggingFaceEmbeddings --> FAISS  (+ chunks.json, manifest.json with digests)

Question --sanitize--> EnsembleRetriever[BM25Retriever, FAISS retriever] (weighted RRF)
         --> ChatPromptTemplate | ChatModel | StrOutputParser --> answer + page citations
```

| Module | Responsibility |
|---|---|
| `rag/config.py` | Validated env-based settings; secrets hidden from repr |
| `rag/security.py` | Path confinement, PDF validation, query sanitising, HMAC/SHA digests |
| `rag/loader.py` | PDF -> Documents |
| `rag/chunking.py` | Fixed-size chunking |
| `rag/vectorstore.py` | Build / integrity-verified load of FAISS + chunk store |
| `rag/retrievers.py` | Hybrid BM25 + vector retriever |
| `rag/chain.py` | LCEL QA chain, prompt-injection-aware prompt |
| `ingest.py` / `query.py` / `app.py` | Ingestion CLI / query CLI / Streamlit UI |

## Security notes
- FAISS `load_local` needs pickle deserialisation; digests are verified first (set
  `INDEX_SIGNING_KEY` to make them HMAC-signed so an attacker with write access can't re-sign).
- Chunks are stored as JSON, not pickle. API keys only via environment / `.env`.
- Retrieved text is treated as untrusted in the prompt; UI renders sources with `st.text`.
