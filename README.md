# Hybrid RAG Assistant — Invest Telangana Global Summit 2026

Question-answering over the *Invest Telangana Global Summit 2026 Report* using hybrid
retrieval (BM25 + FAISS vector search) built on LangChain, with a Streamlit UI.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # dev: requirements-dev.txt
cp .env.example .env                       # configure LLM (optional)
```
Download `Invest Telangana Global Summit 2026 Report.pdf` from
https://github.com/list-tuple/Dec2026_Internship and put it in `data/`.

## Run
```bash
python ingest.py                    # 1. ingestion: fixed chunking + embeddings + index
python query.py "Which sectors got the most investment?"   # 2. CLI query
streamlit run app.py                # 3. web app   (or: python main.py ui)
```
`LLM_PROVIDER=none` (default) returns the top retrieved passages; set `openai` or `ollama`
in `.env` for generated answers.

## Tests
```bash
pip install -r requirements-dev.txt && pytest
```
See `docs/architecture.md` for design and security notes.
