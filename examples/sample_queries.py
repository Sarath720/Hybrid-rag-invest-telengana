"""Run a few sample questions. Prereq: `python ingest.py`."""
from rag.chain import HybridRAG
from rag.config import get_settings
from rag.exceptions import RAGError

QUESTIONS = [
    "What is the total investment committed at the summit?",
    "Which sectors attracted the most MoUs?",
    "What are the key announcements for Hyderabad?",
]

if __name__ == "__main__":
    try:
        rag = HybridRAG.from_settings(get_settings())
        for q in QUESTIONS:
            res = rag.ask(q)
            print(f"\nQ: {q}\nA: {res.answer}")
    except RAGError as exc:
        print(f"Error: {exc}")
