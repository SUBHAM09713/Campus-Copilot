"""How good is retrieval? For each test question, is the right document page among
the top-k passages? Compares vector, BM25 and hybrid search on the saved index.

Usage:  python -m src.evaluate eval/questions.json
questions.json: [{"question": "...", "source": "regulations.pdf", "page": 12}, ...]
"""

import json
import sys
from pathlib import Path

from src import index
from src.retriever import Retriever, SentenceEmbedder


def hit_rate(retriever, questions, method, k):
    hits = sum(any(c.source == q["source"] and c.page == q["page"]
                   for c in retriever.search(q["question"], k, method))
               for q in questions)
    return hits / len(questions)


def main(questions_path: str, embedder=None, index_dir=index.INDEX_DIR):
    questions = json.loads(Path(questions_path).read_text())
    embedder = embedder or SentenceEmbedder()
    chunks, vectors, _ = index.load(index_dir)
    retriever = Retriever(chunks, embedder, vectors)
    results = {m: {f"hit@{k}": round(hit_rate(retriever, questions, m, k), 3) for k in (1, 3, 5)}
               for m in ("vector", "bm25", "hybrid")}
    print(f"{len(questions)} questions, {len(chunks)} chunks")
    for m, r in results.items():
        print(f"{m:8s} {r}")
    return results


if __name__ == "__main__":
    main(sys.argv[1])
