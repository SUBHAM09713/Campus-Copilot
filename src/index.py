"""Build the search index once from the PDFs in docs/, save it, and load it fast.

Usage:  python -m src.index            # reads docs/*.pdf, writes index/
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.chunker import Chunk, chunk_pages
from src.pdf_loader import load_pdf

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
INDEX_DIR = ROOT / "index"


def build(embedder, docs_dir: Path = DOCS_DIR, index_dir: Path = INDEX_DIR,
          chunk_size: int = 180, overlap: int = 40) -> dict:
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {docs_dir}")
    pages, per_doc = [], {}
    for pdf in pdfs:
        doc_pages = load_pdf(pdf.read_bytes(), pdf.name)
        per_doc[pdf.name] = len(doc_pages)
        pages += doc_pages
    chunks = chunk_pages(pages, chunk_size, overlap)
    if not chunks:
        raise ValueError("No text could be extracted. Are the PDFs scanned images?")
    vectors = np.asarray(embedder([c.text for c in chunks]), dtype=np.float32)

    index_dir.mkdir(exist_ok=True)
    (index_dir / "chunks.json").write_text(json.dumps([asdict(c) for c in chunks]))
    np.save(index_dir / "vectors.npy", vectors)
    stats = {"documents": per_doc, "pages_with_text": len(pages), "chunks": len(chunks)}
    (index_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load(index_dir: Path = INDEX_DIR):
    """Return (chunks, vectors, stats), or None if no index has been built yet."""
    if not (index_dir / "chunks.json").exists():
        return None
    chunks = [Chunk(**c) for c in json.loads((index_dir / "chunks.json").read_text())]
    vectors = np.load(index_dir / "vectors.npy")
    stats = json.loads((index_dir / "stats.json").read_text())
    return chunks, vectors, stats


if __name__ == "__main__":
    from src.retriever import SentenceEmbedder
    docs = Path(sys.argv[1]) if len(sys.argv) > 1 else DOCS_DIR
    print(json.dumps(build(SentenceEmbedder(), docs), indent=2))
