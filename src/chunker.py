"""Split pages into overlapping chunks.

Why chunk? The LLM can only read a limited amount of text per question, and
retrieval works better on small focused pieces than on whole pages.
Why overlap? So a sentence cut at a chunk boundary still appears whole in
the next chunk.
"""

from dataclasses import dataclass

from src.pdf_loader import Page


@dataclass
class Chunk:
    id: int
    source: str
    page: int
    text: str


def chunk_pages(pages: list[Page], size: int = 180, overlap: int = 40) -> list[Chunk]:
    """size and overlap are in words (~1.3 tokens per word)."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks = []
    for page in pages:
        words = page.text.split()
        start = 0
        while start < len(words):
            piece = words[start:start + size]
            chunks.append(Chunk(len(chunks), page.source, page.number, " ".join(piece)))
            if start + size >= len(words):
                break
            start += size - overlap
    return chunks
