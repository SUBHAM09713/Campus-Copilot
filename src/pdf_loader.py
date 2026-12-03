"""Extract text from PDFs, page by page, so answers can cite page numbers."""

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class Page:
    source: str   # file name
    number: int   # 1-based page number
    text: str


def _tidy(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)     # join words split across lines: "learn-\ning"
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def load_pdf(data: bytes, name: str = "document.pdf") -> list[Page]:
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = _tidy(page.extract_text() or "")
        if text:          # scanned pages have no text layer and come back empty
            pages.append(Page(name, i, text))
    return pages
