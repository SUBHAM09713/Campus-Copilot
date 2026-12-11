"""Tests with generated PDFs, a fake embedder and a fake LLM (no API key, no downloads)."""

import io
import json
import zlib

import numpy as np
import pytest
from reportlab.pdfgen import canvas

from src import feedback, index
from src.assistant import NOT_FOUND, Answer, CampusAssistant, build_messages
from src.retriever import Retriever, tokenize

REGULATIONS = [
    "Attendance. A student must have a minimum of 75 percent attendance in each course "
    "to be eligible to write the semester end examination.",
    "Grading. The CGPA is the credit weighted average of the grade points of all courses "
    "registered by the student.",
]
SYLLABUS = ["Machine Learning course covers regression, decision trees and neural networks."]


def make_pdf(pages) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text in pages:
        t = c.beginText(40, 800)
        for i in range(0, len(text), 80):
            t.textLine(text[i:i + 80])
        c.drawText(t)
        c.showPage()
    c.save()
    return buf.getvalue()


def fake_embedder(texts, dim=256):
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for r, text in enumerate(texts):
        for w in tokenize(text):
            out[r, zlib.crc32(w.encode()) % dim] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-8)


class FakeLLM:
    def __init__(self, reply="Minimum 75 percent attendance [1]."):
        self.reply, self.last = reply, None

    def __call__(self, messages):
        self.last = messages
        return self.reply


@pytest.fixture
def built(tmp_path):
    docs, idx = tmp_path / "docs", tmp_path / "index"
    docs.mkdir()
    (docs / "regulations.pdf").write_bytes(make_pdf(REGULATIONS))
    (docs / "syllabus.pdf").write_bytes(make_pdf(SYLLABUS))
    stats = index.build(fake_embedder, docs, idx)
    return idx, stats


def test_index_build_and_load(built):
    idx, stats = built
    assert stats["documents"] == {"regulations.pdf": 2, "syllabus.pdf": 1}
    chunks, vectors, loaded_stats = index.load(idx)
    assert len(chunks) == vectors.shape[0] == stats["chunks"]
    assert loaded_stats == stats


def test_missing_index_and_docs(tmp_path):
    assert index.load(tmp_path) is None
    with pytest.raises(FileNotFoundError):
        index.build(fake_embedder, tmp_path, tmp_path / "idx")


def test_retrieval_finds_right_document_and_page(built):
    chunks, vectors, _ = index.load(built[0])
    r = Retriever(chunks, fake_embedder, vectors)
    top = r.search("minimum attendance to write the examination", k=1)[0]
    assert (top.source, top.page) == ("regulations.pdf", 1)
    top = r.search("how is CGPA calculated grade points", k=1)[0]
    assert (top.source, top.page) == ("regulations.pdf", 2)


def test_assistant_cites_only_used_sources(built):
    chunks, vectors, _ = index.load(built[0])
    llm = FakeLLM()
    ans = CampusAssistant(Retriever(chunks, fake_embedder, vectors), llm, k=3).ask("attendance rule?")
    assert ans.found and len(ans.sources) == 1
    assert "regulations.pdf, page 1" in llm.last[-1]["content"]
    assert NOT_FOUND in llm.last[0]["content"]


def test_not_found_answer():
    assert not Answer(NOT_FOUND).found


def test_history_is_trimmed():
    hist = [{"role": "user", "content": str(i)} for i in range(10)]
    msgs = build_messages("q", [], hist)
    assert len(msgs) == 1 + 4 + 1


def test_feedback_log_and_summary(tmp_path):
    log = tmp_path / "f.csv"
    feedback.log("alice-session", "Attendance rule?", True, path=log)
    feedback.log("alice-session", "Attendance rule?", True, rating="up", path=log)
    feedback.log("bob-session", "Hostel fees?", False, path=log)
    s = feedback.summary(log)
    assert s["questions"] == 2 and s["users (sessions)"] == 2
    assert s["thumbs up"] == 1 and s["answered from documents"] == "50%"
    assert "alice" not in log.read_text()          # session ids are hashed


def test_evaluate(built, tmp_path):
    from src.evaluate import main
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"question": "attendance examination", "source": "regulations.pdf", "page": 1},
                             {"question": "neural networks regression", "source": "syllabus.pdf", "page": 1}]))
    res = main(str(q), embedder=fake_embedder, index_dir=built[0])
    assert res["hybrid"]["hit@1"] == 1.0


def test_quoted_answers_without_llm(built):
    chunks, vectors, _ = index.load(built[0])
    bot = CampusAssistant(Retriever(chunks, fake_embedder, vectors), llm=None, k=3)
    assert bot.mode == "quotes"
    ans = bot.ask("minimum attendance percent to write the semester end examination")
    assert ans.found and "75 percent" in ans.text and "[" in ans.text
    assert any(c.source == "regulations.pdf" for c in ans.sources)


def test_quoted_answers_refuse_unrelated_questions(built):
    chunks, vectors, _ = index.load(built[0])
    bot = CampusAssistant(Retriever(chunks, fake_embedder, vectors), llm=None, k=3)
    assert not bot.ask("zebra quantum volcano").found


def test_split_sentences_drops_banner_and_keeps_numbered_rules():
    from src.assistant import split_sentences
    text = ("FICTIONAL SAMPLE DOCUMENT - X - for demonstration only 1.1 A student must attend "
            "75% of classes. 1.2 A student below 65% is detained in that course.")
    s = split_sentences(text)
    assert s[0].startswith("1.1 A student") and s[1].startswith("1.2 A student")


def test_split_sentences_keeps_rupee_amounts_whole():
    from src.assistant import split_sentences
    s = split_sentences("1.2 A late fee of Rs. 100 per day is charged after the due date. 1.3 Fees are paid online.")
    assert s[0] == "1.2 A late fee of Rs. 100 per day is charged after the due date."
