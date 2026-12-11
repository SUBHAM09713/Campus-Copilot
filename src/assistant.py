"""The campus assistant: retrieve passages, ask the LLM, return an answer with sources."""

import os
import re
from dataclasses import dataclass, field

import numpy as np

from src.chunker import Chunk
from src.retriever import Retriever

DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
COLLEGE_NAME = os.environ.get("COLLEGE_NAME", "Sample Institute of Technology")
NOT_FOUND = "I couldn't find that in the college documents I have."


def system_prompt(college: str = COLLEGE_NAME) -> str:
    return f"""You are Campus Copilot, helping students of {college} understand
the college's official documents: academic regulations, syllabus, fees, hostel rules, circulars.

Rules:
- Answer ONLY from the numbered context passages. Never use outside knowledge or guess.
- Cite the passages you used like [1] or [2][3] right after the sentence they support.
- If the answer is not in the context, reply exactly: "{NOT_FOUND}"
- If the question is not about the college (e.g. general chat, homework, coding help), say you
  can only answer questions about the college documents.
- Numbers, dates, percentages and rules must be copied exactly as written in the context.
- Be short and clear. Use bullet points for lists or steps."""


SYSTEM = system_prompt()


@dataclass
class Answer:
    text: str
    sources: list[Chunk] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return NOT_FOUND not in self.text


def build_messages(question: str, passages: list[Chunk], history: list[dict] | None = None,
                   college: str = COLLEGE_NAME) -> list[dict]:
    context = "\n\n".join(f"[{i}] ({c.source}, page {c.page})\n{c.text}"
                          for i, c in enumerate(passages, start=1))
    messages = [{"role": "system", "content": system_prompt(college)}]
    messages += (history or [])[-4:]   # short memory for follow-up questions
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    return messages


class GroqLLM:
    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        from groq import Groq
        self.client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))
        self.model = model

    def __call__(self, messages: list[dict]) -> str:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.1, max_tokens=600)
        return resp.choices[0].message.content.strip()


ABBREV = re.compile(r"\b(?:Rs|No|Dr|Mr|Ms|Prof|approx|e\.g|i\.e)\. ")
BANNER = re.compile(r"FICTIONAL SAMPLE DOCUMENT.*?demonstration only\s*", re.I)


def split_sentences(text: str) -> list[str]:
    """Split a passage into sentences / numbered rules ("1.2 A student ...")."""
    text = BANNER.sub("", text)
    text = ABBREV.sub(lambda m: m.group(0).replace(". ", ".\x00"), text)   # "Rs. 100" is not a sentence end
    parts = re.split(r"(?<=[.!?])\s+(?=\d+(?:\.\d+)*\s|[A-Z(])", text)
    return [p.replace("\x00", " ").strip() for p in parts if len(p.split()) >= 4]


class ExtractiveAnswerer:
    """Key-free answers: pick the sentences from the top passages that are closest in meaning
    to the question and quote them word for word, with [n] citations. No text is generated,
    so it cannot invent rules or numbers, but it also cannot combine or rephrase them."""

    def __init__(self, embedder, min_similarity: float = 0.40, max_sentences: int = 2,
                 passages_used: int = 3):
        self.embed, self.min_sim = embedder, min_similarity
        self.max_sentences, self.passages_used = max_sentences, passages_used

    def answer(self, question: str, passages: list[Chunk]) -> str:
        cands = [(n, s) for n, c in enumerate(passages[: self.passages_used], start=1)
                 for s in split_sentences(c.text)]
        if not cands:
            return NOT_FOUND
        vecs = np.asarray(self.embed([question] + [s for _, s in cands]), dtype=np.float32)
        sims = vecs[1:] @ vecs[0]
        order = np.argsort(-sims)
        best = float(sims[order[0]])
        if best < self.min_sim:
            return NOT_FOUND
        keep = [i for i in order[: self.max_sentences] if sims[i] >= best - 0.08]
        keep.sort()                                   # keep the document's own order
        return "\n\n".join(f"{cands[i][1]} [{cands[i][0]}]" for i in keep)


class CampusAssistant:
    """llm: a function messages -> text (e.g. GroqLLM), or None to use quoted-sentence answers."""

    def __init__(self, retriever: Retriever, llm=None, k: int = 5, college: str = COLLEGE_NAME):
        self.retriever, self.llm, self.k, self.college = retriever, llm, k, college
        self.extractive = None if llm is not None else ExtractiveAnswerer(retriever.embed)

    @property
    def mode(self) -> str:
        return "llm" if self.llm is not None else "quotes"

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        passages = self.retriever.search(question, k=self.k, method="hybrid")
        if self.llm is None:
            text = self.extractive.answer(question, passages)
        else:
            text = self.llm(build_messages(question, passages, history, self.college))
        used = [c for i, c in enumerate(passages, start=1) if f"[{i}]" in text]
        return Answer(text, used or passages)
