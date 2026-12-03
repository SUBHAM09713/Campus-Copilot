"""The campus assistant: retrieve passages, ask the LLM, return an answer with sources."""

import os
from dataclasses import dataclass, field

from src.chunker import Chunk
from src.retriever import Retriever

DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
NOT_FOUND = "I couldn't find that in the KL University documents I have."

SYSTEM = f"""You are KL Campus Assistant, helping students of KL University (Vijayawada) understand
official university documents: academic regulations, syllabus, circulars.

Rules:
- Answer ONLY from the numbered context passages. Never use outside knowledge or guess.
- Cite the passages you used like [1] or [2][3] right after the sentence they support.
- If the answer is not in the context, reply exactly: "{NOT_FOUND}"
- If the question is not about KL University (e.g. general chat, homework, coding help), say you
  can only answer questions about the university documents.
- Numbers, dates, percentages and rules must be copied exactly as written in the context.
- Be short and clear. Use bullet points for lists or steps."""


@dataclass
class Answer:
    text: str
    sources: list[Chunk] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return NOT_FOUND not in self.text


def build_messages(question: str, passages: list[Chunk], history: list[dict] | None = None) -> list[dict]:
    context = "\n\n".join(f"[{i}] ({c.source}, page {c.page})\n{c.text}"
                          for i, c in enumerate(passages, start=1))
    messages = [{"role": "system", "content": SYSTEM}]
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


class CampusAssistant:
    def __init__(self, retriever: Retriever, llm, k: int = 5):
        self.retriever, self.llm, self.k = retriever, llm, k

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        passages = self.retriever.search(question, k=self.k, method="hybrid")
        text = self.llm(build_messages(question, passages, history))
        used = [c for i, c in enumerate(passages, start=1) if f"[{i}]" in text]
        return Answer(text, used or passages)
