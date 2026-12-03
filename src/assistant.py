"""The campus assistant: retrieve passages, ask the LLM, return an answer with sources."""

import os
from dataclasses import dataclass, field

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


class CampusAssistant:
    def __init__(self, retriever: Retriever, llm, k: int = 5, college: str = COLLEGE_NAME):
        self.retriever, self.llm, self.k, self.college = retriever, llm, k, college

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        passages = self.retriever.search(question, k=self.k, method="hybrid")
        text = self.llm(build_messages(question, passages, history, self.college))
        used = [c for i, c in enumerate(passages, start=1) if f"[{i}]" in text]
        return Answer(text, used or passages)
