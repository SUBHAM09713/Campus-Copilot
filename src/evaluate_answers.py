"""How good are the key-free "quoted answers"? Answers every test question with the
real embedder and checks:
- answered:      the bot gave an answer (not "I couldn't find that")
- right_page:    the answer quotes a sentence from the page that holds the answer
- off-topic questions (eval/off_topic.json) should be refused

Usage:  python -m src.evaluate_answers
"""

import json
from pathlib import Path

from src import index
from src.assistant import CampusAssistant
from src.retriever import Retriever, SentenceEmbedder

ROOT = Path(__file__).resolve().parent.parent


def run(bot, questions, off_topic):
    answered = right = 0
    rows = []
    for q in questions:
        a = bot.ask(q["question"])
        ok = a.found and any(c.source == q["source"] and c.page == q["page"] for c in a.sources)
        answered += a.found
        right += ok
        rows.append({"question": q["question"], "answer": a.text, "right_page": ok})
    refused = sum(not bot.ask(q).found for q in off_topic)
    n = len(questions)
    return {"answered": round(answered / n, 3), "right_page": round(right / n, 3),
            "off_topic_refused": round(refused / len(off_topic), 3),
            "n_questions": n, "n_off_topic": len(off_topic)}, rows


def main(min_similarity: float | None = None):
    questions = json.loads((ROOT / "eval/questions.json").read_text())
    off_topic = json.loads((ROOT / "eval/off_topic.json").read_text())
    embedder = SentenceEmbedder()
    chunks, vectors, _ = index.load()
    bot = CampusAssistant(Retriever(chunks, embedder, vectors), llm=None)
    sweep = {}
    for t in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        bot.extractive.min_sim = t
        sweep[t], _ = run(bot, questions, off_topic)
        print(t, sweep[t])
    bot.extractive.min_sim = min_similarity or 0.45
    final, rows = run(bot, questions, off_topic)
    out = {"min_similarity": bot.extractive.min_sim, **final, "threshold_sweep": sweep}
    (ROOT / "eval/answer_results.json").write_text(json.dumps(out, indent=2))
    (ROOT / "eval/answer_samples.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(json.dumps(final, indent=2))
    return out


if __name__ == "__main__":
    main()
