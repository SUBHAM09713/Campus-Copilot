# 🎓 Campus Copilot: AI assistant for KL University students

[![tests](https://github.com/SUBHAM09713/Campus-Copilot/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/Campus-Copilot/actions/workflows/tests.yml)

> **Highlights**
> - A chatbot that answers KL University students' questions (attendance rules, CGPA, exams, credits, syllabus) **only from official university documents**, with the **document and page** for every answer
> - Built for real use: preloaded documents, suggested questions, 👍/👎 feedback, a usage dashboard, and a per-visit question limit to protect the free API quota
> - Retrieval quality measured with a hit@k test set; hybrid search (embeddings + BM25)
>
> **Tech:** Python · RAG · LLMs (Llama via Groq) · sentence-transformers · BM25 · Streamlit · pytest

<!-- Live demo: add link after deploying. Usage numbers: add after launch, e.g. "Used by N students, M questions, X% thumbs up" -->

## Why

Rules about attendance, re-exams, credits and grading are spread across long PDFs that most students never read, so the same questions get asked again and again. This assistant answers them in seconds and always shows where the answer came from, so students can check it.

It grew out of my [PDF Q&A Chatbot](https://github.com/SUBHAM09713/pdf-qa-chatbot): same search engine, turned into a product for one real audience.

## How it works

```
docs/*.pdf ──► text per page ──► overlapping chunks ──► embeddings ──► index/ (saved once)
                                                                          │
question ──► hybrid search (embeddings + BM25, Reciprocal Rank Fusion) ◄──┘
                       │
             top 5 passages, numbered ──► Llama (Groq) with strict rules ──► answer + [n] citations
                                                                                │
                                                 👍/👎 + question logged ◄──────┘
```

| Choice | Why |
|---|---|
| Index built once and saved (`index/`) | The app starts fast; no PDF processing per visitor |
| Hybrid search | Embeddings understand meaning; BM25 catches exact terms like "CGPA" or "R20" |
| Answer only from context, copy numbers exactly | Rules and percentages must be precise; a wrong attendance figure could hurt a student |
| Refuse off-topic questions | It's a university assistant, not a homework solver |
| Only cited passages shown as sources | Students see exactly which page backs each sentence |
| Feedback log with hashed session ids | Measures usefulness without storing who asked |
| 25 questions per visit | Keeps the free Groq key within its rate limits |

## Run it

```bash
git clone https://github.com/SUBHAM09713/Campus-Copilot.git
cd Campus-Copilot
python -m pip install -r requirements.txt

# 1. put the PDFs in docs/  (only documents you are allowed to share)
# 2. build the index
python -m src.index
# 3. add your free key from console.groq.com/keys
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then edit it (Mac/Linux: cp)
# 4. run
streamlit run app.py
```

**Deploy (Streamlit Community Cloud):** push with `docs/` and `index/` committed, create the app from this repo, and paste the contents of `secrets.toml` into *App settings → Secrets*.

## Evaluation

Write 15-20 real student questions with the document and page that answers each one in `eval/questions.json` (see the example file), then:

```bash
python -m src.evaluate eval/questions.json
```

| Method | hit@1 | hit@3 | hit@5 |
|---|---|---|---|
| Vector | – | – | – |
| BM25 | – | – | – |
| Hybrid | – | – | – |

## Usage

The **📊 Usage stats** page shows questions asked, sessions, how often the answer was found in the documents, and 👍/👎 counts. With `ADMIN_PASSWORD` set, the full log can be downloaded to see which questions fail and which documents are missing.

_After launch: add the real numbers here._

## Limitations

- Knows only the documents in `docs/`. Anything else gets "I couldn't find that".
- Scanned PDFs (images) have no text and need OCR first.
- On Streamlit Cloud the feedback log resets when the app restarts, so download it regularly.
- Not an official KL University service. Students should confirm important rules with the official notice.

## Project structure

```
├── app.py              # Streamlit chat app + usage stats page
├── src/
│   ├── index.py        # build/save/load the search index from docs/
│   ├── retriever.py    # vector, BM25 and hybrid search
│   ├── assistant.py    # prompt rules, Groq LLM, answers with citations
│   ├── feedback.py     # question + rating log, summary stats
│   ├── evaluate.py     # hit@k retrieval evaluation
│   ├── pdf_loader.py, chunker.py
├── docs/               # the university PDFs
├── index/              # saved index (built by src.index)
├── eval/               # test questions
└── tests/              # pytest with generated PDFs, fake embedder and fake LLM
```

## Author

**Subham Tirkey**, B.Tech CSE (AI & ML), KL University, Vijayawada · [GitHub](https://github.com/SUBHAM09713) · [LinkedIn](https://www.linkedin.com/in/subham-tirkey-0bba392a6/)
