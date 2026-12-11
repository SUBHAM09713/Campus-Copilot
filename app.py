"""Campus Copilot: ask questions about a college's official documents.

Run locally:   streamlit run app.py
Needs:  index/ built with `python -m src.index` (or PDFs in docs/, built on first start)
        optional: GROQ_API_KEY (environment variable or .streamlit/secrets.toml) for written answers.
        Without it the app runs in "quoted answers" mode: it shows the exact matching sentences.
"""

import os
import uuid

import streamlit as st

from src import feedback, index
from src.assistant import CampusAssistant, GroqLLM
from src.retriever import Retriever, SentenceEmbedder

MAX_QUESTIONS = 25   # per visit, to keep the free API key within its limits
SUGGESTED = [
    "What is the minimum attendance required to write the end-semester exam?",
    "How is CGPA calculated?",
    "What happens if I fail a course?",
    "How much is the hostel fee and when is it due?",
]

st.set_page_config(page_title="Campus Copilot", page_icon="🎓", layout="centered")


def secret(name: str) -> str:
    try:
        return st.secrets.get(name, "") or os.environ.get(name, "")
    except Exception:          # no secrets.toml file
        return os.environ.get(name, "")


@st.cache_resource(show_spinner="Loading the university documents…")
def get_index():
    embedder = SentenceEmbedder()
    loaded = index.load()
    if loaded is None:                       # first start: build from docs/
        index.build(embedder)
        loaded = index.load()
    chunks, vectors, stats = loaded
    return Retriever(chunks, embedder, vectors), stats


api_key = secret("GROQ_API_KEY")
try:
    retriever, stats = get_index()
except FileNotFoundError:
    st.error("No documents yet. Put PDFs in `docs/` and run `python -m src.index`.")
    st.stop()
college = secret("COLLEGE_NAME") or "Sample Institute of Technology"
assistant = CampusAssistant(retriever, GroqLLM(api_key) if api_key else None, college=college)

ss = st.session_state
ss.setdefault("session_id", str(uuid.uuid4()))
ss.setdefault("messages", [])
ss.setdefault("asked", 0)

with st.sidebar:
    page = st.radio("Page", ["💬 Ask", "📊 Usage stats"], label_visibility="collapsed")
    st.markdown("**Documents I know**")
    for name, n in stats["documents"].items():
        st.caption(f"📄 {name} ({n} pages)")
    st.divider()
    st.caption("Answers come only from these documents, with page references. "
               "Always confirm important rules with the official notice or your department.")
    if st.button("New chat"):
        ss.messages = []

if page == "📊 Usage stats":
    st.title("📊 Usage stats")
    s = feedback.summary()
    cols = st.columns(len(s))
    for col, (k, v) in zip(cols, s.items()):
        col.metric(k, v)
    pw = secret("ADMIN_PASSWORD")
    if pw and st.text_input("Admin password (to download the log)", type="password") == pw \
            and feedback.LOG.exists():
        st.download_button("Download feedback.csv", feedback.LOG.read_bytes(), "feedback.csv")
    st.stop()

st.title("🎓 Campus Copilot")
st.caption(f"Ask about {college}'s academic regulations, fees, hostel rules and circulars. "
           "Every answer shows the document and page it came from.")
if assistant.mode == "quotes":
    st.info("Quoted-answers mode: answers are the exact sentences from the documents that best "
            "match your question (no AI-written text). The owner can add a Groq key for written answers.",
            icon="📌")


def ask(question: str):
    if ss.asked >= MAX_QUESTIONS:
        ss.notice = "You've reached the question limit for this visit. Please come back later."
        return
    ss.asked += 1
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    try:
        ans = assistant.ask(question, history)
    except Exception as e:
        ss.notice = f"Something went wrong while answering ({type(e).__name__}). Try again in a minute."
        return
    sources = [f"{c.source} p.{c.page}" for c in ans.sources] if ans.found else []
    ss.messages += [{"role": "user", "content": question},
                    {"role": "assistant", "content": ans.text,
                     "sources": [(c.source, c.page, c.text) for c in ans.sources] if ans.found else []}]
    feedback.log(ss.session_id, question, ans.found, sources="; ".join(sources))


if not ss.messages:
    st.markdown("**Try asking:**")
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTED):
        if cols[i % 2].button(q, key=f"s{i}", width="stretch"):
            ask(q)
            st.rerun()

for i, m in enumerate(ss.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            if m.get("sources"):
                with st.expander("Sources"):
                    for n, (src, page_no, text) in enumerate(m["sources"], start=1):
                        st.markdown(f"**{src}, page {page_no}**")
                        st.caption(text[:400] + ("…" if len(text) > 400 else ""))
            if not m.get("rated"):
                c1, c2, _ = st.columns([1, 1, 8])
                for col, label, rating in ((c1, "👍", "up"), (c2, "👎", "down")):
                    if col.button(label, key=f"{rating}{i}"):
                        m["rated"] = rating
                        feedback.log(ss.session_id, ss.messages[i - 1]["content"], True, rating)
                        st.rerun()

if ss.get("notice"):
    st.warning(ss.pop("notice"))

if question := st.chat_input("Ask about attendance, exams, credits, CGPA…"):
    ask(question)
    st.rerun()
