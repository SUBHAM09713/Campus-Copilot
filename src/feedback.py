"""Log every question and the user's thumbs up/down, so usage can be measured.

Logs go to logs/feedback.csv. On Streamlit Community Cloud this file is reset when
the app restarts, so download it from the app's Stats page regularly.
"""

import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

LOG = Path(__file__).resolve().parent.parent / "logs" / "feedback.csv"
FIELDS = ["time_utc", "session", "question", "found", "rating", "sources"]


def log(session_id: str, question: str, found: bool, rating: str = "", sources: str = "",
        path: Path | None = None) -> None:
    path = path or LOG
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            # store a short hash, not anything that identifies the student
            "session": hashlib.sha256(session_id.encode()).hexdigest()[:10],
            "question": question.replace("\n", " ")[:500],
            "found": int(found), "rating": rating, "sources": sources,
        })


def summary(path: Path | None = None) -> dict:
    path = path or LOG
    if not path.exists():
        return {"questions": 0}
    df = pd.read_csv(path)
    rated = df[df["rating"].isin(["up", "down"])]
    return {
        "questions": len(df[df["rating"].fillna("") == ""]),
        "users (sessions)": df["session"].nunique(),
        "answered from documents": f"{df[df['rating'].fillna('') == '']['found'].mean():.0%}" if len(df) else "-",
        "thumbs up": int((rated["rating"] == "up").sum()),
        "thumbs down": int((rated["rating"] == "down").sum()),
    }
