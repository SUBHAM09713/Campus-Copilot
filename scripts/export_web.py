"""Export the saved index (chunks + embeddings) to web/data.json for the in-browser demo."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
chunks = json.loads((ROOT / "index" / "chunks.json").read_text())
vectors = np.load(ROOT / "index" / "vectors.npy").astype(float)
assert len(chunks) == len(vectors)
for c, v in zip(chunks, vectors):
    c["vector"] = [round(x, 6) for x in v.tolist()]
(ROOT / "web" / "data.json").write_text(json.dumps({"model": "sentence-transformers/all-MiniLM-L6-v2", "chunks": chunks}))
print(len(chunks), "chunks,", vectors.shape[1], "dims")
