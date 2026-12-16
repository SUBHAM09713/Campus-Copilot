// Campus Copilot retrieval + quoted answers, ported line by line from src/retriever.py
// and src/assistant.py so the browser demo behaves like the Python app.

export const NOT_FOUND = "I couldn't find that in the college documents I have.";

export function tokenize(text) {
  return (text.toLowerCase().match(/[a-z0-9]+/g) || []);
}

// Same formulas and defaults as rank_bm25.BM25Okapi (k1=1.5, b=0.75, epsilon=0.25)
export class BM25 {
  constructor(docs, k1 = 1.5, b = 0.75, epsilon = 0.25) {
    this.k1 = k1; this.b = b;
    this.docs = docs.map(tokenize);
    this.lens = this.docs.map(d => d.length);
    this.avgdl = this.lens.reduce((a, x) => a + x, 0) / this.docs.length;
    this.tf = this.docs.map(d => { const m = new Map(); d.forEach(w => m.set(w, (m.get(w) || 0) + 1)); return m; });
    const df = new Map();
    this.tf.forEach(m => m.forEach((_, w) => df.set(w, (df.get(w) || 0) + 1)));
    const N = this.docs.length;
    this.idf = new Map(); let sum = 0; const neg = [];
    df.forEach((n, w) => { const v = Math.log(N - n + 0.5) - Math.log(n + 0.5); this.idf.set(w, v); sum += v; if (v < 0) neg.push(w); });
    const eps = epsilon * sum / this.idf.size;
    neg.forEach(w => this.idf.set(w, eps));
  }
  scores(query) {
    const q = tokenize(query);
    return this.tf.map((m, i) => q.reduce((s, w) => {
      const f = m.get(w) || 0;
      return s + (this.idf.get(w) || 0) * (f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + this.b * this.lens[i] / this.avgdl));
    }, 0));
  }
}

export const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const argsortDesc = s => s.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]).map(p => p[1]);

// Reciprocal rank fusion of the vector and keyword rankings (k = 60), as in Retriever.search
export function hybridOrder(vecScores, bm25Scores) {
  const fused = new Array(vecScores.length).fill(0);
  for (const order of [argsortDesc(vecScores), argsortDesc(bm25Scores)])
    order.forEach((idx, rank) => { fused[idx] += 1 / (60 + rank + 1); });
  return argsortDesc(fused);
}

const BANNER = /FICTIONAL SAMPLE DOCUMENT.*?demonstration only\s*/gi;
const ABBREV = /\b(?:Rs|No|Dr|Mr|Ms|Prof|approx|e\.g|i\.e)\. /g;

export function splitSentences(text) {
  text = text.replace(BANNER, "").replace(ABBREV, m => m.replace(". ", ".\u0000"));
  return text.split(/(?<=[.!?])\s+(?=\d+(?:\.\d+)*\s|[A-Z(])/)
    .map(p => p.replaceAll("\u0000", " ").trim())
    .filter(p => p.split(/\s+/).length >= 4);
}

// Quoted answer: closest 1-2 sentences from the top 3 passages, or refuse below the threshold.
export function quoteAnswer(candidates, sims, minSim = 0.40, maxSentences = 2) {
  if (!candidates.length) return { text: NOT_FOUND, found: false, best: 0 };
  const order = argsortDesc(sims);
  const best = sims[order[0]];
  if (best < minSim) return { text: NOT_FOUND, found: false, best };
  const keep = order.slice(0, maxSentences).filter(i => sims[i] >= best - 0.08).sort((a, b) => a - b);
  return { text: keep.map(i => `${candidates[i].sentence} [${candidates[i].n}]`).join("\n\n"), found: true, best, used: keep };
}
