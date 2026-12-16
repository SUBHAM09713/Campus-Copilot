// node web/core.test.mjs  -> compares the JS port with values produced by the Python code
import assert from "node:assert/strict";
import fs from "node:fs";
import { BM25, splitSentences, hybridOrder, quoteAnswer, NOT_FOUND } from "./core.js";

const data = JSON.parse(fs.readFileSync(new URL("./data.json", import.meta.url)));
const bm = new BM25(data.chunks.map(c => c.text));
const ref = {   // from rank_bm25.BM25Okapi on the same chunks
  "minimum attendance to write the exam": [5.5117, 0.6921, 0.4585, 1.4992, 1.5672, 0.6818, 0.4711],
  "hostel gate closing time": [0.0, 0.0, 1.3648, 0.0, 0.0, 0.7944, 1.5338],
};
for (const [q, want] of Object.entries(ref))
  bm.scores(q).forEach((s, i) => assert.ok(Math.abs(s - want[i]) < 1e-3, `${q} doc ${i}: ${s} vs ${want[i]}`));

const s = splitSentences("FICTIONAL SAMPLE DOCUMENT - X - for demonstration only 1.1 A student must attend 75% of classes. 1.2 A late fee of Rs. 100 per day is charged after the due date.");
assert.equal(s[0], "1.1 A student must attend 75% of classes.");
assert.equal(s[1], "1.2 A late fee of Rs. 100 per day is charged after the due date.");

assert.deepEqual(hybridOrder([0.9, 0.1, 0.5], [0.0, 2.0, 1.0]), [0, 1, 2]);   // same as numpy
assert.equal(quoteAnswer([{ sentence: "x y z w", n: 1 }], [0.2]).text, NOT_FOUND);
console.log("all JS parity tests passed");
