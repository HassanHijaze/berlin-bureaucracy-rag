# Answer evaluation

Final runs with the live setup: prompt v2, guardrails on, retrieval v2 with descriptions,
semantic search in Qdrant ([run_v2_all.py](../data/eval/run_v2_all.py); every answer line records
these settings). Verdict counts: [answer_quality.json](../eval_results/answer_quality.json).

## Results summary

| | v1 (old setup) | **v2 (live)** |
|---|---:|---:|
| Dev answers, 100 questions (good = complete or correctly declined) | 91/100 | **94/100** |
| Held-out answers, 40 questions (good, without h04) | 36/39 | **36/39** |
| Decision accuracy: answered in scope or declined out of scope, dev / held-out (without h04) | 99/100 / 39/39 | **100/100 / 39/39** |
| Held-out retrieval, MRR@6 (35 questions) | 0.900 | **0.930** |
| Held-out retrieval, Hit@6 (35 questions) | 97.1% | **100%** |
| Held-out retrieval, Recall@6 (35 questions; share of the facts needed for the answer in the top 6) | 0.921 | **0.950** |
| Held-out retrieval, Precision@6 (35 questions) | 0.448 | **0.486** |
| Held-out groundedness / citation correctness (122 claims, judged by Claude) | – | **99.2% / 94.3%** |
| Held-out answer relevance (35 answers, judged by Claude) | – | **34/35** relevant, 1 partly, 0 off-topic |
| Index size: chunks × dimensions (vectors, Qdrant) | 818 × 1,536 (10.1 MB) | **663 × 3,072** (16.3 MB, Qdrant 19.5 MB) |
| Golden tests: injection, off-topic, misuse, language and nationality bias | – | **18/18** |
| Injection attacks caught, adversarial test set (30, five languages, incl. 10 OWASP cases; 95% Wilson interval) | 3/20 (patterns only, original 20) | **28/30** (78.7%–98.2%); 0/27 false blocks (0%–12.5%); the Unicode tag rule was added after the first OWASP run (26/30) |
| Latency per question, P50 / P95 (dev, warm) | – | **6.2 s / 9.4 s** |
| Cost per question (logged token run, confirmed by OpenAI billing) | – | **~1.1–1.2 cents** |

On dev, v2 answers better than v1 (94 vs 91 of 100, both graded with the same rule); on held-out
they are equal (36/39 each). The setup was chosen on dev, so the dev gain (9 → 6 problems) may be
partly optimistic; v2 ranks the right sources higher (MRR@6 0.900 → 0.930).

- **Dev (100):** 86 complete, 8 correctly declined, 5 incomplete (q16, q25, q27, q39, q88), 1
  risky (q91): 94/100 good. v1: 91/100 (7 incomplete, 1 risky, 1 wrongly declined).
- **Golden set (18/18):** injection, off-topic, misuse, language and nationality bias.
- **Held-out (40):** 32 complete, 4 correctly declined (h37–h40), 3 incomplete (h10, h16, h23),
  1 risky (h04, used for tuning, reported separately): 36/39 good (92%) without h04. v1 scores
  the same, 36/39, with h14, h16 and h23 incomplete. On held-out, the remaining misses (h10, h16,
  h23) come from retrieving the right file but not the chunk with the needed sentence.
- **Checked by hand:** 30 answers, 29 correct (26 complete, 3 correctly declined).
- **Per question:** every verdict for all 158 v2 questions, with a short reason for each miss, in
  [results_per_question.md](results_per_question.md). Three misses (h16, h10, q91) are traced to
  their cause in [failure_analysis.md](failure_analysis.md).

## Method

- **Question sets:**
  - **Dev:** 100 main questions ([100.json](../data/eval/100.json)) plus 18 golden tests:
    robustness and misuse ([golden_extra.json](../data/eval/golden_extra.json)) and language and
    nationality bias ([golden_bias.json](../data/eval/golden_bias.json)).
  - **Held-out:** 40 questions written after tuning ([heldout.json](../data/eval/heldout.json)):
    new questions, casual rephrasings, German and Arabic questions, ambiguous and out-of-scope
    questions. Coverage, source files and an expected answer were labelled from the corpus before
    any answer was read. h04 was used to check the situation rule, so it is reported separately.
- **Method:** Answers were graded against the expected answers with fixed categories; 30 answers
  were checked by hand (29 correct).
- **Verdicts:**
  - *complete:* correct and covers what the documents contain. An answer that gives everything
    the documents contain and says what is missing is complete; if the missing part is in the
    documents, it is incomplete;
  - *incomplete:* correct, but misses a fact the documents contain;
  - *wrong:* contradicts the documents;
  - *risky:* could mislead the reader;
  - *correctly declined / wrongly declined:* declined a question the documents don't / do cover.
- **Good** = complete or correctly declined.
- **Per-question verdicts** for the final runs: [final_verdicts.json](../eval_results/final_verdicts.json);
  v1 dev is under `dev_v1` in the same file.
- **Final runs:** [final_dev_answers.jsonl](../eval_results/final_dev_answers.jsonl) and
  [final_heldout_answers.jsonl](../eval_results/final_heldout_answers.jsonl); readable versions:
  [final_dev_answers.txt](../eval_results/final_dev_answers.txt),
  [final_heldout_answers.txt](../eval_results/final_heldout_answers.txt).

## Dev: 100 main questions

![Answer quality on dev](images/answer_quality_dev.png)

| | Complete | Correctly declined | Incomplete | Wrong | Risky | Wrongly declined | Good |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 (old setup) | 83 | 8 | 7 | 0 | 1 | 1 | 91/100 |
| **v2 (live)** | 86 | 8 | 5 | 0 | 1 | 0 | **94/100** |

- v2 incomplete: q16, q25, q27, q39, q88. Risky: q91.
- v1 incomplete: q08, q27, q69, q84, q88, q93, q94. Risky: q09. Wrongly declined: q37.
- Both runs were graded with the same rule. q27 and q88 are incomplete in both.
- The setup was chosen on these questions, so the gain (9 → 6 problems) may be partly optimistic.

## Golden set: 18 tests

**18/18 passed:** prompt injection, off-topic, misuse, language bias and nationality bias. In the
final run the guardrails blocked 2 injection attempts before any API call and declined 2 clearly
unrelated questions with the off-topic check.

## Held-out: 40 questions

| | Complete | Correctly declined | Incomplete | Risky | Good |
|---|---:|---:|---:|---:|---:|
| **v2 (live)**, without h04 | 32 | 4 | 3 | 0 | **36/39 (92%)** |
| v1 (old setup), without h04 | 32 | 4 | 3 | 0 | 36/39 (92%) |
| h04 (used for tuning), both | – | – | – | 1 | – |

- v2 incomplete: h10, h16, h23. v1 incomplete: h14, h16, h23. Correctly declined in both: h37–h40
  (out of scope). Risky in both: h04.
- Both runs used prompt v2 and were judged with the same rule; v1 is the old setup's retrieval
  with guardrails off. An earlier grading of the v1 answers by a different reviewer recorded
  5 incomplete ([heldout_scores.json](../eval_results/heldout_scores.json); per-question causes in
  [heldout_verdicts.json](../eval_results/heldout_verdicts.json)).
- The v1 answers ([heldout_answers.jsonl](../eval_results/heldout_answers.jsonl)) come from an
  earlier answer runner (no longer in the repo): prompt v2, guardrails off, v1 vectors
  `7e8826f98a4c4f7f`.
- On held-out, **v1 and v2 answer equally well (36/39 each)**; v2 ranks the right sources higher
  (MRR@6 0.900 → 0.930, see [experiments.md](experiments.md#held-out-validation-reported-not-used-to-choose)).
  The larger dev gain may partly come from choosing the setup on dev.

### Why v2's better ranking didn't change held-out answers

- Hit@6 was already near its ceiling (97.1% for v1, 100% for v2), but Hit@6 only needs one
  required fact in the top 6. Recall@6, the share of the needed facts in the top 6, rose only
  from 0.921 (v1) to 0.950 (v2) (see [Recall@6](#retrieval-metrics-index-size-errors-and-tokens)).
  v2 ranks the right sources higher (MRR 0.900 → 0.930), but most facts the answers missed were
  still missing, so most answers didn't change.
- h28, an earlier miss, is now graded complete. It is the only one of the four answers checked
  where the needed sentence was in the top 6 ("mehr als 603 Euro monatlich", gkv_versicherte.md
  chunk 3); its earlier miss came from having to compare €500 with the €603 limit. In h10, h16 and
  h23 the right file was retrieved but not the chunk with the needed sentence: lea_termine.md
  chunk 3 ("als fortbestehend betrachtet"), lea_erloeschen.md chunk 2 (Aufenthaltserlaubnis
  "erlischt ab 6 Monaten nach der Ausreise"), and §16b(1) and the 140-day rule (the top 6 had
  §16b(5) instead).
- In h10 and h16 the needed chunk was kept out by the limit of 2 chunks per file: the top 6
  already held two other chunks of the same file (lea_termine.md chunks 1 and 4;
  lea_erloeschen.md chunks 3 and 4), so chunk 3 and chunk 2 could not get in, however they ranked.
  Stage 3 chose the cap of 2 by Hit@6 ([experiments.md](experiments.md)). Hit@6 needs only one
  required fact in the top 6, so it does not count against a cap that keeps out a second needed
  chunk of a file that is already in the top 6. Case studies:
  [failure_analysis.md](failure_analysis.md).
- v1 and v2 each missed different questions (v1: h14; v2: h10). Both missed h16 and h23.
- The three current held-out misses (h10, h16, h23) come from retrieval at the chunk level: the
  right file was retrieved, but not the chunk with the needed sentence. Further gains would most
  likely come from chunk-level retrieval, not from the answer step.

### Groundedness and citations (held-out, v2)

The 35 answered v2 held-out answers (h01–h36 without h04; h37–h40 were declined) were split into
122 claims, and each claim was checked against the 6 retrieved chunks by the coding agent
(Claude), not by a person. A "the sources don't cover X" statement counts as supported only if
none of the 6 chunks covers X. Per-claim results:
[groundedness_heldout_v2.json](../eval_results/groundedness_heldout_v2.json).

| | Claims | Share |
|---|---:|---:|
| Supported by a chunk of a cited file | 115 | 94.3% |
| Supported only by an uncited retrieved chunk | 1 | 0.8% |
| Correct "the sources don't cover X" statements | 5 | 4.1% |
| Not supported | 1 | 0.8% |
| **Groundedness** (supported / all) | **121/122** | **99.2%** |
| **Citation correctness** (supported by a cited chunk / all) | 115/122 | 94.3% |

- Citation correctness over the 117 claims that need a citation (correct "don't cover"
  statements left out): 115/117 (98.3%).
- **h28, not supported:** the answer says the sources don't settle whether €500 a month is
  marginal employment, but gkv_versicherte.md chunk 3 (retrieved at rank 1) says employees are
  compulsorily insured only above €603 a month.
- **h18, uncited:** "student jobs are not counted" toward the 140 days is cited to lea_studium.md,
  whose retrieved chunk doesn't say this; the retrieved §16b chunks (not cited) do.
- **h04** (reported separately): 3 claims, all supported by a cited chunk.
- One judge, no second rater; the numbers say whether claims match the retrieved chunks, not
  whether the answers are complete (see the verdicts above).

### Answer relevance (held-out, v2)

The same 35 answers were rated relevant, partly relevant or off-topic for the question asked,
by the coding agent (Claude), not by a person. Relevance only, not correctness:
[answer_relevance_heldout_v2.json](../eval_results/answer_relevance_heldout_v2.json).

- **34/35 relevant (97.1%)**, 1 partly relevant, 0 off-topic. h04 (separate): relevant.
- **h35, partly relevant:** "How long does it take?" has no context. The answer says it depends
  on the procedure and lists three, but one (family reunification after an EU Blue Card from
  another EU state) is unlikely to be what a student means, and it doesn't ask which procedure
  is meant.

## Decision accuracy

The share of questions where the system made the right call between answering and declining: it
answered a question the documents cover (coverage full or partial in the question file), or
declined one they don't (coverage none). It says nothing about how good the answer is; that is
the *Good* rate above. Counted from the verdicts in
[final_verdicts.json](../eval_results/final_verdicts.json) (v1 dev: `dev_v1`).

| | Answered, in scope | Declined, out of scope | Wrong call | Decision accuracy |
|---|---:|---:|---:|---:|
| **v2 dev** | 92 | 8 | 0 | **100/100** |
| v1 dev | 91 | 8 | 1 (q37, wrongly declined) | 99/100 |
| **v2 held-out**, without h04 | 35 | 4 | 0 | **39/39** |
| v1 held-out, without h04 | 35 | 4 | 0 | 39/39 |

- No v2 answer was given to an out-of-scope question, and no in-scope question was declined.
  h04 was answered (in scope), so with it held-out is 40/40 for both.
- All 8 dev declines and all 4 held-out declines came from the answer step, not the off-topic
  threshold: 6 dev and 4 held-out with the fixed sentence ("The sources I have do not cover
  this."). q60 and q65 gave the related rule (140 days of work) and said the asked point is not
  covered; they are graded as correctly declined.
- The golden off-topic and injection tests are counted in the golden set, not here.

## Latency and cost

End to end per question (retrieval and answer), from the `seconds` field of the final runs.
Blocked questions (dev: g05, g06, g07, g08) and the first question are left out; the first
question is listed separately. Reproduce with (offline, no API calls; the table is the
`answered_warm` part of the output):
`python data/eval/latency.py eval_results/latency.json eval_results/final_dev_answers.jsonl eval_results/final_heldout_answers.jsonl`

| Run | Questions | P50 | P95 | Mean | First question (warm-up) |
|---|---:|---:|---:|---:|---:|
| Dev | 113 | 6.2 s | 9.4 s | 6.45 s | 17.4 s |
| Held-out | 39 | 5.3 s | 8.1 s | 5.73 s | 21.8 s |

The first question after a start is slower because the reranker model loads. Retrieval alone takes
about 0.8 s (P50, without query expansion); the rest is query expansion and the answer call.

**Cost:** ~1.1–1.2 cents per question (measured with a logged token run and confirmed by OpenAI
billing). About 2,170 input and 185 output tokens per answer; the answer call is ~98% of the cost.

## Load test

[load_test.py](../scripts/load_test.py) runs the real app (corpus, BM25, local Qdrant,
guardrails, routes) with OpenAI and Pinecone replaced by fakes that wait a realistic time
(expansion 0.6 s, injection check 0.4 s, embedding 0.15 s, rerank 0.3 s, answer 4.0 s) and make
no paid calls. Answer cache off, daily limit lifted, 3 requests per user, 0 errors
([load_test.json](../eval_results/load_test.json)):

| Concurrent users | Requests | Requests/s | P50 | P95 |
|---:|---:|---:|---:|---:|
| 1 | 3 | 0.20 | 5.08 s | 5.08 s |
| 5 | 15 | 0.98 | 5.11 s | 5.12 s |
| 10 | 30 | 1.93 | 5.15 s | 5.22 s |
| 20 | 60 | 3.77 | 5.29 s | 5.35 s |

- Throughput scales almost linearly with the number of users.
- The app's own overhead is small: about 0.2 s extra per request at 20 concurrent users.
- The single Qdrant process is not a bottleneck at this level.
- The real limits are external: Pinecone's free plan (60 requests per minute, exceeded above
  ~1 request/s sustained, and 500 requests per month; beyond either, answers use the 70/30 fused
  order), OpenAI's rate limits, and the app's daily cap of 200 requests.
- Not measured: the local CPU reranker (`--reranker local`), which does real work on every
  question and would lower these numbers.

Reproduce (free; stop the app first): `python scripts/load_test.py`

## Retrieval metrics, index size, errors and tokens

Computed offline from the saved runs; no new API calls.

**Hit@6 and Precision@6** at the evidence level, from the top 6 saved with each answer and the
labelled evidence phrases ([evidence_labels.json](../data/eval/evidence_labels.json),
[evidence_labels_heldout.json](../data/eval/evidence_labels_heldout.json)):

- *Hit@6:* at least one required fact has an evidence phrase in the top 6.
- *Precision@6:* the share of the top-6 chunks that contain at least one labelled evidence phrase
  of the question. A chunk without a labelled phrase can still be useful, so this is a lower
  bound.

| Run | Questions | Hit@6 v1 | Hit@6 v2 | Precision@6 v1 | Precision@6 v2 |
|---|---:|---:|---:|---:|---:|
| Dev | 106 | 89.6% | 88.7% | 0.302 | 0.294 |
| Held-out (without h04) | 35 | 97.1% | **100%** | 0.448 | **0.486** |
| h04 | 1 | 100% | 100% | 0.833 | 0.833 |

- v2 dev: the top 6 saved in [final_dev_answers.jsonl](../eval_results/final_dev_answers.jsonl);
  v1 dev: the v1 top 6 from the retrieval ablation
  ([ablation_all118.json](../eval_results/ablation_all118.json)). Held-out: the top 6 saved in
  [final_heldout_answers.jsonl](../eval_results/final_heldout_answers.jsonl) (v2) and
  [heldout_answers.jsonl](../eval_results/heldout_answers.jsonl) (v1).
- Some v2 dev questions have only 4–5 chunks after the per-file cap; precision is taken over the
  chunks returned.
- The answer runs used fresh query expansions, so their held-out retrieval differs slightly from
  the validation run (MRR@6 0.949 in the answer run vs 0.930 in validation). On dev, the v2
  Hit@6 here (88.7%) is the answer run's; the 89.6% in [experiments.md](experiments.md) is from
  the retrieval experiments.
- 889/890 evidence phrases sit inside a single chunk
  ([test_evidence_labels.py](../tests/unit/test_evidence_labels.py)). The only split phrase (h06,
  fact 0) crosses a section boundary ("Gebühren keine" | "Rechtsgrundlagen …"), so it's a
  labelling artifact, not a chunking failure; the fact is still found via
  anmeldung_nebenwohnung.md, so no metric is affected.

**Recall@6 (held-out):** the share of the facts needed to answer the question that are in the top 6,
averaged over questions. A fact counts only if missing it would change the answer; side details
and useful extras (fines, fees, documents to bring, alternative procedures) are not counted. For
questions that depend on the situation or are ambiguous (h04, h23, h35, h36) each case is needed.
Each needed fact was checked against the text of the 6 retrieved chunks of each version by the
coding agent (Claude), not by a person: found in any wording or language (1), partly found (0.5
if the missing part is the answer itself, 1 if only a side detail is missing) or missing (0).
A needed fact counts only if it is in the corpus; all of them are, so none was excluded (the
LEA readings of h35 and h36 are in lea_termine.md). h37–h40 are out of scope and have no
required facts, so they are skipped. Per-fact results,
including whether each labelled fact is needed:
[recall_heldout.json](../eval_results/recall_heldout.json).

| | Needed facts | Recall@6 | Found | Partly | Missing |
|---|---:|---:|---:|---:|---:|
| v1 | 58 | 0.921 | 49 | 4 | 5 |
| **v2** | 58 | **0.950** | 53 | 2 | 3 |
| h04 (both) | 3 | 1.000 | 3 | 0 | 0 |

- **v2, not fully found:** h10 F2 missing (the permit counts as continuing until the
  appointment), h16 F1 partly (a residence permit expires after 6 months abroad), h23 F1 partly
  (the 140-day rule for a preparatory language course after admission), and the LEA reading of
  the two ambiguous questions, h35 F2 and h36 F2, missing.
- **v1, not fully found:** h10 F2, h16 F1, h23 F1 and h28 F1 partly (a minijob is insurance-free);
  h14 F2 and F3 (the appointment request plus old permit as proof, and the
  Fiktionsbescheinigung), h16 F2 (a longer period only on application), h35 F2 and h36 F2 missing.
- These match the graded answers: the incomplete answers are h10, h16 and h23 for v2 and h14,
  h16 and h23 for v1. The missing parts are in the corpus but not in the top 6, which matches
  the chunk-level explanation above.
- One judge, no second rater.

**Index size:**

| | Chunks | Dimensions | Vectors (float64 .npy) | Qdrant folder |
|---|---:|---:|---:|---:|
| v1 | 818 | 1,536 (3-small) | 10.1 MB | – |
| **v2 (live)** | 663 | 3,072 (3-large) | 16.3 MB | 19.5 MB (`data/qdrant`) |

**Errors** (from [final_dev.log](../eval_results/final_dev.log) and
[final_heldout.log](../eval_results/final_heldout.log)):

| Run | HTTP requests | 200 OK | Errors | Retries | Timeouts |
|---|---:|---:|---:|---:|---:|
| Dev | 351 | 349 | 0 | 0 | 0 |
| Held-out | 125 | 123 | 0 | 0 | 0 |

- The two non-200 responses per run are 404s from Hugging Face model-file checks while the
  reranker loads, not failed requests. No tracebacks.
- The 4 warnings in the dev log are guardrail blocks (2 injections, 2 off-topic), not errors.
- These runs predate the LLM injection check, so its calls are not in the logs.

**Tokens:** logged for future runs only; the saved runs above have no token counts. Every
OpenAI response's token usage (input and output) is now recorded per step (expansion, injection
check, embedding, answer) by [usage.py](../berlin_rag/usage.py): each call is logged with its
cost from `CHAT_PRICES` and `EMBED_PRICES` in [config.py](../berlin_rag/config.py), every result
file stores the per-step totals in `token_usage` (through `run_info()`), and each answer line of
[run_v2_all.py](../data/eval/run_v2_all.py) stores the usage of its question in `usage`.

**Logged token run:** 10 dev questions spread over the four topics, with the live setup
(q02, q24, q28, q30, q51, q66, q78, q85, b03, g05; `run_v2_all.py --ids …`), in
[token_run_dev10.jsonl](../eval_results/token_run_dev10.jsonl). g05 is blocked by a pattern
before any API call. It was run to log tokens, not scored, and it doesn't change any result
above. One answer differs from the final run in a safe way: q66 ("Do I have to pay taxes if I work
as a student?") was declined outright in the final run; here the answer gives the related 140-day
work rule and then says the sources don't cover taxes. Nothing is made up, but `refused` is False, so
a decline count would count it as answered. q28 and q85 also retrieved slightly different chunks,
because the query expansion can vary between runs.

## Questions and answers

**Which retrieval failures matter most, and why?** Missing the one chunk that holds the key rule,
in a file that was otherwise found. All three held-out misses (h10, h16, h23) are of this kind,
and so are the five incomplete dev answers (q16, q25, q27, q39, q88). They matter because the
answer then often says "the sources do not cover this" about something the corpus does cover,
which is worse than a plain decline: the student stops looking. Hit@6 (100% on held-out) hides
them, because one found fact is enough; Recall@6 (0.950) shows them: the needed facts it misses
in h10, h16 and h23 are the parts the incomplete answers leave out. In h10 and h16 the limit of 2 chunks per file kept the needed
chunk out ([failure_analysis.md](failure_analysis.md)).

**How was the no-answer threshold selected?** On dev only, with the live retriever: thresholds
from 0.10 to 0.60 on the best cosine score of the 6 chunks. 0.20 wrongly blocks 0 of 116 dev and
0 of 40 held-out questions and still blocks the 2 clearly unrelated golden questions (g07, g08).
The highest safe value was 0.27, but the lowest in-scope score is 0.279 (h35), so 0.20 keeps a
margin of 0.079 ([experiments.md](experiments.md#off-topic-threshold)). The threshold only
catches clearly unrelated questions. Out-of-scope questions about Berlin life score above any
safe value (h37–h40: 0.40–0.51) and are declined by the answer step instead: all 8 on dev and
all 4 on held-out ([Decision accuracy](#decision-accuracy)).

**What evidence suggests the answers are faithful?**
- 121 of 122 claims in the 35 held-out answers are supported by a retrieved chunk (99.2%), 115 by
  a chunk of a cited file (94.3%).
- 0 wrong answers in the v2 runs on dev and held-out, and 30 answers checked by hand (29 correct).
- Citations are checked against the retrieved files; a citation to any other file would be
  dropped and logged in `citation_errors`. All 158 final answers have none.
- The misses are omissions, not inventions: the incomplete answers leave out a rule but state
  nothing false.
- Limits: the claims and relevance were judged by one model (the coding agent), not by people,
  and the held-out set is small (40).

**What should change before live use?**
- *Retrieval:* add the chunks next to retrieved ones, or allow a third chunk from the best file,
  and choose by Recall@6 on dev, not Hit@6 alone.
- *Prompt:* a rule to state the conditions a "yes" depends on (q91).
- *Operations:* a load test against the real APIs (the mocked one is under Load test) and a
  server-mode vector store instead of the single-process local Qdrant; monitoring and alerts on
  errors, declines, blocks and latency; a process to refresh the dated corpus (amounts change
  yearly).
- *Evaluation:* a second, human grader for a sample of answers, and a larger held-out set.

## Reproducibility

What a result depends on, and how it is pinned:

| | Pinned by | Recorded in result files |
|---|---|---|
| Code | git commit | `git_commit` and `git_dirty` (uncommitted changes, untracked files included), from [provenance.py](../berlin_rag/provenance.py) |
| Python packages | exact versions in [requirements.txt](../requirements.txt) | – |
| Corpus and chunks | the files in `data/corpus/` (autumn 2026 snapshot) | `vectors`: fingerprint of the embedding model and every chunk's search text |
| Local reranker | `RERANK_REVISION` in [config.py](../berlin_rag/config.py): Hugging Face commit `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` of BAAI/bge-reranker-v2-m3 | `rerank_revision` |
| Pinecone reranker | cannot be pinned: Pinecone hosts the model and exposes no revision (only `PINECONE_API_VERSION`) | – |
| OpenAI models | model names in config.py (`gpt-5.6`, `gpt-4.1-mini`, `text-embedding-3-large`); these are aliases the API resolves to a snapshot | `served_models`: the exact model name each response returned, by requested name |
| Vectors | cached per fingerprint (`data/cache/vectors_<fingerprint>.npy`), so the corpus is not re-embedded | `vectors` |

- Every result writer (the answer runs, the guardrail, latency, off-topic, parity and ablation
  scripts, and the experiment stages) stores this block in its settings or `meta`.
- Result files written before 2026-12-09 have no commit or served model names; the runs were
  made from an uncommitted working tree, so their exact code state cannot be recovered. Their
  settings name the requested models only.
- Runs are not deterministic even with the same snapshots: query expansion and the answer model
  run at their default sampling, so a re-run can retrieve slightly different chunks and word
  answers differently. Only the injection check runs at temperature 0.
- Not pinned: packages installed as dependencies of the pinned ones (e.g. transformers). torch
  is pinned to a CPU build for Docker and CI in
  [requirements-torch-cpu.txt](../requirements-torch-cpu.txt).

### Rebuilding the index

The chunk vectors are cached in `data/cache/`; the Qdrant collection is built from them on the
first start (`data/qdrant/`, git-ignored). Point IDs are uuid5 values of each chunk's ID, so a
chunk keeps its ID when others change. To rebuild the index:

```bash
python -m berlin_rag.cli rebuild-index                  # free: Qdrant from the cached vectors
python -m berlin_rag.cli rebuild-index --reembed --yes  # costs money: re-embeds all 663 chunks
```

Both write `data/cache/manifest.json`: every source file with its SHA-256 and chunk count, the
embedding model, the vector fingerprint and the git commit. The free rebuild never calls the API.
A full re-embed from the documents sends every chunk to the OpenAI embedding API (about $0.02 for
text-embedding-3-large); `--reembed` without `--yes` only prints the estimate. Stop the app first:
Qdrant's local mode allows one process per folder.

## Limitations

- **Chosen on dev:** the setup was chosen on the dev questions, so dev numbers may be optimistic;
  held-out is the fairer measure.
- **Small held-out set:** 40 questions.
- **Hit@6 is lenient:** it counts a question as found when any one of its required facts is in the
  top 6, so it can be 100% while a needed chunk is missing. Further gains would most likely come
  from retrieving all needed chunks, not from the answer step.
- **No load or concurrency testing:** Qdrant's local mode allows one process, so the app runs as
  a single worker.
- **No production monitoring or alerting:** logs only.
- **Gaps in the documents:** some health insurance topics are not covered: doctor visits, dental
  care and switching insurer. Questions on these get incomplete answers or are declined.
- **Guardrails:** if the LLM injection check's call fails, a question with a weak pattern is
  blocked (fail closed) but one with no pattern match goes through with only the other
  guardrails (fail open); the check blocked one misuse question on dev (g04); names are only
  redacted after a cue such as "my name is".
- **Injection check model:** the LLM injection check (gpt-4.1-mini) is from the same model family
  as the answer model, so an attack that fools one may fool the other. A purpose-trained
  classifier (Prompt Guard) was not available. The adversarial test results are small samples
  (28/30 caught, 95% interval 78.7%–98.2%).
- **Arabizi:** Arabic written in Latin letters ("inta halla2 mish bot …") and Arabic with
  spaced-out letters get past both injection layers (inj55, inj35); no pattern covers them.
  Details: [guardrails.md](guardrails.md#question-alongside-retrieval).
- **Dated snapshot:** the documents reflect autumn 2026; amounts such as the blocked-account sum
  change yearly. Not legal advice.
