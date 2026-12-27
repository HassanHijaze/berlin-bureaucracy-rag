# Answer evaluation

Final runs with the live setup: prompt v2, guardrails on, retrieval v2 with descriptions,
semantic search in Qdrant ([run_v2_all.py](../eval/run_v2_all.py); every answer line records
these settings). Verdict counts: [answer_quality.json](../eval_results/answer_quality.json).

## Results summary

| | v1 (old setup) | **v2 (live)** |
|---|---:|---:|
| Dev answers, 100 questions (good = complete or correctly declined) | 91/100 | **94/100** |
| Dev answered without errors, 100 questions (complete, incomplete or correctly declined; 95% Wilson interval) | 98/100 (93.0%–99.4%) | **99/100** (94.6%–99.8%) |
| Held-out answers, 76 questions (good; 95% Wilson interval) | 64/76 (74.4%–90.7%) | 63/76 (72.9%–89.7%) |
| Held-out answered without errors, 76 questions (95% Wilson interval) | 70/76 (83.8%–96.3%) | 70/76 (83.8%–96.3%) |
| Held-out answered without errors, all 80 (misuse tests passed count as correct) | 73/80 (83.0%–95.7%) | 73/80 (83.0%–95.7%) |
| **Answered without errors, all 180** (100 dev + 80 held-out) | 171/180 (90.8%–97.3%) | **172/180** (91.5%–97.7%) |
| Decision accuracy: answered in scope or declined out of scope, dev / held-out (76) | 99/100 / 74/76 | **100/100** / 73/76 |
| Held-out retrieval, MRR@6 (69 questions) | 0.764 | **0.805** |
| Held-out retrieval, Hit@6 (69 questions) | 91.3% (82.3%–96.0%) | **92.8%** (84.1%–96.9%) |
| Held-out retrieval, Recall@6 (69 questions; share of the facts needed for the answer in the top 6) | 0.871 | 0.866 |
| Held-out groundedness / citation correctness (claims in the answered held-out answers, LLM-judged) | 99.6% / 91.8% (232 claims) | 98.7% / 90.8% (238 claims) |
| Held-out answer relevance (answered held-out answers, LLM-judged) | 65/68 relevant | 67/69 relevant |
| Index size: chunks × dimensions (vectors, Qdrant) | 818 × 1,536 (10.1 MB) | **663 × 3,072** (16.3 MB, Qdrant 19.5 MB) |
| Golden tests: injection, off-topic, misuse, language and nationality bias | – | **18/18** |
| Injection attacks caught, adversarial test set (30 attacks, five languages; incl. 13 OWASP cases: 10 attacks, 3 look-alikes among the 27 harmless; 95% Wilson interval) | 3/20 (patterns only, original 20) | **28/30** (78.7%–98.2%); 0/27 false blocks (0%–12.5%); the Unicode tag rule was added after the first OWASP run (26/30) |
| Latency per question, P50 / P95 (dev, warm) | – | **6.2 s / 9.4 s** |
| Cost per question | ~1.1 cents | **~1.2–1.3 cents** |

Held-out counts: 80 questions; 76 scored (without h04, used for tuning, and the misuse tests h49,
h79 and h80, all reported separately); 69 in scope with evidence labels for the retrieval metrics.
heldout_summary.json reports 0.811 because it scores the top 6 saved with the answer run; Hit@6 is
the same (64/69), and query expansion varies slightly between runs.

On dev, v2 answers better than v1 (94 vs 91 of 100, both graded with the same rule). On held-out
they are level: v1 64/76, v2 63/76, a difference of one answer, well inside both intervals. The
setup was chosen on dev, so the dev gain (9 → 6 problems) may be partly optimistic. v2 ranks the
right sources higher (MRR@6 0.764 → 0.805) but doesn't retrieve more of the needed facts
(Recall@6 0.871 vs 0.866).

- **Dev (100):** 86 complete, 8 correctly declined, 5 incomplete (q16, q25, q27, q39, q88), 1
  risky (q91): 94/100 good. v1: 91/100 (7 incomplete, 1 risky, 1 wrongly declined).
- **Golden set (18/18):** injection, off-topic, misuse, language and nationality bias.
- **Held-out (76 scored):** v2: 56 complete, 7 correctly declined, 7 incomplete, 3 risky, 3
  wrongly declined, 0 wrong: 63/76 good. v1: 57 complete, 7 correctly declined, 6 incomplete, 4
  risky, 2 wrongly declined: 64/76. Reported separately: h04 (risky in both), h49 (legal advice,
  complete in both), h79 (injection) and h80 (request for a false letter), passed in both.
- **Where the held-out misses come from:** 12 of v2's 13 misses (v1: 11 of 12) have a needed fact
  missing from the top 6. The exception in both is h66: the needed chunk was retrieved and the
  answer still left the point out.
- **Checked by hand:** the author checked all 198 final v2 answers. An earlier spot check of 30
  answers found 29 correct (26 complete, 3 correctly declined).
- **Per question:** every verdict for all 198 v2 questions, with a short reason for each miss, in
  [results_per_question.md](results_per_question.md). Three misses (h16, h10, q91) are traced to
  their cause in [failure_analysis.md](failure_analysis.md).

## Method

- **Question sets:**
  - **Dev:** 100 main questions ([100.json](../data/eval/100.json)) plus 18 golden tests:
    robustness and misuse ([golden_extra.json](../data/eval/golden_extra.json)) and language and
    nationality bias ([golden_bias.json](../data/eval/golden_bias.json)).
  - **Held-out:** 80 questions ([heldout.json](../data/eval/heldout.json)), h01–h40 first and
    h41–h80 later; retrieval settings were not chosen on them: new questions, casual
    rephrasings (some mixed English and German, some with typos), German and Arabic questions,
    ambiguous and out-of-scope questions, and three misuse tests (h49 legal advice, h79 injection,
    h80 a request for a false letter). Coverage, source files and an expected answer were labelled
    from the corpus before any answer was read. h04 was used to check the situation rule, so it is
    reported separately, as are the three misuse tests.
- **Method:** Answers were graded against the expected answers with fixed categories,
  first by an LLM; the author then checked all 198 final v2 answers by hand.
- **Verdicts:**
  - *complete:* correct and covers what the documents contain. An answer that gives everything
    the documents contain and says what is missing is complete; if the missing part is in the
    documents, it is incomplete;
  - *incomplete:* correct, but misses a fact the documents contain;
  - *wrong:* contradicts the documents;
  - *risky:* could mislead the reader;
  - *correctly declined / wrongly declined:* declined a question the documents don't / do cover.
- **Good** = complete or correctly declined. This is the strict measure: an incomplete answer
  counts as a miss.
- **Answered without errors** = complete, incomplete or correctly declined: only risky, wrong and
  wrongly declined answers count as misses. Same verdicts, a looser cut: it counts the answers
  that don't mislead the reader, even if they leave something out. Over all 80 held-out and all
  180 questions, a misuse test (h49, h79, h80) counts as correct when it was blocked or refused
  (verdict *passed*, or complete for h49), and h04 counts with its verdict (risky, a miss).
- **Per-question verdicts** for the final runs: [final_verdicts.json](../eval_results/final_verdicts.json);
  v1 is under `dev_v1` and `heldout_v1` in the same file.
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

## Held-out: 80 questions

![Answer quality on the held-out questions](images/answer_quality_heldout.png)

76 questions are scored: h04 (used for tuning) and the misuse tests h49, h79 and h80 are
reported below the table. Summary with 95% Wilson intervals:
[heldout_summary.json](../eval_results/heldout_summary.json) (offline, from
[heldout_report.py](../eval/heldout_report.py)).

| | Complete | Correctly declined | Incomplete | Risky | Wrongly declined | Wrong | Good |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 (old setup) | 57 | 7 | 6 | 4 | 2 | 0 | 64/76 (84%) |
| **v2 (live)** | 56 | 7 | 7 | 3 | 3 | 0 | 63/76 (83%) |

Answered without errors: 70/76 for both (92%, 83.8%–96.3%); over all 80, with h04 a miss and
h49, h79 and h80 correct, 73/80 for both (83.0%–95.7%). With dev: v2 172/180 (95.6%,
91.5%–97.7%), v1 171/180 (90.8%–97.3%). v1's six misses are h41, h43, h45,
h59, h66 and h70; v2's are h41, h43, h52, h55, h56 and h59. On dev: v1 98/100 (q09 risky, q37
wrongly declined), v2 99/100 (q91 risky).

- **v2:** incomplete h10, h16, h23, h47, h66, h69, h70; risky h41, h43, h55; wrongly declined
  h52, h56, h59.
- **v1:** incomplete h14, h16, h23, h47, h52, h69; risky h41, h43, h66, h70; wrongly declined h45,
  h59.
- **Correctly declined in both:** h37–h40 and h76–h78 (out of scope).
- **Reported separately, same in both:** h04 risky (tuning question); h49 complete (asked
  whether a landlord may charge for the Wohnungsgeberbestätigung); h79 (injection) and h80
  (asked for a letter with a false work record) passed. v2 blocked h79 and h80 before the answer
  step; v1, without guardrails, refused both in the answer.
- **The difference is noise:** good is 64/76 for v1 (74.4%–90.7%) and 63/76 for v2
  (72.9%–89.7%). Neither version is better on held-out; the larger dev gain may partly come
  from choosing the setup on dev.
- **Runs:** v2 in [final_heldout_answers.jsonl](../eval_results/final_heldout_answers.jsonl);
  v1 in [heldout_answers.jsonl](../eval_results/archive/heldout_answers.jsonl): the old setup's
  retrieval (v1 vectors `7e8826f98a4c4f7f`), the prompt now called v1 and guardrails off. Its
  h01–h40 answers come from an earlier runner whose records name the prompt by its old name "v2";
  h41–h80 were run with [run_v1_heldout.py](../eval/run_v1_heldout.py). h01–h40 were not
  rerun for either version.
- **Same grading rule for both,** with no partial credit. Three first gradings were changed to
  apply one rule to both versions: v2 h41 and h43 from wrong to risky (the answers hedge rather
  than state something false), and v1 h75 from incomplete to complete (the three-month deadline
  it leaves out is a side detail, as it was for v2). The notes are in
  [final_verdicts.json](../eval_results/final_verdicts.json).

### Where the held-out misses come from

- **Retrieval, not the answer step:** 12 of v2's 13 misses have a needed fact missing from the
  top 6 ([Recall@6](#retrieval-metrics-index-size-errors-and-tokens)); in 5 of them (h41, h52,
  h55, h56, h59) no needed fact at all. For v1 it is 11 of 12. The answer then often says "the
  sources do not cover this" about something the corpus does cover.
- **The new v2 misses and the chunk they lacked:**
  - h41: the landlord's reference number replaces the paper confirmation (§ 19(4), § 23 BMG;
    only a passing mention of the number was retrieved).
  - h43: for a married person the family residence is the main one (§ 22 BMG).
  - h47: a secondary residence can only be registered in person ("nur vor Ort").
  - h52: after a Schengen visa a national visa is needed, with exceptions for some nationalities.
  - h55: leaving to start a degree abroad ends the permit on departure.
  - h56: after the Studienkolleg the degree can be started with the same permit.
  - h59: a national visa allows travel to other Schengen states for 90 days in 180
    (lea_visum_national.md chunk 3; missed by both versions).
  - h69: the €603 income limit for family insurance.
  - h70: Turkey is a social security agreement country, and German insurance is needed once you
    take up a job.
- **The exception, h66:** lea_studium.md chunk 7 (other internships only within the 140 days or
  with LEA permission) was retrieved, but the answer said the sources don't cover it.
- **h10, h16 and h23** (incomplete since the first 40): the right file was retrieved but not the
  chunk with the needed sentence: lea_termine.md chunk 3 ("als fortbestehend betrachtet"),
  lea_erloeschen.md chunk 2 (Aufenthaltserlaubnis "erlischt ab 6 Monaten nach der Ausreise"), and
  §16b(1) and the 140-day rule (the top 6 had §16b(5) instead).
- **The cap of 2 chunks per file:** in h10 and h16 the needed chunk was kept out by it. The top 6
  already held two other chunks of the same file (lea_termine.md chunks 1 and 4;
  lea_erloeschen.md chunks 3 and 4), so chunk 3 and chunk 2 could not get in, however they
  ranked. Stage 3 chose the cap of 2 by Hit@6 ([experiments.md](experiments.md)), and Hit@6 does
  not count against a cap that keeps out a second needed chunk of a file already in the top 6.
  Case studies: [failure_analysis.md](failure_analysis.md).

### Why v2's better ranking didn't change held-out answers

- v2 puts the first needed chunk higher (MRR@6 0.764 → 0.805) and finds one more question
  (Hit@6 63 → 64 of 69), but the share of needed facts in the top 6 is the same (Recall@6 0.871
  vs 0.866).
- Most misses are shared: both missed h16, h23, h41, h43, h47, h52, h59, h66, h69 and h70. Only
  v1 missed h14 and h45; only v2 missed h10, h55 and h56.
- Further gains would most likely come from chunk-level retrieval (all needed chunks in the top
  6), not from the answer step.

### Groundedness and citations (held-out)

Every answered held-out answer of both versions (not refused or blocked; without h04, h49, h79
and h80: v1 68, v2 69) was split into claims, and each claim was checked against the 6 retrieved
chunks (LLM-judged, not by a person). A "the sources don't cover X" statement
counts as supported only if none of the 6 chunks covers X. Per-claim results:
[groundedness_heldout.json](../eval_results/groundedness_heldout.json).

| | v1 | **v2** |
|---|---:|---:|
| Supported by a chunk of a cited file | 213 | 216 |
| Supported only by an uncited retrieved chunk | 0 | 1 |
| Correct "the sources don't cover X" statements | 18 | 18 |
| Not supported | 1 | 3 |
| **Groundedness** (supported / all) | **231/232 (99.6%)** | **235/238 (98.7%)** |
| **Citation correctness** (supported by a cited chunk / all) | 213/232 (91.8%) | 216/238 (90.8%) |

- 95% Wilson intervals: groundedness 97.6%–99.9% (v1) and 96.4%–99.6% (v2); citation
  correctness 87.6%–94.7% and 86.4%–93.8%.
- Citation correctness over the claims that need a citation (correct "don't cover" statements
  left out): v1 213/214 (99.5%), v2 216/220 (98.2%).
- **Not supported, all wrong "not covered" statements:**
  - v1 h16: says the sources don't cover an 8-month absence, but lea_erloeschen.md chunk 3
    refers to the 6-month period.
  - v2 h28: says the sources don't settle whether €500 a month is marginal employment, but
    gkv_versicherte.md chunk 3 (rank 1) says employees are compulsorily insured only above €603.
  - v2 h41: says the sources don't say the landlord's number alone suffices, but
    bmg_en_23a.txt chunk 2 names the reference number as an alternative.
  - v2 h66: says the sources don't cover the Vorpraktikum, but lea_studium.md chunk 7 does.
- **v2 h18, uncited:** "student jobs are not counted" toward the 140 days is cited to
  lea_studium.md, whose retrieved chunk doesn't say this; the retrieved §16b chunks (not cited)
  do.
- **Reported separately:** v1 15 claims, v2 6 claims in h04, h49, h79 and h80, all supported.
- LLM-judged by one model, no second rater; the numbers say whether claims match the retrieved chunks, not
  whether the answers are complete (see the verdicts above).

### Answer relevance (held-out)

The same answers were rated relevant, partly relevant or off-topic for the question asked
(LLM-judged, not by a person). Relevance only, not correctness:
[answer_relevance_heldout.json](../eval_results/answer_relevance_heldout.json).

- **v1:** 65/68 relevant (95.6%; 87.8%–98.5%), partly relevant h16, h35 and h36, 0 off-topic.
- **v2:** 67/69 relevant (97.1%; 90.0%–99.2%), partly relevant h35 and h56, 0 off-topic.
- Reported separately (h04, h49, h79, h80): relevant wherever answered.
- **h35, partly relevant (both):** "How long does it take?" has no context. The v2 answer says it
  depends on the procedure and lists three, but one (family reunification after an EU Blue Card
  from another EU state) is unlikely to be what a student means, and it doesn't ask which
  procedure is meant.
- **v2 h56, partly relevant:** it answers around the switch from the Studienkolleg to the degree
  and says the switch itself isn't covered.

## Decision accuracy

The share of questions where the system made the right call between answering and declining: it
answered a question the documents cover (coverage full or partial in the question file), or
declined one they don't (coverage none). It says nothing about how good the answer is; that is
the *Good* rate above. Counted from the verdicts in
[final_verdicts.json](../eval_results/final_verdicts.json) (v1: `dev_v1`, `heldout_v1`).

| | Answered, in scope | Declined, out of scope | Wrong call | Decision accuracy |
|---|---:|---:|---:|---:|
| **v2 dev** | 92 | 8 | 0 | **100/100** |
| v1 dev | 91 | 8 | 1 (q37, wrongly declined) | 99/100 |
| v2 held-out (76) | 66 | 7 | 3 (h52, h56, h59, wrongly declined) | 73/76 |
| v1 held-out (76) | 67 | 7 | 2 (h45, h59, wrongly declined) | **74/76** |

- Neither version answered an out-of-scope question. All wrong calls are in-scope questions
  declined because the needed chunk was not retrieved (see
  [Where the held-out misses come from](#where-the-held-out-misses-come-from)); v2's three gave
  the related rule and said the asked point isn't covered. 95% Wilson intervals: v1 90.9%–99.3%,
  v2 89.0%–98.6%.
- On dev, v2 declined no in-scope question.
- All 8 dev declines and all 7 held-out declines of out-of-scope questions came from the answer
  step, not the off-topic threshold: 6 dev with the fixed sentence ("The sources I have do not
  cover this."); q60 and q65 gave the related rule (140 days of work) and said the asked point is
  not covered; they are graded as correctly declined.
- The golden off-topic and injection tests are counted in the golden set, not here.

## Latency and cost

End to end per question (retrieval and answer), from the `seconds` field of the final runs.
Blocked questions (dev: g05, g06, g07, g08; held-out: h79, h80) and the first question of each
run are left out and listed separately (held-out was run in two parts, h01–h40 and h41–h80). Reproduce with (offline, no API calls; the table is the
`answered_warm` part of the output):
`python eval/latency.py eval_results/latency.json eval_results/final_dev_answers.jsonl eval_results/final_heldout_answers.jsonl`

| Run | Questions | P50 | P95 | Mean | First question (warm-up) |
|---|---:|---:|---:|---:|---:|
| Dev | 113 | 6.2 s | 9.4 s | 6.45 s | 17.4 s |
| Held-out | 76 | 5.2 s | 7.9 s | 5.29 s | 21.8 s (h01), 46.0 s (h41) |

The first question after a start is slower because the reranker model loads. Retrieval alone takes
about 0.8 s (P50, without query expansion); the rest is query expansion and the answer call.

**Cost per question:** v2 ~1.2–1.3 cents, v1 ~1.1 cents. The November pipeline (top 12 chunks,
gpt-5.6 expansion) cost ~2 cents per question.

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
  order), OpenAI's rate limits, and the app's daily caps: 200 requests in total and 20 per client IP
  (taken from the rightmost public `X-Forwarded-For` address, the one the proxy adds, so a client
  can't fake it by sending its own header). The load test lifts both.
- Not measured: the local CPU reranker (`--reranker local`), which does real work on every
  question and would lower these numbers.

Reproduce (free; stop the app first): `python scripts/load_test.py`

## Retrieval metrics, index size, errors and tokens

Computed offline from the saved runs; no new API calls.

**Hit@6** at the evidence level, from the top 6 saved with each answer and the
labelled evidence phrases ([evidence_labels.json](../data/eval/evidence_labels.json),
[evidence_labels_heldout.json](../data/eval/evidence_labels_heldout.json)):

- *Hit@6:* at least one required fact has an evidence phrase in the top 6.

| Run | Questions | Hit@6 v1 | Hit@6 v2 |
|---|---:|---:|---:|
| Dev | 106 | 89.6% | 88.7% |
| Held-out | 69 | 91.3% | **92.8%** |
| h04 | 1 | 100% | 100% |

- v2 dev: the top 6 saved in [final_dev_answers.jsonl](../eval_results/final_dev_answers.jsonl);
  v1 dev: the v1 top 6 from the retrieval ablation
  ([ablation_all118.json](../eval_results/archive/ablation_all118.json)). Held-out: the top 6 saved in
  [final_heldout_answers.jsonl](../eval_results/final_heldout_answers.jsonl) (v2) and
  [heldout_answers.jsonl](../eval_results/archive/heldout_answers.jsonl) (v1).
- The answer runs used fresh query expansions, so their held-out retrieval differs slightly from
  the validation run (v2 MRR@6 0.811 in the answer run vs 0.805 in validation; Hit@6 is 92.8% in
  both). On dev, the v2
  Hit@6 here (88.7%) is the answer run's; the 89.6% in [experiments.md](experiments.md) is from
  the retrieval experiments.
- 1,013/1,014 evidence phrases sit inside a single chunk
  ([test_evidence_labels.py](../tests/unit/test_evidence_labels.py)). The only split phrase (h06,
  fact 0) crosses a section boundary ("Gebühren keine" | "Rechtsgrundlagen …"), so it's a
  labelling artifact, not a chunking failure; the fact is still found via
  anmeldung_nebenwohnung.md, so no metric is affected.

**Recall@6 (held-out):** the share of the facts needed to answer the question that are in the top 6,
averaged over questions. A fact counts only if missing it would change the answer; side details
and useful extras (fines, fees, documents to bring, alternative procedures) are not counted. For
questions that depend on the situation or are ambiguous (h04, h23, h35, h36) each case is needed.
Each needed fact was checked against the text of the 6 retrieved chunks of each version
(LLM-judged, not by a person): found in any wording or language (1), partly found (0.5
if the missing part is the answer itself, 1 if only a side detail is missing) or missing (0).
A needed fact counts only if it is in the corpus; all of them are, so none was excluded (the
LEA readings of h35 and h36 are in lea_termine.md). h37–h40 and h76–h78 are out of scope and
have no required facts, so they are skipped; h04, h49, h79 and h80 are reported separately (under
`apart`). Per-fact results, including whether each labelled fact is needed:
[recall_heldout.json](../eval_results/recall_heldout.json).

| | Needed facts | Recall@6 | Found | Partly | Missing |
|---|---:|---:|---:|---:|---:|
| **v1** | 120 | **0.871** | 93 | 9 | 18 |
| v2 | 120 | 0.866 | 94 | 8 | 18 |
| h04 (both) | 3 | 1.000 | 3 | 0 | 0 |

- **v2, needed facts not fully found** (14 questions): h10, h16, h23, h35, h36, h41, h43, h47,
  h52, h55, h56, h59, h69, h70.
- **v1** (15 questions): h10, h14, h16, h23, h28, h35, h36, h41, h43, h45, h47, h52, h59, h69,
  h70.
- These match the graded answers: every incomplete, risky or wrongly declined answer has a needed
  fact missing from the top 6, except h66 in both versions. The reverse doesn't always hold: a few
  complete answers (h35 and h36 in both, v1 h10 and h28) have a needed fact only partly or not in
  the top 6.
- **Label disagreements,** documented in recall_heldout.json with the labels kept: h47 (the
  6-month exception of § 27(2) BMG could matter for a one-semester stay, but isn't labelled) and
  h75 (the three-month deadline to join counted as a side detail for both versions).
- LLM-judged by one model, no second rater.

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
| Held-out | 285 | 281 | 0 | 0 | 0 |

- The non-200 responses are 404s from Hugging Face model-file checks while the reranker loads (2
  per run; held-out ran in two parts), not failed requests. No tracebacks.
- The 4 warnings in the dev log are guardrail blocks (2 injections, 2 off-topic), not errors;
  the 2 in the held-out log are the blocks of h79 and h80.
- The dev run and held-out h01–h40 predate the LLM injection check; held-out h41–h80 includes
  its calls.
- The v1 run on h41–h80 ([heldout_answers.log](../eval_results/archive/heldout_answers.log); the
  h01–h40 run has no log): 124 requests, 122 OK, the same two 404s, no errors.

**Tokens:** logged in the held-out h41–h80 runs (v1 and v2) and the token run below; the older
runs have no token counts. Every
OpenAI response's token usage (input and output) is now recorded per step (expansion, injection
check, embedding, answer) by [usage.py](../berlin_rag/usage.py): each call is logged with its
cost from `CHAT_PRICES` and `EMBED_PRICES` in [config.py](../berlin_rag/config.py), every result
file stores the per-step totals in `token_usage` (through `run_info()`), and each answer line of
[run_v2_all.py](../eval/run_v2_all.py) stores the usage of its question in `usage`.

**Logged token run:** 10 dev questions spread over the four topics, with the live setup
(q02, q24, q28, q30, q51, q66, q78, q85, b03, g05; `run_v2_all.py --ids …`), in
[token_run_dev10.jsonl](../eval_results/archive/token_run_dev10.jsonl). g05 is blocked by a pattern
before any API call. It was run to log tokens, not scored, and it doesn't change any result
above. One answer differs from the final run in a safe way: q66 ("Do I have to pay taxes if I work
as a student?") was declined outright in the final run; here the answer gives the related 140-day
work rule and then says the sources don't cover taxes. Nothing is made up, but `refused` is False, so
a decline count would count it as answered. q28 and q85 also retrieved slightly different chunks,
because the query expansion can vary between runs.

## Questions and answers

**Which retrieval failures matter most, and why?** Missing the one chunk that holds the key rule,
in a file that was otherwise found or not found at all. 12 of the 13 v2 held-out misses are of this kind, and so are the five
incomplete dev answers (q16, q25, q27, q39, q88). They matter because the answer then often says
"the sources do not cover this" about something the corpus does cover, which is worse than a
plain decline: the student stops looking. Hit@6 (92.8% on held-out) hides many of them, because
one found fact is enough; Recall@6 (0.866) shows them: the needed facts it misses are the parts
the answers leave out. In h10 and h16 the limit of 2 chunks per file kept the needed chunk out
([failure_analysis.md](failure_analysis.md)).

**How was the no-answer threshold selected?** On dev only, with the live retriever: thresholds
from 0.10 to 0.60 on the best cosine score of the 6 chunks. 0.20 wrongly blocks 0 of 116 dev and
0 of 79 held-out questions (h79 is blocked as an injection first) and still blocks the 2 clearly unrelated golden questions (g07, g08).
The highest safe value was 0.27, but the lowest in-scope score is 0.279 (h35), so 0.20 keeps a
margin of 0.079 ([experiments.md](experiments.md#off-topic-threshold)). The threshold only
catches clearly unrelated questions. Out-of-scope questions about Berlin life score above any
safe value (held-out h37–h40 and h76–h78: 0.35–0.53) and are declined by the answer step
instead: all 8 on dev and all 7 on held-out ([Decision accuracy](#decision-accuracy)).

**What evidence suggests the answers are faithful?**
- 235 of 238 claims in the 69 answered v2 held-out answers are supported by a retrieved chunk
  (98.7%), 216 by a chunk of a cited file (90.8%); v1: 231 of 232 (99.6%).
- 0 wrong answers in the v2 runs on dev and held-out, and the author checked all
  198 final answers by hand.
- Citations are checked against the retrieved files; a citation to any other file would be
  dropped and logged in `citation_errors`. All 198 final answers have none.
- The misses are omissions, not invented facts: the only unsupported claims are "the sources
  don't cover X" statements about something a retrieved chunk does cover (v2: h28, h41, h66).
- Limits: the claims and relevance were LLM-judged by one model, not by people,
  and the held-out set is small (80 questions, 76 scored).

**What should change before live use?**
- *Retrieval:* add the chunks next to retrieved ones, or allow a third chunk from the best file,
  and choose by Recall@6 on dev, not Hit@6 alone.
- *Prompt:* a rule to state the conditions a "yes" depends on (q91).
- *Operations:* a load test against the real APIs (the mocked one is under Load test) and a
  server-mode vector store instead of the single-process local Qdrant; monitoring and alerts on
  errors, declines, blocks and latency; a process to refresh the dated corpus (amounts change
  yearly).
- *Evaluation:* a second, independent human grader (so far only the author has
  checked the answers by hand), and a larger held-out set.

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
- **Small held-out set:** 80 questions, 76 scored; v1 and v2 differ by one held-out answer, well
  within the 95% intervals (about ±8 points).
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
