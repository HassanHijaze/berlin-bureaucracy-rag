# eval_results/

Result files of the evaluation. What the numbers mean: [docs/evaluation.md](../docs/evaluation.md).
"v2" is the live setup; "v1" the previous one. Files marked *local* are git-ignored caches.

## Top level: final results

- **Final runs (v2, live setup):** `final_dev_answers.jsonl` / `.txt` / `final_dev.log` (118 dev questions) and `final_heldout_answers.jsonl` / `.txt` / `final_heldout.log` (80 held-out: h01–h40 and h41–h80, run in two parts and appended).
- **Verdicts and answer quality:** `final_verdicts.json` (every verdict, v1 and v2), `answer_quality.json` (totals, cost, latency), `heldout_summary.json` (all held-out metrics for v1 and v2 with Wilson intervals), `groundedness_heldout.json` and `answer_relevance_heldout.json` (held-out claims and relevance, v1 and v2), `recall_heldout.json` (held-out Recall@6, v1 and v2), `latency.json` (latency per run).
- **Guardrail tests:** `guardrails_test_owasp.json` (adversarial set with the OWASP cases, first run), `guardrails_test_owasp_tags.json` (with the Unicode tag rule), `offtopic_scores_v2.json` (off-topic threshold; *local:* `offtopic_cache.sqlite`, `offtopic_query_vectors.npy`).
- **Load and reranker checks:** `load_test.json` (mocked load test), `reranker_parity.json` and `reranker_parity_pinecone.json` (local vs Pinecone reranker).
- **Held-out query expansions:** `heldout_expansions.json` (used by the validation stage).
- **Earlier dev grading:** `v2_verdicts/` (earlier dev and golden grading of the v1 dev answers).
- **Retrieval experiments:** `experiments/` (stage results `stage*.json` / `.jsonl` / `.md`, `scoreboard.md`, held-out `validate.json` / `.md`, `v1_ablation.json`; *local:* `experiments/cache/`, `experiments/indexes/`).

## archive/

v1 and superseded runs, kept for comparison: `heldout_answers.jsonl` / `heldout_answers.log` (v1 held-out answers, 80 questions; the log covers h41–h80 only), `v2_all_answers.jsonl` (v1 dev answers; "v2" there is the prompt version), `ablation_all118.json`, `offtopic_scores.json` (v1 off-topic scores), `token_run_dev10.jsonl` (10-question token run), `guardrails_test.json` (first guardrail measurement, original 20 attacks, before the OWASP cases).
