# eval_results/

Result files of the evaluation. What the numbers mean: [docs/evaluation.md](../docs/evaluation.md).
"v2" is the live setup; "v1" the previous one. Files marked *local* are git-ignored caches.

- **Final runs (v2, live setup):** `final_dev_answers.jsonl` / `.txt` / `final_dev.log` (118 dev questions) and `final_heldout_answers.jsonl` / `.txt` / `final_heldout.log` (40 held-out).
- **Verdicts and answer quality:** `final_verdicts.json` (every verdict, v1 and v2), `answer_quality.json` (totals, cost, latency), `groundedness_heldout_v2.json`, `answer_relevance_heldout_v2.json`, `recall_heldout.json` (held-out Recall@6, v1 and v2).
- **Retrieval experiments:** `experiments/` (stage results `stage*.json` / `.jsonl` / `.md`, `scoreboard.md`, held-out `validate.json` / `.md`, `v1_ablation.json`; *local:* `experiments/cache/`, `experiments/indexes/`).
- **Guardrail tests:** `guardrails_test.json` (adversarial set), `guardrails_test_owasp.json` (first OWASP run), `guardrails_test_owasp_tags.json` (with the Unicode tag rule), `offtopic_scores_v2.json` (off-topic threshold; *local:* `offtopic_cache.sqlite`, `offtopic_query_vectors.npy`).
- **Load, cost and reranker checks:** `load_test.json` (mocked load test), `token_run_dev10.jsonl` / `.txt` / `.log` (10-question token run), `reranker_parity.json` and `reranker_parity_pinecone.json` (local vs Pinecone reranker).
- **Older v1 runs, kept for comparison:** `v2_all_answers.jsonl` (v1 dev answers; "v2" there is the prompt version), `heldout_answers.jsonl`, `heldout_expansions.json`, `heldout_scores.json`, `heldout_verdicts.json`, `v2_verdicts/` (earlier dev and golden grading), `ablation_all118.json`, `offtopic_scores.json`.
