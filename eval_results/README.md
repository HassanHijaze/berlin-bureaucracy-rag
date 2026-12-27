# eval_results/

Result files of the evaluation. What the numbers mean: [docs/evaluation.md](../docs/evaluation.md).
"v2" is the live setup; "v1" the previous one. Files marked *local* are git-ignored caches. Each
line says which number in the [README](../README.md) or in [docs/](../docs/) the file produces;
"none" means the file is an input or supports a detail in docs/ only. Where each number appears is
listed in [eval/README.md](../eval/README.md#where-the-readme-numbers-come-from).

## Top level: final results

| File | What it is | Number it produces (README or docs) |
|---|---|---|
| `heldout_summary.json` | all held-out metrics for v1 and v2, with Wilson intervals | 63 of 76 good (83%, 72.9–89.7%), 7 incomplete, 3 risky, Recall@6 0.866; the held-out answer chart |
| `groundedness_heldout.json` | held-out claims checked against the retrieved sources, v1 and v2 | 98.7% of 238 claims supported |
| `recall_heldout.json` | held-out Recall@6 per question, v1 and v2 | Recall@6 0.866 (copied into `heldout_summary.json`) |
| `answer_relevance_heldout.json` | held-out answer relevance, v1 and v2 | none |
| `final_verdicts.json` | every verdict, v1 and v2 | the verdicts behind the held-out counts |
| `answer_quality.json` | answer totals, cost and latency per set | ~1.2–1.3 cents per question; the dev answer chart |
| `latency.json` | end-to-end latency per run | P50 5.2 s, P95 7.9 s (held-out, warm) |
| `final_heldout_answers.jsonl` / `.txt` / `final_heldout.log` | final v2 run, 80 held-out questions (h01–h40 and h41–h80, run in two parts and appended); the log has tokens and cost per call | the answers behind the held-out counts |
| `final_dev_answers.jsonl` / `.txt` / `final_dev.log` | final v2 run, 118 dev questions | 118 answers in the run files |
| `guardrails_test_owasp_tags.json` | adversarial test set with the OWASP cases, with the Unicode tag rule | 28/30 attacks caught, 0/27 false blocks |
| `guardrails_test_owasp.json` | the same set, first run before the Unicode tag rule | none (26/30 in docs/evaluation.md) |
| `offtopic_scores_v2.json` | off-topic scores and thresholds, dev and held-out (*local:* `offtopic_cache.sqlite`, `offtopic_query_vectors.npy`) | none (the 0.20 threshold is in docs/experiments.md) |
| `load_test.json` | mocked load test | 3.77 req/s at 20 users, P95 5.35 s, 0 errors |
| `reranker_parity.json` | local vs Pinecone reranker on 40 dev questions | same top 6 on 39 of 40 |
| `reranker_parity_pinecone.json` | the Pinecone reranker scores of that comparison | none |
| `heldout_expansions.json` | saved held-out query expansions (input of the validation stage) | none |
| `component_rankings.json` | per-question top 20 of every retrieval variant (dev and held-out) and the chunks holding each labelled fact, from [component_cost.py](../eval/component_cost.py) | the "What the reranker fixes" example (q02, `bmg_de_17.txt#0` rank 9 → 1) |
| `component_cost.json` | retrieval per variant on dev and held-out, cost per step of the dev answer run, logged step timings, from [component_cost.py](../eval/component_cost.py) | the "What each component buys" table (dev and held-out MRR@6 per component, added retrieval latency, the BM25 verdict: dev MRR@6 0.695 with vs 0.705 without BM25, Hit@6 83.0% → 90.6%), the full-answer P50 5.3 s (limit 1.06 s), the expansion call 1.02 s and the reranker step 1.33 s (logged timings; 0.69 s in the cached replay), the cost split 1.37 cents (answer 1.3494, expansion 0.0139, injection check 0.0092, embedding 0.0002; $13.73 per 1,000 questions), BM25 lowering dev MRR@6 0.642 → 0.595, tokens per question (2,636 / 273 in total, answer model 2,210 / 233), the corpus size 102,956 tokens (about 47 times the answer input), MRR points per +10% latency (1.47 reranker, 0.62 expansion), the component chart and the context-growth chart |
| `v2_verdicts/verdicts_all100.json`, `verdicts_golden.json` | earlier dev and golden grading of the v1 dev answers | none |

## experiments/

| File | What it is | Number it produces (README or docs) |
|---|---|---|
| `stage3.json` / `.jsonl` | fusion × reranker pool × top k × cap × twins (288 rows, dev) | 663 chunks |
| `stage1_describe.json` / `.jsonl` / `.md` | chunk descriptions, dev | none (docs/experiments.md) |
| `validate.json` / `.md` | held-out retrieval of v1, v2 and v2 without descriptions | held-out MRR@6 0.805 |
| `v1_ablation.json` | v1 setup re-scored per step, dev | none (docs/experiments.md) |
| `stage1.json` / `.jsonl`, `stage1_tables.md` | 36 chunkings, dev | none (docs/experiments.md) |
| `stage2.json` / `.jsonl`, `stage2_tables.md` | embedding model and query form, dev | none (docs/experiments.md) |
| `stage3b.json` / `.jsonl` | faiss IVF vs exact search, dev | none (docs/experiments.md) |
| `scoreboard.md` | best row per stage | none |
| *local:* `cache/`, `indexes/` | experiment caches and chunk indexes | none |

## archive/

Superseded, kept for traceability. No current README number comes from these files.

| File | What it is |
|---|---|
| `heldout_answers.jsonl` / `heldout_answers.log` | v1 held-out answers, 80 questions; the log covers h41–h80 only |
| `v2_all_answers.jsonl` | v1 dev answers ("v2" there is the prompt version) |
| `ablation_all118.json` | saved v1 rankings per step (input of `v1_ablation.json`) |
| `offtopic_scores.json` | v1 off-topic scores |
| `token_run_dev10.jsonl` | 10-question token run |
| `guardrails_test.json` | first guardrail measurement, original 20 attacks, before the OWASP cases |
