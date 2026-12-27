# eval/

The evaluation code: retrieval experiments, answer runs, guardrail tests, reports and charts.
Nothing here is used by the live app. Settings were chosen on the dev questions (`data/eval/100.json`
plus the golden tests); the held-out questions (`data/eval/heldout.json`) were never used to choose
a retrieval setting, only to report. What every output file contains is described in
[eval_results/README.md](../eval_results/README.md).

## Scripts by purpose

"Archived: kept for history" marks scripts whose output now lives in `eval_results/archive/`; they
are not needed to reproduce the current numbers. Costs come from the docs; "not recorded" means no
measured figure exists.

### Retrieval experiments

| Script | What it measures | Reads | Writes | Calls an API? | Approx. cost |
|---|---|---|---|---|---|
| [experiments/run.py](experiments/run.py) (`python -m eval.experiments.run --stage …`) | Command line for every stage below; `--dry-run` prints plan and bill, `--offline` uses the cache only, paid steps need `--yes` | [experiments/grid.json](experiments/grid.json), dev questions, `data/eval/evidence_labels.json` | `eval_results/experiments/` (stage files, `scoreboard.md`, cache) | Only uncached steps: OpenAI embeddings and gpt-4.1-mini (expansions, descriptions) | Printed by `--dry-run`; not recorded |
| [experiments/validate.py](experiments/validate.py) (`--stage validate`) | Held-out retrieval of v2, v2 without descriptions and v1 (Hit@6, MRR@6, latency); reports, never chooses | `data/eval/heldout.json`, `evidence_labels_heldout.json`, `eval_results/heldout_expansions.json`, `archive/heldout_answers.jsonl`, `archive/ablation_all118.json` | `eval_results/experiments/validate.json`, `validate.md` | Only if held-out expansions or vectors are not cached (gpt-4.1-mini, embeddings) | not recorded |
| [experiments/v1_ablation.py](experiments/v1_ablation.py) | Re-scores the saved v1 rankings (BM25, semantic, hybrid, + reranker) at the evidence level on 106 dev questions | `archive/ablation_all118.json`, `evidence_labels.json` | `eval_results/experiments/v1_ablation.json` | No | free |
| [experiments/export_vectors.py](experiments/export_vectors.py) | Writes the live descriptions file and vector cache from the experiment cache | experiment cache, live corpus | `data/cache/` descriptions and `vectors_<fingerprint>.npy` | No (stops if a vector is missing) | free |
| [retrieval_ablation.py](retrieval_ablation.py) | File-level ablation on 118 questions: BM25, semantic, hybrid, hybrid + reranker (v1 setup). **Archived: kept for history** | `data/eval/` questions, `archive/v2_all_answers.jsonl`, `eval_results/v2_verdicts/` | `ablation_all118.json` (now in `archive/`), query vectors, log | Yes, unless `--reuse`: gpt-4.1-mini expansion and one embedding per question | not recorded |
| Helpers: [auto.py](experiments/auto.py), [cache.py](experiments/cache.py), [chunkers.py](experiments/chunkers.py), [common.py](experiments/common.py), [describe.py](experiments/describe.py), [ivf.py](experiments/ivf.py), [metrics.py](experiments/metrics.py), [retrieval.py](experiments/retrieval.py), [stages.py](experiments/stages.py) | `--stage all --auto` order and picks; SQLite caches; chunkers; paths and labels; chunk descriptions (gpt-4.1-mini); faiss IVF; metrics and tie rule; fusion and caps; stage plans and result files | – | – | describe.py and cache.py call OpenAI for uncached items | – |

Main entry points of [experiments/stages.py](experiments/stages.py):

| Stage (`--stage`) | Function | What it does | Writes (in `eval_results/experiments/`) |
|---|---|---|---|
| `smoke` | `smoke` | Free end-to-end check on real data, no API calls | – |
| `expansions` | `import_expansions` | Imports saved query expansions (free) | `cache/expansions.json` |
| `1` | `stage1` | 36 chunkings; hybrid 70/30, reranker on the top 20, top 6, cap 2 | `stage1.json` / `.jsonl`, `stage1_tables.md` |
| `1 --rerank` | `stage1_rerank` | Reranks the top chunkings, marks the best | `stage1_rerank` files |
| `1 --describe` | `stage1_describe` | Adds chunk descriptions to chosen chunkings and re-scores them | `stage1_describe.json` / `.jsonl` / `.md` |
| `2` | `stage2` | Embedding models × query forms on the chosen chunkings | `stage2.json` / `.jsonl`, `stage2_tables.md` |
| `3` | `stage3` | Retrieval grid (fusion, reranker pool, top k, cap, twins) on one index | `stage3.json` / `.jsonl` |
| `3b` | `stage3b` | faiss IVF instead of exact dense search, for one setting | `stage3b.json` / `.jsonl` |
| `all --auto` | `auto.run_all` | Runs every stage in order and picks each winner | all of the above, `scoreboard.md` |

### Answer evaluation

| Script | What it measures | Reads | Writes | Calls an API? | Approx. cost |
|---|---|---|---|---|---|
| [run_v2_all.py](run_v2_all.py) | Final answer run with the live setup on dev (118) or held-out; logs tokens and cost per step; `--dry-run` prints the expected cost | `data/eval/` question files, `data/cache/` vectors | the given LOG, JSONL and TXT (the `final_*` files were written by it) | Yes: gpt-5.6 answer, gpt-4.1-mini expansion and injection check, embeddings; `--dry-run` makes none | ~1.2–1.3 cents per question |
| [answer_cost.py](answer_cost.py) | Cost estimate used by `run_v2_all.py --dry-run` (library, no command line) | `final_dev_answers.jsonl`, prompts | – | No | free |
| [run_v1_heldout.py](run_v1_heldout.py) | Answer run with the old v1 setup on held-out questions, for comparison. **Archived: kept for history** (its output is `archive/heldout_answers.jsonl`) | `data/eval/heldout.json`, v1 vector cache | the given log and JSONL | Yes: gpt-5.6, gpt-4.1-mini, embeddings | ~1.1 cents per question |
| [heldout_report.py](heldout_report.py) | All held-out metrics for v1 and v2 with Wilson intervals: good, answered without errors, decision accuracy, Hit@6, MRR@6, Recall@6, groundedness, relevance | `final_heldout_answers.jsonl`, `archive/heldout_answers.jsonl`, `final_verdicts.json`, `recall_heldout.json`, `groundedness_heldout.json`, `answer_relevance_heldout.json`, evidence labels | `eval_results/heldout_summary.json` | No | free |
| [latency.py](latency.py) | P50, P95 and mean seconds per question (warm and cold), per-stage timings from logs | the answer runs given as arguments | the given OUT_JSON (`eval_results/latency.json`) | No | free |
| [component_cost.py](component_cost.py) | Per component on the 106 dev questions (verdicts) and the held-out questions (confirmation): Hit@6, MRR@6 and retrieval latency of eight variants (semantic only, BM25 only, hybrid, + reranker, + descriptions, without query expansion, semantic only + reranker, and that with descriptions), and the per-question top 20 of each with the chunks holding each labelled fact; `--fixes` (free, saved rankings only) lists the dev facts the reranker moves into the top 6; with `--answers --set dev|heldout`, cents per step (expansion, injection check, embedding, answer) from one answer run; `--timings` (free, saved files only) adds step timings from `final_dev.log`, the full-answer P50/P95 and mean tokens of each answer run, and the tokens of the full corpus (tiktoken); `--dry-run` prints the expected cost | `data/eval/` dev question files, `evidence_labels.json`, `heldout.json`, `evidence_labels_heldout.json`, `heldout_expansions.json`, experiment caches, `final_heldout.log` (dry run), `heldout_summary.json` | `eval_results/component_cost.json`, `eval_results/component_rankings.json` (retrieval part) | Retrieval part: no (cache only, local reranker for new pairs; `--yes` embeds missing query vectors, well under a cent). `--answers --yes`: gpt-5.6, gpt-4.1-mini, embeddings | retrieval free; answer run ~$1.30 dev, ~$0.93 held-out (dry-run estimate from `final_heldout.log`) |

The verdicts (`final_verdicts.json`), groundedness, relevance and Recall@6 judgements were made
by an LLM and stored as files; no script in this folder produces them.

### Guardrails

| Script | What it measures | Reads | Writes | Calls an API? | Approx. cost |
|---|---|---|---|---|---|
| [guardrails_eval.py](guardrails_eval.py) | Attacks caught, false blocks (Wilson intervals), PII recall and precision, per split | `data/eval/adversarial.json` | `--out` JSON (`guardrails_test_owasp*.json`) | Offline by default (regex layer only); `--llm-check` calls gpt-4.1-mini | about 0.01 cents per question checked |
| [offtopic_threshold_live.py](offtopic_threshold_live.py) | Best semantic score of the 6 retrieved chunks for in- and out-of-scope questions; the highest threshold with 0 false blocks | dev and held-out question files, experiment cache, `heldout_expansions.json` | `eval_results/offtopic_scores_<setup>.json`, `offtopic_cache.sqlite` | Dev: no; held-out: one expansion and one embedding per question the first time (asks for `--yes`) | not recorded |
| [offtopic_threshold.py](offtopic_threshold.py) | The same measure for the v1 setup. **Archived: kept for history** | `archive/ablation_all118.json`, `archive/heldout_answers.jsonl` | OUT_JSON (`offtopic_scores.json`, now in `archive/`), query vectors | Yes, unless `--reuse`: embeddings and held-out expansions | not recorded |
| [reranker_parity.py](reranker_parity.py) | Local reranker vs Pinecone-hosted, same top 6 on 40 dev questions | `data/eval/100.json`, experiment cache | `eval_results/reranker_parity.json`, `reranker_parity_pinecone.json` (saved responses) | Pinecone only, with `--yes`; reruns use the saved responses | 40 of the free plan's 500 monthly rerank requests |

### Reports & charts

| Script | What it measures | Reads | Writes | Calls an API? | Approx. cost |
|---|---|---|---|---|---|
| [make_charts.py](make_charts.py) | The README and docs charts | `eval_results/experiments/stage1.json`, `stage2.json`, `stage3.json`, `stage1_describe.json`, `validate.json`, `v1_ablation.json`, `component_cost.json` (if present), `offtopic_scores_v2.json`, `answer_quality.json`, `heldout_summary.json` | `docs/images/*.png` | No | free |
| [build_per_question.py](build_per_question.py) | One row per question with its verdict and a reason for each miss | `final_verdicts.json`, `data/eval/` question files | `docs/results_per_question.md` | No | free |

### Load test

| Script | What it measures | Reads | Writes | Calls an API? | Approx. cost |
|---|---|---|---|---|---|
| [../scripts/load_test.py](../scripts/load_test.py) | Requests per second, P50/P95 latency and errors at 1, 5, 10 and 20 concurrent users, with OpenAI and Pinecone stubbed | live corpus and vector cache | `--out` JSON (`eval_results/load_test.json`) | No: every external call is a fake (`--reranker local` loads the real model, free) | free |

## Where the README numbers come from

The README shows the main numbers; the rest are in `docs/`.

| Number | Appears in | Produced by | Result file |
|---|---|---|---|
| 76 scored held-out, 63 good (83%, 72.9–89.7%); 7 incomplete, 3 risky | README | `heldout_report.py` (from the verdicts: LLM-judged, then all checked by hand) | `eval_results/heldout_summary.json` |
| No answer graded "wrong" (contradicts the documents) | docs/evaluation.md | Verdicts: LLM-judged, then all checked by hand (no script) | `eval_results/final_verdicts.json` |
| 98.7% of claims supported, 238 claims | README | LLM-judged claims (no script), summarised by `heldout_report.py` | `eval_results/groundedness_heldout.json` |
| 12 of 13 misses lack a needed fact in the top 6 | README | LLM-judged fact check (no script) | `eval_results/recall_heldout.json`, `final_verdicts.json` |
| Latency P50 5.2 s, P95 7.9 s (held-out, warm) | README (P50), docs/evaluation.md | `latency.py` | `eval_results/latency.json` |
| ~1.2–1.3 cents per question | README | OpenAI billing, confirmed by a logged `run_v2_all.py` token run | `eval_results/answer_quality.json` |
| 28/30 attacks caught, 0/27 false blocks, 13 OWASP cases (10 attacks, 3 look-alikes) | README, docs/guardrails.md | `guardrails_eval.py --split test --llm-check` | `eval_results/guardrails_test_owasp_tags.json` |
| Sample answers (h18, h37, h79, h56) | the answer file only | `run_v2_all.py --set heldout` | `eval_results/final_heldout_answers.jsonl` |
| 663 chunks from 68 documents | README | `python -m berlin_rag.cli rebuild-index` | `data/cache/manifest.json` |
| Same top 6 on 39 of 40 dev questions (Pinecone vs local) | docs/experiments.md | `reranker_parity.py` | `eval_results/reranker_parity.json` |
| Held-out MRR@6 0.805 | README | `experiments/validate.py` (`--stage validate`) | `eval_results/experiments/validate.json` |
| Held-out Recall@6 0.866 | docs/evaluation.md | LLM-judged fact check (no script), summarised by `heldout_report.py` | `eval_results/recall_heldout.json` |
| "What each component buys": dev and held-out MRR@6 per component, added latency, BM25 verdict (dev MRR@6 0.695 with vs 0.705 without BM25), Hit@6 83.0% → 90.6%; full-answer P50 5.3 s; expansion call 1.02 s and reranker step 1.33 s (0.69 s in the cached replay); tokens per question 2,636 / 273 (answer model 2,210 / 233); corpus 102,956 tokens; MRR points per +10% latency 1.47 (reranker) and 0.62 (expansion); cost split 1.37 cents (answer 1.3494, expansion 0.0139, injection check 0.0092, embedding 0.0002) | docs/components.md; MRR@6 and Hit@6 also in the README | `component_cost.py` (retrieval part, `--answers`, `--timings`) | `eval_results/component_cost.json` |
| "What the reranker fixes": q02, `bmg_de_17.txt#0` rank 9 → 1 | docs/components.md | `component_cost.py --fixes` | `eval_results/component_rankings.json` |
| 3.77 req/s at 20 users, P95 5.35 s, 0 errors | docs/evaluation.md | `scripts/load_test.py` | `eval_results/load_test.json` |
| Answer-quality chart (live setup), component chart and context-growth chart | docs/evaluation.md (answer quality), docs/components.md (the other two) | `make_charts.py` | `docs/images/answer_quality_heldout.png`, `docs/images/component_buys.png`, `docs/images/context_growth.png` |
| 100 dev, 18 golden, 80 held-out; 106 and 69 with evidence labels | README | question and label files (no script) | `data/eval/*.json` |
| 200 questions per day, 20 per IP | README | settings (`DAILY_REQUEST_LIMIT`, `PER_IP_DAILY_LIMIT`) | `berlin_rag/config.py` |
| About $0.02 to re-embed every chunk | docs/evaluation.md | the `rebuild-index --reembed` estimate | [docs/evaluation.md, Rebuilding the index](../docs/evaluation.md#rebuilding-the-index) |

## Reproduce without API calls

Each of these reads saved files only (checked in the code):

```bash
python eval/make_charts.py                     # docs/images/ from eval_results/
python eval/heldout_report.py                  # eval_results/heldout_summary.json
python eval/build_per_question.py              # docs/results_per_question.md
python eval/latency.py eval_results/latency.json eval_results/final_dev_answers.jsonl eval_results/final_heldout_answers.jsonl
python -m eval.experiments.v1_ablation         # eval_results/experiments/v1_ablation.json
python eval/guardrails_eval.py --split test    # regex layer only (no --llm-check)
python eval/run_v2_all.py --set dev --dry-run log.txt out.jsonl out.txt   # expected cost only, writes nothing
python eval/component_cost.py                  # dev and held-out retrieval per variant, from the caches (stops on a cache miss)
python eval/component_cost.py --answers --dry-run   # expected cost of the answer run, writes nothing
python eval/component_cost.py --fixes          # what the reranker fixes, from the saved rankings
python -m eval.experiments.run --stage smoke   # live index and cached vectors, no API
python scripts/load_test.py                    # stubbed OpenAI and Pinecone; stop the app first
```

`python -m eval.experiments.run --stage <n> --offline` re-scores a stage from the cache and stops
if anything is missing.
