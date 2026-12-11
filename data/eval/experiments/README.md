# Retrieval experiments

A runner that picks the best retrieval setup on the **dev questions only**:
`100.json`, `golden_extra.json` and `golden_bias.json`. Questions with coverage
`none` are only used as out-of-scope in stage 2, and blocked injections are
skipped. `heldout.json` is never read. Nothing here changes the live app.

- **Grid:** every value is in [grid.json](grid.json). Edit it there.
- **Labels:** [../evidence_labels.json](../evidence_labels.json) lists the exact corpus phrases
  for each required fact. A chunk is a hit if it contains a phrase
  (case-insensitive, whitespace normalised).
- **Results:** `eval_results/experiments/` holds a CSV and a JSON per stage
  (best row first) and `scoreboard.md` with the best row of each stage.
- **Cache:** `eval_results/experiments/cache/` (git-ignored) holds the SQLite
  cache (embeddings per model, reranker scores per question-chunk pair, measured
  times) and `expansions.json`. Chunkings are saved in
  `eval_results/experiments/indexes/` (git-ignored). Rerunning anything that is
  cached is free.

## Flags

| Flag | Effect |
|---|---|
| `--dry-run` | Prints the planned runs plus the cost and time of everything not cached yet. Makes no calls. |
| `--resume` | Skips runs already in the stage's `.jsonl`. Without it, the stage starts again from scratch. |
| `--yes` | Required for any paid step. Without it the stage prints the cost and stops (exit code 2). |
| `--offline` | Cache only: no API calls at all (the local reranker still runs). Anything not cached stops the run. |

The cost estimates use the prices and assumptions in `grid.json`. Check the
prices before a paid run.

## Commands, in order

```bash
# 0. Free checks
python -m data.eval.experiments.run --stage smoke        # live index, cached vectors, 5 questions, no API

# Optional, free: reuse the expansions of the earlier ablation instead of paying for new ones
python -m data.eval.experiments.run --stage expansions --import-expansions eval_results/ablation_all118.json

# 1. Chunking: 36 indexes (section / fixed / semantic x 500/750/1000/1500 x 0/150/300),
#    scored with hybrid 70/30 -> m3 rerank of the top 20 -> top 6, cap 2, plus the
#    equal-budget comparison. Writes stage1_tables.md (both tables sorted by Hit).
python -m data.eval.experiments.run --stage 1 --dry-run
python -m data.eval.experiments.run --stage 1 --yes
#    Re-score from the cache only (no API calls; a missing value stops the run):
python -m data.eval.experiments.run --stage 1 --offline
#    Rerank the top 5 chunkings (bge-reranker-v2-m3, pool 80). Marks the best 2 as "selected".
python -m data.eval.experiments.run --stage 1 --rerank --dry-run
python -m data.eval.experiments.run --stage 1 --rerank
#    Descriptions for the chunkings you choose (paid), scored exactly like stage 1. Writes
#    stage1_describe.md: with and without descriptions in one table (Hit/MRR at top 6 and per budget)
python -m data.eval.experiments.run --stage 1 --describe <index> [<index> ...] --dry-run
python -m data.eval.experiments.run --stage 1 --describe <index> [<index> ...] --yes
#    --model and --query-form choose the embedding (default: the grid's stage-1 model and form); the
#    table compares against rows without descriptions with the same model and form (stage 1 or 2).
#    The described index has exactly the chunks of its base; only the embedded text gains a description.

# 2. Embedding models x query form on the chosen index(es), scored exactly like stage 1
#    (m3 on the top 20, top 6, cap 2, plus the token budgets; table in stage2_tables.md); also prints the
#    in-scope vs out-of-scope best-score distribution per model
python -m data.eval.experiments.run --stage 2 --index <index> --dry-run
python -m data.eval.experiments.run --stage 2 --index <index> --yes

# 3. Retrieval grid (288 rows) on the best index / model / query form from stage 2
python -m data.eval.experiments.run --stage 3 --index <index> --model <model> --query-form <english|original> --dry-run
python -m data.eval.experiments.run --stage 3 --index <index> --model <model> --query-form <english|original>

# 3b. faiss IVF (12 rows, plus an exact-search reference row with nlist=0) for the best stage-3 setting.
#     --fusion/--pool/--top-k/--cap/--twins default to the stage-1 scoring; pass the stage-3 winner's.
pip install faiss-cpu
python -m data.eval.experiments.run --stage 3b --index <index> --model <model> --query-form <form> \
    --fusion <w50|w70|rrf60> --pool <0|20|40|80> --top-k <k> --cap <cap> --twins <keep|one> --dry-run
```

### Validation on held-out (after the settings are fixed)

```bash
python -m data.eval.experiments.run --stage validate --dry-run   # cost of anything not cached
python -m data.eval.experiments.run --stage validate             # add --yes only if the dry-run shows a cost
```

This is the only stage that reads `data/eval/heldout.json` (70 in-scope questions with evidence
labels, h04 reported apart; the misuse tests h49, h79 and h80 are left out). It reports
results; it never chooses or changes a setting.

- **v2 (live):** retrieval is run with the v2 setup from `config.py` (`section-750-0-desc`: the
  chunks embedded with their descriptions), including the token budgets and latency.
- **v2 without descriptions:** the same setup and chunks (`section-750-0`), the candidate it was
  compared with. It reuses the v2 held-out query vectors.
- A described setup runs only when the describe step has cached every description and chunk
  vector for its model; otherwise it is skipped with the reason (validation never generates
  them).
- **v1 (old):** not rerun. It is scored from the saved top 6 of the held-out answer run (vectors
  `7e8826f98a4c4f7f`); each saved chunk is checked against its text hash.
- **Dev scores:** shown next to held-out. v2 comes from the matching `stage1_describe.json`
  row, v2 without descriptions from the matching stage-2 row; v1 comes from the
  saved v1 top 6 in `eval_results/ablation_all118.json`.
- **h04:** the prompt was tuned on it, so it is reported separately and left out of the held-out
  totals.
- **Labels:** in `data/eval/evidence_labels_heldout.json`, written after the settings were chosen.
- **Output:** `validate.json` and `validate.md` in `eval_results/experiments/`.

### Everything in one command

```bash
python -m data.eval.experiments.run --stage all --auto --dry-run   # whole plan, total cost and time
python -m data.eval.experiments.run --stage all --auto --yes       # run it
python -m data.eval.experiments.run --stage all --auto --yes --resume   # continue after a failure
```

The steps, in order:

1. Import the expansions from `eval_results/ablation_all118.json` (free).
2. Stage 1.
3. Stage 1 rerank (top 5).
4. Descriptions for the best 2.
5. Stage 2 on the best of 4 candidates: the best 2 with and without
   descriptions, all scored like stage 1 (m3 on the top 20, top 6, cap 2).
6. Stage 3 on the stage-2 winner (index, model, query form).
7. Stage 3b on the best stage-3 setting.

Each winner is picked by the rule below. Stage 3 picks in two steps. First it
picks fusion, pool, cap and twins with k fixed at 6. Then, for that setting
only, it takes the smallest k whose Hit@k is within 2 points of the best
Hit@k among 3, 5, 6 and 8.

Every pick and its reason goes into `scoreboard.md`, together with the table
of all four k values. The picks are also saved in `auto_picks.json`.

- **Without `--yes`:** the run stops before the first paid step.
- **If a step fails:** the run stops. `--resume` continues from there:
  finished runs and earlier picks are kept.
- **faiss:** if faiss is missing, the run stops at the start, not at stage 3b.
- **Dry-run:**
  - It also does the free expansion import, because the run's first step does
    that too.
  - Steps whose inputs don't exist yet are planned with stand-ins: the 2
    chunkings with the most chunks to describe, and the most expensive
    embedding model. This makes the total an upper bound.
  - Embeddings that several steps share are counted once.

Index ids look like `section-750-150` (strategy-size-overlap). Add `-desc` for
the version with descriptions, e.g. `section-750-150-desc`. Take each stage's
winners from `eval_results/experiments/stage*.json` (the first rows) or from
`scoreboard.md`, and pass them to the next stage.

## Metrics and the tie rule

- **Hit@k:** at least one required fact is in the top k.
- **MRR@k:** reciprocal rank of the first evidence chunk.
- **Survival (stage 1):** the share of evidence phrases that stay whole inside
  some chunk under that chunking.
- **Latency:** P50/P95 of the measured retrieval stages, plus the API stages
  alone (expansion and query embedding). Times read from the cache are the
  times measured when the value was computed. Imported expansions have no time.
- **Context tokens:** the average tokens of the chunks the answer model would
  see. It uses tiktoken if installed, otherwise characters / 4.
- **Ranking (selection rule):** Hit, then MRR. Differences under 2 points
  count as a tie, and within a tie the row with fewer context tokens wins.
  The rule is `QUALITY` / `COST` in
  `metrics.py`.
- **Equal budget (stage 1):** the same reranked ranking (top 20 → m3, cap 2)
  is filled with chunks until the next one would exceed 1,000 or 1,500 tokens
  (`budgets` in `grid.json`). Small and large chunkings then get the same
  context size. Results are in the `budget<B>_*` columns.

## Notes

- Stage 1 embeds 36 indexes with `text-embedding-3-small`. Chunks that are
  identical across indexes are embedded only once.
- Semantic chunking embeds sentences (paid, cached) before the chunks exist,
  so its cost is estimated until it has been built once.
- `BAAI/bge-m3` (stage 2) runs locally. It is free but needs a one-time
  download of about 2.3 GB.
- The reranker runs locally (free). Its scores are computed once per
  question-chunk pair; pools 20 and 40 reuse the scores from pool 80.
- `--dry-run` builds the section and fixed-size chunkings locally (quick and
  free) so it can count their characters. They are saved in `indexes/`.
- Offline tests: `pytest tests/unit/test_experiments.py`.
