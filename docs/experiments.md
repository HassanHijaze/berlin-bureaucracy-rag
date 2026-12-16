# How the retrieval setup was chosen

All settings were chosen on the **dev questions** only: the in-scope questions of the main
evaluation pool that have evidence labels (n = 106). The held-out set was used once at the end,
to report, and changed nothing. Runner and commands:
[eval/experiments/README.md](../eval/experiments/README.md). Raw results:
[eval_results/experiments/](../eval_results/experiments/).

## Summary

Each stage was scored on the 106 in-scope dev questions with labelled evidence; the winner moved
on to the next stage. Rule: highest Hit, then MRR; differences under 2 points count as a tie, then
fewer context tokens win. The held-out questions were not used to choose any retrieval setting. Hit@6 = at
least one required fact (a labelled evidence phrase) in the top 6 chunks.

```mermaid
flowchart LR
    S1["Stage 1<br/>chunking<br/>36 options"] --> S2["Stage 2<br/>embedding model<br/>3 models"]
    S2 --> S3["Stage 3<br/>fusion, pool, k<br/>288 options"]
    S3 --> S3b["Stage 3b<br/>index<br/>exact vs IVF"]
    S3b --> D["Descriptions<br/>with vs without"]
    D --> V["Held-out<br/>validation<br/>report only"]
    V --> T["Off-topic<br/>threshold"]
```

| Stage | Tried | Chosen | Why |
|---|---|---|---|
| 1. Chunking | fixed, section, semantic × 4 sizes × 3 overlaps | section-first, 750 chars, no overlap | tied best Hit at an equal 1,000-token budget (83.0%) with smaller chunks, so cheaper per answer; 90.6% Hit@6 with 3-large in stage 2 |
| 2. Embeddings | 3-small, 3-large, bge-m3 | text-embedding-3-large | Hit@6 90.6% vs 83.0% and 81.1% |
| 3. Fusion, pool, k | 3 fusions × 4 pools × 4 k × 3 caps × 2 twin options | 70/30, pool 20, top 6, cap 2 | best Hit@6 (90.6%) at 0.84 s; bigger pools were worse and slower |
| 3b. Index | exact vs 12 faiss IVF settings | exact (now in Qdrant) | IVF saved no time and lost up to 18 points |
| Descriptions | with vs without | with | Hit tie (89.6% vs 90.6%), MRR 0.695 vs 0.632 |
| Held-out validation | v1, v2 without and with descriptions | report only | MRR@6 0.764 (v1) → 0.805 (v2), Hit@6 91.3% → 92.8% |
| Off-topic threshold | 0.10–0.60 | 0.20 | 0 false blocks on dev and held-out; 0.079 below the lowest in-scope score |

Rollback switches in [config.py](../berlin_rag/config.py): `RETRIEVAL_SETUP = "v1"`,
`VECTOR_STORE = "numpy"`, `PROMPT_VERSION = "v1"`.

## Retrieval ablation

What each component adds, read from the saved result files. Each table uses one setup and one
question set. The semantic-only, BM25-only, no-expansion and no-BM25 rows, and the held-out
hybrid row without the reranker, come from [component_cost.json](../eval_results/component_cost.json)
([component_cost.py](../eval/component_cost.py)).

**v2, dev:** the 106 in-scope dev questions with evidence labels; Hit@6 and MRR@6 at the
evidence level (a labelled phrase in the chunk). Setup: section-750-0, text-embedding-3-large,
English query, top 6, at most 2 per file, both language twins kept.

| Step | Hit@6 | MRR@6 | Source |
|---|---:|---:|---|
| BM25 only | 47.2% | 0.292 | [component_cost.json](../eval_results/component_cost.json), `b)` |
| Semantic only | 82.1% | 0.642 | component_cost.json, `a)` |
| Hybrid 70/30, no reranker | 83.0% | 0.595 | [stage3.json](../eval_results/experiments/stage3.json), rerank 0 |
| + reranker, pool 20 | **90.6%** | 0.632 | stage3.json, rerank 20 |
| (+ reranker, pool 40) | 87.7% | 0.623 | stage3.json, rerank 40 |
| (+ reranker, pool 80) | 84.9% | 0.624 | stage3.json, rerank 80 |
| + chunk descriptions, pool 20 (live v2) | 89.6% | **0.695** | [stage1_describe.json](../eval_results/experiments/stage1_describe.json) |
| live v2 without query expansion | 89.6% | 0.683 | component_cost.json, `f)` |
| Semantic only + reranker, pool 20 (no BM25) | 89.6% | 0.667 | component_cost.json, `g)` |
| live v2 without BM25 (semantic only + reranker + descriptions) | 89.6% | 0.705 | component_cost.json, `h)` |

**v2, held-out:** the 69 in-scope held-out questions with evidence labels (without h04 and the
misuse tests h49 and h80); same setup and metrics.

| Step | Hit@6 | MRR@6 | Source |
|---|---:|---:|---|
| BM25 only | 53.6% | 0.269 | [component_cost.json](../eval_results/component_cost.json), `b)` |
| Semantic only | 95.7% | 0.787 | component_cost.json, `a)` |
| Hybrid 70/30, no reranker | 95.7% | 0.744 | component_cost.json, `c)` |
| Hybrid 70/30 + reranker, pool 20 (v2 without descriptions) | 92.8% | 0.758 | [validate.json](../eval_results/experiments/validate.json), `v2_plain` |
| + chunk descriptions (live v2) | 92.8% | **0.805** | validate.json, `v2` |
| live v2 without query expansion | 91.3% | 0.804 | component_cost.json, `f)` |
| Semantic only + reranker, pool 20 (no BM25) | 89.9% | 0.758 | component_cost.json, `g)` |
| live v2 without BM25 (semantic only + reranker + descriptions) | 92.8% | 0.808 | component_cost.json, `h)` |

Without BM25 the reranked setups rank as well or better on dev: MRR@6 0.667 instead of 0.632
without descriptions, and 0.705 instead of 0.695 with them (the live setup; a gain under 0.02);
held-out agrees (0.808 instead of 0.805).

component_cost.json also records the retrieval latency of each variant, rebuilt from recorded call
times. BM25 only gets no latency value here: every variant's timing includes the query embedding,
which BM25 alone does not use.

**v1, dev:** v1 setup rows: the saved top 6 of each ranking in
[ablation_all118.json](../eval_results/archive/ablation_all118.json), re-scored at the evidence level
on the same 106 dev questions ([v1_ablation.py](../eval/experiments/v1_ablation.py), saved
files only, no API calls; result: [v1_ablation.json](../eval_results/experiments/v1_ablation.json)).
Setup: v1 (section-first 750 characters with 150 overlap, chunk descriptions,
text-embedding-3-small, top 6, at most 2 per file). Same metric and questions as the v2 dev
table, but a different setup, so compare rows within this table.

| Step (v1 setup) | Hit@6 | MRR@6 |
|---|---:|---:|
| BM25 only | 63.2% | 0.441 |
| Semantic only | 87.7% | 0.634 |
| Hybrid 70/30 | **91.5%** | 0.681 |
| + reranker, pool 80 (the v1 pipeline) | 89.6% | **0.691** |

- **Reranker (v2, dev):** +7.6 points Hit@6 over the hybrid alone (83.0% → 90.6%) and a higher
  MRR (0.595 → 0.632). Larger pools gain less: 87.7% at 40 and 84.9% at 80.
- **Descriptions:** a Hit tie on dev (89.6% vs 90.6%, under the 2-point rule) and a higher MRR,
  on dev (0.632 → 0.695) and on held-out (0.758 → 0.805), where Hit@6 is 92.8% either way.
- **v1:** semantic search alone is far ahead of BM25 alone (87.7% vs 63.2% Hit@6, MRR 0.634 vs
  0.441), and fusing them adds 3.8 points (91.5%, MRR 0.681). The reranker with a pool of 80
  raised MRR slightly (0.691) but lowered Hit to 89.6%, in line with stage 3, where pool 80 also
  scored lower than pool 20; v2 uses pool 20. The reranker row matches the v1 dev score in
  [validate.json](../eval_results/experiments/validate.json) (89.6%, 0.691).

## Live pipeline

1. **Guardrails** block clear prompt injections before any API call and replace personal data
   with placeholders. A gpt-4.1-mini check then looks at every question for an injection, in
   parallel with steps 2–4, and blocks it before the answer call; if the check fails, a question
   with a weak pattern is blocked and any other goes through
   ([guardrails.md](guardrails.md)).
2. **Query expansion** (gpt-4.1-mini) writes an English version and German legal keywords, so a
   question in any language can match German statute text.
3. **Hybrid search:** the English version is embedded and searched in a local Qdrant collection;
   each chunk is embedded with a short generated description of its law and topic. BM25 searches
   with the question and the keywords. Scores are fused 70/30.
4. **Reranking:** a cross-encoder (bge-reranker-v2-m3) reorders the top 20 and keeps 6, at most 2
   per file. It runs locally by default, or hosted by Pinecone with `RERANKER=pinecone`; if the
   Pinecone call fails, the fused order is kept and the response says `"reranker": "fallback"`. A
   question whose best semantic similarity is below 0.20 is declined without the answer call.
5. **Answer:** gpt-5.6 answers only from the 6 chunks, cites each file, names gaps, and declines
   when the documents don't cover the question. Citations to files that were not retrieved are
   removed.

**Code layout:**

```text
berlin_rag/       settings, CLI, evaluation harness, guardrails, OpenAI client
├── api/          FastAPI app and daily rate limit
├── corpus/       document loading, section-aware chunking, chunk descriptions
├── retrieval/    BM25, embeddings, Qdrant store, query expansion, hybrid search, reranking
├── generation/   versioned prompts, answer generation, citation and output checks
└── static/       web interface
data/
├── corpus/       statutes, VAB guidance and Berlin pages
├── cache/        chunk descriptions and the embedding cache
└── eval/         question sets, evidence labels, adversarial set, prompt scores
docs/             experiments, evaluation, guardrails, charts
eval/             evaluation and chart scripts
└── experiments/  retrieval experiment runner (stages, grid, metrics)
eval_results/     saved answers, verdict counts and experiment results
scripts/          load test and memory measurement
tests/            unit tests (offline) and integration tests (marked live)
```

## Corpus

**Summary:** 68 documents (AufenthG, AufenthV, BMG, SGB V, the Berlin immigration office's VAB
guidance, Berlin service pages, a ministry page and an insurer page), split at section boundaries
into 663 chunks of at most 750 characters.

68 documents, split into **663 chunks** (section-first, at most 750 characters of text, no
overlap; median 627 characters including the two header lines). Every chunk has a generated
description. Counts from `build_corpus()` in
[loading.py](../berlin_rag/corpus/loading.py):

| Source type | Files | Chunks | Split at |
|---|---:|---:|---|
| Berlin service pages, a ministry page and an insurer page (`*.md`) | 13 | 133 | section headings |
| VAB, the Berlin immigration office's guidance (`vab_sections/`) | 4 | 261 | numbered headings |
| AufenthG, Residence Act, DE and EN (`aufenthg_sections/`) | 12 | 67 | paragraph markers |
| AufenthV, Residence Ordinance, DE (`aufenthv_sections/`) | 6 | 27 | paragraph markers |
| BMG, Federal Registration Act, DE and EN (`bmg_sections/`) | 26 | 94 | paragraph markers |
| SGB V, health insurance, DE (`sgb_sections/`) | 7 | 81 | paragraph markers |
| **Total** | **68** | **663** | |

By language: 580 German chunks, 83 English (the English statute translations).

**Sample chunk** (`lea_termine.md#3`), as stored in Qdrant: the payload from `chunk_payload()` in
[vector_store.py](../berlin_rag/retrieval/vector_store.py). The text starts with the file and
the section in brackets, so the model can cite the file. The description is generated once and
cached; it is embedded and searched by BM25 together with the text (`search_text`), but the
answer model sees only the text.

```json
{
  "chunk_id": "lea_termine.md#3#4da6c74a0ece0d5f",
  "file": "lea_termine.md",
  "language": "de",
  "section": "LEA Berlin: Termine",
  "text": "[lea_termine.md]
[LEA Berlin: Termine]
Dann wird der Aufenthaltstitel im Bundesgebiet bis zum reservierten Termin als fortbestehend betrachtet. Dies gilt auch für die Nebenbestimmungen zu Ihrem Aufenthaltstitel.

Das bedeutet: Sie können bis zum Termin weiterarbeiten oder studieren.

Ihr Kontaktformular mit der Terminanfrage gilt zusammen mit Ihrem bisherigen Aufenthaltstitel als Nachweis über Ihren erlaubten Aufenthalt und kann bei Behörden und Arbeitgebern als entsprechender Nachweis vorgelegt werden.",
  "description": "Berlin immigration office page – explains that residence permits remain valid until the reserved appointment date, allowing continued work or study; the appointment request form with the current permit serves as proof of legal stay for authorities and employers. Terms: Aufenthaltstitel, Nebenbestimmungen, Termin, Aufenthalt"
}
```

`chunk_id` is `file#index#hash`: the chunk's position in its file and the first 16 hex characters
of the SHA-256 of its text, so a cached description is never reused for changed text.

## Metrics and selection rule

- **Hit@k:** share of questions where at least one chunk with labelled evidence is in the top k.
- **MRR@k:** mean reciprocal rank of the first evidence chunk (0 if none in the top k).
- **Equal token budget:** the same reranked ranking, filled until the next chunk would exceed
  1,000 (or 1,500) tokens, so large and small chunks are compared at the same context size.
- **Selection rule:** highest Hit, then MRR. Differences under 2 points count as a tie; then the
  row with fewer context tokens wins.

## Stage 1: chunking (36 chunkings)

Fixed-size, section-first and semantic chunking, each at 500 / 750 / 1,000 / 1,500 characters with
0 / 150 / 300 overlap. Scored with text-embedding-3-small, hybrid 70/30, m3 reranker on the top 20,
cap 2. Full table: [stage1_tables.md](../eval_results/experiments/stage1_tables.md).

![Stage 1](images/stage1_chunking.png)

At a fixed top 6, the large chunkings win (fixed-1500-0: 89.6% Hit@6), but they send more than
twice the tokens (2,241 vs 983 for section-750-0). At an equal 1,000-token budget, three chunkings
tie for the best Hit (83.0%): section-1000-0, section-750-0 and semantic-750-300.
**section-750-0** was carried forward to stage 2: it ties for the best Hit@1,000 with smaller
chunks, so it is cheaper per answer (983 vs 1,231 context tokens at top 6 for section-1000-0).
Stage 2 confirmed it: with text-embedding-3-large, section-750-0 reaches 90.6% Hit@6.
section-1000-0 was not rerun with 3-large; its 85.9% Hit@6 is with text-embedding-3-small.

## Stage 2: embedding model and query form

On section-750-0, same scoring as stage 1. Full table:
[stage2_tables.md](../eval_results/experiments/stage2_tables.md).

![Stage 2](images/stage2_embeddings.png)

| Model | Hit@6 (English / original query) | MRR@6 (English / original) |
|---|---:|---:|
| **text-embedding-3-large** | 90.6% / 90.6% | 0.632 / 0.637 |
| text-embedding-3-small | 83.0% / 83.0% | 0.627 / 0.630 |
| BAAI/bge-m3 (local) | 81.1% / 81.1% | 0.614 / 0.619 |

The English and original query forms tie; the live app embeds the English version.

## Stage 3: fusion, reranker pool, top k, cap, twins (288 rows)

On section-750-0 with text-embedding-3-large: fusion (70/30, 50/50, RRF) × reranker pool (none, 20,
40, 80) × top k (3, 5, 6, 8) × cap per file (1, 2, 3) × language twins (keep both, keep one).

![Stage 3](images/stage3_fusion_pool.png)

At top 6, cap 2 (Hit@6 / latency P50, retrieval only):

| Fusion | No rerank | Pool 20 | Pool 40 | Pool 80 |
|---|---:|---:|---:|---:|
| **70/30** | 83.0% / 0.17 s | **90.6% / 0.84 s** | 87.7% / 1.51 s | 84.9% / 2.85 s |
| 50/50 | 71.7% / 0.17 s | 85.9% / 0.80 s | 85.9% / 1.42 s | 86.8% / 2.66 s |
| RRF | 76.4% / 0.17 s | 87.7% / 0.81 s | 86.8% / 1.44 s | 86.8% / 2.70 s |

- 70/30 with a pool of 20 has the best Hit. At 70/30, a larger pool lowers Hit (90.6% → 84.9%
  at 80) and raises latency (0.84 s → 2.85 s); without the reranker, Hit drops to 83.0%.
- **Top k:** at 70/30, pool 20, cap 2: k = 3: 75.5%, 5: 88.7%, **6: 90.6%**, 8: 91.5%. k = 8 is
  within the 2-point tie and uses about 300 more tokens (1,286 vs 986), so k = 6 stays.
- **Twins:** keeping both language versions of a statute and keeping one give the same Hit@6
  (90.6%). Both are kept, so the German and the English version stay available for German and
  English questions.

## Stage 3b: approximate index (faiss IVF) vs exact search

| nlist | nprobe | Hit@6 | Latency P50 |
|---:|---:|---:|---:|
| exact | – | **90.6%** | 0.84 s |
| 8 | all | 90.6% | 0.81 s |
| 16 | all | 90.6% | 0.84 s |
| 20 | all | 90.6% | 0.86 s |
| 16 | 2 | 84.9% | 0.84 s |
| 20 | 2 | 84.9% | 0.86 s |
| 20 | 4 | 84.9% | 0.86 s |
| 16 | 4 | 83.0% | 0.84 s |
| 8 | 4 | 83.0% | 0.81 s |
| 8 | 2 | 80.2% | 0.81 s |
| 8 | 1 | 72.6% | 0.81 s |
| 16 | 1 | 74.5% | 0.82 s |
| 20 | 1 | 74.5% | 0.84 s |

With 663 chunks, an approximate index saves no time and loses up to 18 points when it probes
fewer clusters. **Exact search** was kept; the app now runs it in Qdrant (exact cosine search,
same scores as numpy within 1.1e-7).

## Descriptions

Each of the 663 chunks of section-750-0 got a short generated description (gpt-4.1-mini: which law
or page, what it rules, German search terms). Retrieval embeds description + text; the answer model
only sees the text. Scored like stage 1, with text-embedding-3-large
([stage1_describe.md](../eval_results/experiments/stage1_describe.md)):

| section-750-0 | Hit@6 | MRR@6 | Hit / MRR @1,000 tokens | Hit / MRR @1,500 tokens |
|---|---:|---:|---:|---:|
| without descriptions | 90.6% | 0.632 | 90.6% / 0.632 | 92.5% / 0.634 |
| **with descriptions** | 89.6% | **0.695** | 88.7% / 0.693 | 93.4% / 0.699 |

Hit is a tie (1 point); MRR is 6.3 points higher, so the rule picks descriptions.

## Held-out validation (reported, not used to choose)

Retrieval on the 70 in-scope held-out questions with evidence labels (69 without h04, which was
used for tuning; the misuse tests h49, h79 and h80 test refusing, not retrieval, and are left
out). Evidence labels ([evidence_labels_heldout.json](../data/eval/evidence_labels_heldout.json)) were
written after the settings were chosen. Results: [validate.md](../eval_results/experiments/validate.md).

![Validation](images/validation_heldout.png)

| Setup | Questions | n | Hit@6 | MRR@6 | Latency P50 / P95 |
|---|---|---:|---:|---:|---:|
| v1 (old) | dev | 106 | 89.6% | 0.691 | – |
| v1 (old) | held-out | 69 | 91.3% | 0.764 | – |
| v2 without descriptions | dev | 106 | 90.6% | 0.632 | 1.14 / 1.38 s |
| v2 without descriptions | held-out | 69 | 92.8% | 0.758 | 0.62 / 0.84 s |
| **v2 (live)** | dev | 106 | 89.6% | 0.695 | 0.78 / 0.90 s |
| **v2 (live)** | held-out | 69 | 92.8% | 0.805 | 0.77 / 0.97 s |

v1 was not rerun: it is scored from the saved top 6 of its earlier runs. Latency is retrieval only.
h04 alone: Hit@6 100% and MRR@6 1.000 for all three. On held-out, v2 ranks the first needed chunk
higher than v1 (MRR@6 +0.041) and finds one more question (64 vs 63 of 69); the share of needed
facts in the top 6 is the same ([evaluation.md](evaluation.md#retrieval-metrics-index-size-errors-and-tokens)).

## Off-topic threshold

The guardrail declines a question without the answer call when the best cosine score of its 6
chunks is below a threshold. Calibrated with the live retriever
([offtopic_threshold_live.py](../eval/offtopic_threshold_live.py),
[offtopic_scores_v2.json](../eval_results/offtopic_scores_v2.json)):

![Off-topic threshold](images/offtopic_threshold.png)

- At **0.20**, 0 of 116 dev and 0 of 79 held-out questions are wrongly blocked (h79 is blocked
  as an injection before this check); 2 of the 10
  out-of-scope dev questions are blocked (g08 at 0.143, g07 at 0.164).
- The highest threshold with 0 false blocks is 0.27, but the lowest in-scope score is h35 at
  0.279, so 0.20 keeps a margin of 0.079.
- The out-of-scope held-out questions (h37–h40, h76–h78) score 0.35–0.53, above any safe
  threshold. They
  pass this check and are declined by the answer prompt instead.

## Hosted reranker (Pinecone) vs local

The app can rerank with Pinecone's hosted bge-reranker-v2-m3 instead of the local model
(`RERANKER=pinecone`). Both reranked the same 20 candidates with the same text on 40 in-scope dev
questions ([reranker_parity.py](../eval/reranker_parity.py),
[reranker_parity.json](../eval_results/reranker_parity.json)): 39/40 have the same top 6 (q71
differs), 36/40 the same order, and 40/40 the same top-1; mean overlap 0.996, Spearman of the 20
scores 0.999 (min 0.977). No pair exceeded the local 512-token limit, and no off-topic decision
(0.20) changed. The default stays `RERANKER=local`. Unlike the local model, which is loaded from a
pinned Hugging Face commit (`RERANK_REVISION`), the hosted model cannot be pinned: Pinecone may
update it without notice, so this parity result holds for the date it was measured.

**Choosing the reranker:** `RERANKER=local` (default) loads the cross-encoder in the app (~2.3 GB
of RAM). `RERANKER=pinecone` with `PINECONE_API_KEY` uses Pinecone's hosted model instead and
never loads the local one, e.g. for a small Render instance (set both as environment variables
there; for Docker, put them in `.env`). The Docker image sets `RERANKER=pinecone`, because the
local model doesn't fit a 512 MB instance: measured with stubbed APIs
([measure_memory.py](../scripts/measure_memory.py)), the app peaks at ~181 MB with Pinecone and at
~3.4 GB once the local model loads (Windows RSS). The free Starter plan allows 500 rerank requests per
month; beyond that, answers use the fused order (`"reranker": "fallback"`). Parity check against
the local model (40 dev questions): `python eval/reranker_parity.py --yes`. Pinecone's
hosted bge-reranker-v2-m3 matches the local model on 39 of 40 dev questions (same top 6; same
top-1 on all 40).
