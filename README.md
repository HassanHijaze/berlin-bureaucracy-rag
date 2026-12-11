# Berlin Bureaucracy RAG

International students in Berlin must follow German-language rules on address registration,
residence permits, working while studying and health insurance; this app answers their questions
in any language, only from German statutes and official Berlin sources, with a citation for every
claim.

[![CI](https://github.com/HassanHijaze/berlin-bureaucracy-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/HassanHijaze/berlin-bureaucracy-rag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![OpenAI](https://img.shields.io/badge/OpenAI-API-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Demo](docs/demo.gif)

**Live demo:** [berlin-bureaucracy-rag-1.onrender.com](https://berlin-bureaucracy-rag-1.onrender.com/) · Not legal advice.

- **Held-out answers:** **70/76** complete, incomplete or correctly declined
- **Injection attacks:** **28/30** caught, **0/27** harmless questions blocked
- **Cost:** **~1.2–1.3 cents** per question

## Pipeline

```mermaid
flowchart LR
    Q["Question"] --> G["Input guardrails<br/>strong-pattern block,<br/>PII redaction"]
    G --> X["Query expansion<br/>English version +<br/>German keywords"]
    G --> I["Injection check<br/>gpt-4.1-mini,<br/>in parallel"]
    I -.-> L
    X --> S["Semantic search<br/>Qdrant, exact cosine<br/>text-embedding-3-large"]
    X --> B["BM25<br/>keyword search"]
    S --> F["Fusion<br/>70 / 30"]
    B --> F
    F --> R["Reranker on the top 20<br/>local bge-reranker-v2-m3<br/>or Pinecone-hosted,<br/>same model"]
    R --> K["Top 6 chunks<br/>max 2 per file<br/>off-topic check"]
    K --> L["Answer<br/>gpt-5.6, prompt v2<br/>structured output"]
    L --> C["Citation check<br/>+ output guardrails"]
```

1. **Guardrails** block clear injections, redact personal data and run an LLM injection check.
2. **Query expansion** adds an English version and German legal keywords.
3. **Hybrid search** fuses Qdrant semantic search and BM25 70/30 over 663 chunks from 68 documents.
4. **Reranking** keeps the best 6 of the top 20, at most 2 per file; off-topic questions are declined.
   With `RERANKER=pinecone`, Pinecone's hosted copy of the same model replaces the local one (no
   2.3 GB model in memory; same top 6 on 39 of 40 dev questions).
5. **Answer** uses only the 6 chunks, cites each file and names what the documents don't cover.

## Detailed results

- **Dev answers:** 98 → **99/100** (v1 → v2)
- **Held-out ranking:** MRR@6 0.764 → **0.805**, Hit@6 91.3% → **92.8%**
- **Injection attacks:** **28/30** caught, **0/27** false blocks

| Result | Questions | v1 | **v2 (live)** |
|---|---|---:|---:|
| Dev answers (complete, incomplete or correctly declined) | 100 dev | 98/100 | **99/100** |
| Held-out MRR@6 / Hit@6 | 69 held-out | 0.764 / 91.3% | **0.805 / 92.8%** |
| Injection attacks caught / harmless questions blocked | 30 attacks / 27 harmless | – | **28/30 / 0/27** |
| Held-out answers (complete, incomplete or correctly declined) | 76 held-out | 70/76 | 70/76 |
| Held-out Recall@6 (share of the needed facts in the top 6) | 69 held-out | 0.871 | 0.866 |
| Held-out groundedness (claims supported by the retrieved chunks) | 232 / 238 claims, held-out | 99.6% | 98.7% |

Answers count only risky, wrong and wrongly declined answers as misses. On held-out, v1 and v2
answer equally well (70 of 76 each): v2 ranks the right sources higher but finds no more of the
needed facts.

Counts differ by metric: 100 dev questions (106 with labelled evidence for retrieval metrics); 80
held-out (76 scored, without the tuning question h04 and the misuse tests h49, h79 and h80; 69 in
scope with evidence labels for retrieval).
Citation correctness, decision accuracy, latency, cost and intervals:
[docs/evaluation.md](docs/evaluation.md#results-summary).

## How the setup was chosen

Chunking, embedding model, fusion, reranker pool, index and chunk descriptions were chosen stage by
stage on 106 dev questions with labelled evidence; the held-out set was used only at the end, to
report. On held-out, v2 ranks the right sources higher than v1 (MRR@6 0.764 → 0.805, Hit@6 91.3% →
92.8%). Stages, charts and reasoning: [docs/experiments.md](docs/experiments.md).

What each component adds (v2 setup; evidence-level Hit@6 and MRR@6; full tables, including a
v1 ablation of BM25 and semantic search: [retrieval ablation](docs/experiments.md#retrieval-ablation)):

| Step | Questions | Hit@6 | MRR@6 |
|---|---|---:|---:|
| Hybrid 70/30, no reranker | 106 dev | 83.0% | 0.595 |
| + reranker (top 20) | 106 dev | 90.6% | 0.632 |
| + chunk descriptions (live) | 106 dev | 89.6% | 0.695 |
| Hybrid + reranker, no descriptions | 69 held-out | 92.8% | 0.758 |
| + chunk descriptions (live) | 69 held-out | 92.8% | 0.805 |

<img src="docs/images/stage3_fusion_pool.png" width="70%" alt="Stage 3: fusion and reranker pool, Hit@6 vs latency on dev">

<img src="docs/images/validation_heldout.png" width="70%" alt="Held-out retrieval: v1 vs v2">

## Quick start

```bash
git clone https://github.com/HassanHijaze/berlin-bureaucracy-rag.git
cd berlin-bureaucracy-rag
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then set OPENAI_API_KEY in .env

python -m berlin_rag.cli ask "How long do I have to register my address?"
uvicorn berlin_rag.api.main:app --port 8000     # web app; API docs at /docs
docker build -t berlin-bureaucracy-rag . && docker run --rm --env-file .env -p 8000:8000 berlin-bureaucracy-rag   # uses the Pinecone reranker: set PINECONE_API_KEY

pip install -r requirements-dev.txt
pytest                              # offline unit tests, no API key needed
pytest -m live                      # integration tests against the OpenAI API (costs money)
python data/eval/make_charts.py     # rebuild docs/images/ from eval_results/ (no API calls)
```

`data/cache/` holds the cached chunk vectors and descriptions, so the app runs without paid
re-embedding. What each file in `eval_results/` is: [eval_results/README.md](eval_results/README.md).

## Limitations

- **Chosen on dev:** dev numbers may be optimistic; the held-out set (80 questions) is small.
- **Chunk-level misses:** most held-out misses lack the chunk with the needed fact in the top 6.
- **Single process, external limits:** one Qdrant worker and no monitoring; a mocked load test reached 3.77 req/s at 20 users (P95 5.35 s, 0 errors), so the limits are Pinecone, OpenAI and the daily caps (200 questions in total, 20 per IP; the IP comes from `X-Forwarded-For`, which a client can fake, so the global cap is the real bound).
- **Injection check:** same model family as the answer model; Arabizi attacks get through.
- **Dated snapshot:** the documents reflect autumn 2026; some health insurance topics are missing.

## Documentation

- [Experiments](docs/experiments.md): how each setting was chosen, corpus, reranker options
- [Evaluation](docs/evaluation.md): all results, latency, cost, reproducibility, index rebuild
- [Guardrails](docs/guardrails.md): injection, personal data and output checks, adversarial tests
- [Failure analysis](docs/failure_analysis.md): three misses traced to their cause
- [Results per question](docs/results_per_question.md): every verdict with a reason for each miss

## Data & licence

Code: [MIT](LICENSE). The documents in `data/corpus/` are reproduced from public German government,
Berlin state and insurer sources for evaluation purposes and remain the property of their publishers.
Not legal advice. Check important decisions against the cited law or the responsible office.

Author: Hassan Hijazi · [GitHub](https://github.com/HassanHijaze) · [LinkedIn](https://www.linkedin.com/in/hassanhijazi-ai)
