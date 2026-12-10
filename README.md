# Berlin Bureaucracy RAG

Question answering for international students in Berlin: address registration, residence permits,
working while studying and health insurance. Answers come only from German statutes and official
Berlin sources, cite the documents they use, and say what is missing when the documents cover only
part of a question. Questions can be asked in any language (tested in English, German and Arabic).

[![CI](https://github.com/HassanHijaze/berlin-bureaucracy-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/HassanHijaze/berlin-bureaucracy-rag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![OpenAI](https://img.shields.io/badge/OpenAI-API-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Demo](docs/demo.gif)

**Live demo:** [berlin-bureaucracy-rag-1.onrender.com](https://berlin-bureaucracy-rag-1.onrender.com/) · Not legal advice.

## Results at a glance

| | v1 (old setup) | **v2 (live)** |
|---|---:|---:|
| Dev answers, 100 questions (good = complete or correctly declined) | 91/100 | **94/100** |
| Held-out answers (good, 39 questions without h04) | 36/39 | **36/39** |
| Held-out Recall@6 / MRR@6 | 0.921 / 0.900 | **0.950 / 0.930** |
| Held-out groundedness (122 claims, judged by Claude) | – | **99.2%** |
| Decision accuracy (answer in scope, decline out of scope), dev | 99/100 | **100/100** |
| Injection attacks caught (30, five languages) / false blocks (27), 95% CI | – | **28/30** (78.7%–98.2%) / **0/27** (0%–12.5%) |
| Latency P50 / P95 · cost per question (logged token run, confirmed by OpenAI billing) | – | **6.2 s / 9.4 s** · **~1.1–1.2 cents** |

All numbers, intervals and v1 comparisons: [docs/evaluation.md](docs/evaluation.md#results-summary).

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
    F --> R["Reranker<br/>bge-reranker-v2-m3<br/>on the top 20"]
    R --> K["Top 6 chunks<br/>max 2 per file<br/>off-topic check"]
    K --> L["Answer<br/>gpt-5.6, prompt v2<br/>structured output"]
    L --> C["Citation check<br/>+ output guardrails"]
```

1. **Guardrails** block clear injections, redact personal data and run an LLM injection check.
2. **Query expansion** adds an English version and German legal keywords.
3. **Hybrid search** fuses Qdrant semantic search and BM25 70/30 over 663 chunks from 68 documents.
4. **Reranking** keeps the best 6 of the top 20, at most 2 per file; off-topic questions are declined.
5. **Answer** uses only the 6 chunks, cites each file and names what the documents don't cover.

## How the setup was chosen

Chunking, embedding model, fusion, reranker pool, index and chunk descriptions were chosen stage by
stage on 106 dev questions with labelled evidence; the held-out set was used only at the end, to
report. On held-out, v2 ranks the right sources higher than v1 (MRR@6 0.900 → 0.930, Hit@6 97.1% →
100%). Stages, charts and reasoning: [docs/experiments.md](docs/experiments.md).

What each component adds (v2 setup; evidence-level Hit@6 and MRR@6; full tables, including a
v1 ablation of BM25 and semantic search: [retrieval ablation](docs/experiments.md#retrieval-ablation)):

| Step | Questions | Hit@6 | MRR@6 |
|---|---|---:|---:|
| Hybrid 70/30, no reranker | 106 dev | 83.0% | 0.595 |
| + reranker (top 20) | 106 dev | 90.6% | 0.632 |
| + chunk descriptions (live) | 106 dev | 89.6% | 0.695 |
| Hybrid + reranker, no descriptions | 35 held-out | 100% | 0.840 |
| + chunk descriptions (live) | 35 held-out | 100% | 0.930 |

<img src="docs/images/validation_heldout.png" width="70%" alt="Held-out retrieval: v1 vs v2">

## Quick start

```bash
git clone https://github.com/HassanHijaze/berlin-bureaucracy-rag.git
cd berlin-bureaucracy-rag
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example API.env            # then set OPENAI_API_KEY in API.env

python -m berlin_rag.cli ask "How long do I have to register my address?"
uvicorn berlin_rag.api.main:app --port 8000     # web app; API docs at /docs
docker build -t berlin-bureaucracy-rag . && docker run --rm --env-file API.env -p 8000:8000 berlin-bureaucracy-rag

pip install -r requirements-dev.txt
pytest                              # offline unit tests, no API key needed
pytest -m live                      # integration tests against the OpenAI API (costs money)
python data/eval/make_charts.py     # rebuild docs/images/ from eval_results/ (no API calls)
```

## Limitations

- **Chosen on dev:** dev numbers may be optimistic; the held-out set (40 questions) is small.
- **Chunk-level misses:** the held-out misses find the right file but not the needed chunk.
- **Single process, external limits:** one Qdrant worker and no monitoring; a mocked load test reached 3.77 req/s at 20 users (P95 5.35 s, 0 errors), so the limits are Pinecone, OpenAI and the daily cap of 200.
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
