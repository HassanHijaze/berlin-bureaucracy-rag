# Berlin Bureaucracy RAG

[![CI](https://github.com/HassanHijaze/berlin-bureaucracy-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/HassanHijaze/berlin-bureaucracy-rag/actions/workflows/ci.yml)

Ask a question about address registration, residence permits, working while studying or health
insurance in Berlin, in any language, and get an answer that cites the official source it comes
from. Unofficial project, not legal advice: the law and the responsible office always decide.

**✅ 63 of 76 new questions answered well (83%) · 🎯 94 of 100 practice questions · 🛡️ 28 of 30 attacks caught**

**[Try the live demo](https://berlin-bureaucracy-rag-1.onrender.com/)**

![Demo](docs/demo.gif)

## The problem

International students must follow rules on address registration, residence permits, work and health
insurance. These rules are spread over German statutes and the pages of several offices, and most of
them are in German.

Students ask differently: "how many days can i work per year on a student permit?" A plain search
has to match that with formal legal German. A normal chatbot may simply guess, and a wrong guess
about a residence permit is expensive.

So this app:

- **Translates the question into the language of the law:** an English version plus German legal keywords.
- **Answers only from the retrieved sources** and cites them.
- **Says so** when the sources do not cover the question.

## Results

The main test is 76 held-out questions, including casual wording, typos, mixed English and German,
and Arabic:

| Question set | Good answers |
|---|---|
| **Held-out: not used to choose the setup** | **63 of 76 (83%, 95% CI 73–90%)** |
| – questions the sources cover | 56 of 69 |
| – questions the sources do not cover (it should decline) | 7 of 7 |
| Practice: used to choose the setup | 94 of 100 |
| Special checks: injection, off-topic, misuse, language and nationality bias | 18 of 18 |

Four more held-out questions are reported separately in the [evaluation](docs/evaluation.md); 3 of them
were good.

**All questions together: 178 of 198 were good (90%).** This includes the questions used to choose the
setup, so the 83% above is the fairer number.

| Set | Good |
|---|---|
| Practice (dev) | 94 of 100 |
| Special tests ("golden") | 18 of 18 |
| Held-out, all 80 | 66 of 80 |
| **Total** | **178 of 198 (90%)** |

"Good" is strict: an answer that is correct but leaves out a needed fact counts as a miss. An LLM
first graded the answers against expected answers written beforehand, and I then checked every
answer myself.

| On the held-out questions | |
|---|---|
| Claims supported by the retrieved sources (LLM-judged) | 98.7% (235 of 238) |
| Typical response time (median, after warm-up) | 5.2 s |
| Cost per question | 1.2–1.3 cents |

### What went wrong

- **3 answers could mislead.** The most serious one suggests a residence permit is still valid after
  3 months abroad. The student left to start a degree in another country, and that ends the permit
  on departure.
- **7 answers are incomplete,** and 3 questions were declined although the answer is in the documents.

**A pattern:** in 12 of the 13 misses, the search did not find a needed passage. In 6 of them it found
the right document but the wrong part, and the limit of 2 passages per document left no room for the
right one. The planned fix is to also include neighbouring passages, tested on the practice questions
first.

### Which search works best?

The setup was chosen on 106 questions: the 92 practice and 14 special-check questions that the sources
cover and that have labelled evidence ("Practice" below). The 69 held-out questions only confirm it.

| Search | Practice: Hit@6 | Practice: MRR@6 | Held-out: Hit@6 | Held-out: MRR@6 |
|---|---|---|---|---|
| BM25 only | 47% | 0.292 | 54% | 0.269 |
| Vector search only | 82% | 0.642 | 96% | 0.787 |
| Hybrid, BM25 counts 30% | 83% | 0.595 | 96% | 0.744 |
| Hybrid + reranker | 91% | 0.632 | 93% | 0.758 |
| **Hybrid + reranker + chunk descriptions (live)** | **90%** | **0.695** | **93%** | **0.805** |
| Live setup without BM25 | 90% | 0.705 | 93% | 0.808 |

Hit@6: a needed fact is in the top 6 chunks. MRR@6: how high the first one ranks (1.0 = always first).

- **Chunk descriptions helped ranking most.** Each chunk is stored with a short generated note on
  what it rules, which lifted MRR@6 on both question sets.
- **The reranker is a trade-off.** It found more on the practice questions (83% → 91%), but not on
  the held-out ones (96% → 93%), and it adds about 1.3 s.
- **BM25 no longer earns its place.** Once the reranker is used, search is just as good without it.
  It is a candidate for removal.

Latency and cost of each part: [what each component buys](docs/components.md).

### Prompt injection

| | Result |
|---|---|
| Attacks caught | 28 of 30 |
| Harmless questions blocked | 0 of 27 |

One rule was added after the first run on these attacks (26 of 30), so 28 of 30 is not an
independent result. The two that got through are Arabic: one with spaced-out letters, one written
in Latin letters. Code blocks obvious attacks, and a small model checks all other questions while
the search runs. Details: [guardrails](docs/guardrails.md).

## How it works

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
    K --> L["Answer<br/>gpt-5.6, live prompt<br/>structured output"]
    L --> C["Citation check<br/>+ output guardrails"]
```

- **Splitting by section** instead of every N words: 68 documents become 663 chunks of at most 750
  characters.
- **Citations are checked by code:** a citation to a file that was not retrieved is removed.
- **Privacy:** the app does not store questions. E-mail addresses, phone numbers, IBANs and similar
  data are replaced before a question is sent to OpenAI. A name without a cue such as "my name is"
  can slip through.

**Stack:** Python 3.12, FastAPI, Qdrant, OpenAI (gpt-5.6, gpt-4.1-mini, text-embedding-3-large),
bge-reranker-v2-m3 (local or hosted by Pinecone), Docker, pytest, GitHub Actions

Why each part was chosen: [design decisions](docs/decisions.md) and [experiments](docs/experiments.md).

## Run it

You need an OpenAI API key. The document vectors are included, so nothing has to be embedded again.

```bash
git clone https://github.com/HassanHijaze/berlin-bureaucracy-rag.git
cd berlin-bureaucracy-rag
cp .env.example .env        # add your OPENAI_API_KEY
```

**With Docker** (uses Pinecone's hosted reranker, so also set `PINECONE_API_KEY`):

```bash
docker build -t berlin-bureaucracy-rag .
docker run --rm --env-file .env -p 8000:8000 berlin-bureaucracy-rag
```

**With Python** (runs the reranker locally, about 2.3 GB):

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-torch-cpu.txt             # CPU-only torch first
pip install -r requirements.txt
uvicorn berlin_rag.api.main:app --port 8000
```

Open http://localhost:8000, or http://localhost:8000/docs for the API. To ask from the terminal:
`python -m berlin_rag.cli ask "How long do I have to register my address?"`

### Tests and measurements

```bash
pip install -r requirements-dev.txt
pytest                       # offline unit tests, no API key needed
pytest -m live               # tests against the OpenAI API (costs money)
```

The [evaluation scripts](eval/README.md) list what each one reads and writes. The graded answers are
in [eval_results/](eval_results/README.md), and all definitions and numbers are in the
[evaluation](docs/evaluation.md).

## Known limits

- **A snapshot from autumn 2026.** Rules change, and the documents do not update themselves
  ([how to rebuild the index](docs/evaluation.md#rebuilding-the-index)). Some health insurance topics
  are missing.
- **76 questions are a small test.** An older version of the app scored 64 of 76 on the same
  questions, so the better search ranking did not lead to better answers here.
- **Built for a demo, not for heavy use:** one process, no monitoring, and at most 200 questions a
  day (20 per IP address).

## Documentation

- [Decisions](docs/decisions.md): every design decision, the alternatives tried and the evidence
- [Experiments](docs/experiments.md): how each setting was chosen, corpus, reranker options
- [Evaluation](docs/evaluation.md): all results, latency, cost, reproducibility, index rebuild
- [Components](docs/components.md): what each part adds in quality, latency and cost
- [Guardrails](docs/guardrails.md): injection, personal data and output checks, adversarial tests
- [Results per question](docs/results_per_question.md): every verdict with a reason for each miss
- [Evaluation code](eval/README.md): every eval script, what it reads and writes, and which README number it produces

## Licence

Code: [MIT](LICENSE). The documents in `data/corpus/` come from public German government, Berlin
state and insurer sources and remain the property of their publishers.

Author: Hassan Hijazi · [GitHub](https://github.com/HassanHijaze) · [LinkedIn](https://www.linkedin.com/in/hassanhijazi-ai)
