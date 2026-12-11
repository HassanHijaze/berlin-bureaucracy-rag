"""Answer run with the old setup (v1), for comparison on held-out questions.

v1 is what the earlier v1 held-out answers (eval_results/archive/heldout_answers.jsonl)
were made with: retrieval v1 (section-first 750 chars with 150 overlap, chunk
descriptions, text-embedding-3-small, hybrid 70/30, m3 reranker on the top
80, top 6, cap 2), vectors 7e8826f98a4c4f7f, numpy search, the prompt now
called v1, guardrails off, answer cache off.

config.py is switched to the v1 setup in this process only, before any other
module reads it; the file itself is not changed. The script checks the vector
fingerprint before anything is paid and stops if the v1 vector cache is
missing, so the corpus is never re-embedded. Resumable: ids already in the
JSONL are skipped.

usage: run_v1_heldout.py --ids h41,h42 LOG OUT_JSONL
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from types import ModuleType

sys.path.insert(0, ".")

from berlin_rag import config  # noqa: E402

V1_VECTORS = "7e8826f98a4c4f7f"
HELDOUT_FILE = Path("data/eval/heldout.json")


def use_v1_setup(module: ModuleType = config) -> None:
    """Point the setup-dependent constants of config.py at the v1 setup.

    Must run before any other berlin_rag module is imported: they copy these
    names at import time.

    Args:
        module: The config module to change (the real one by default).
    """
    setup = module.RETRIEVAL_SETUPS["v1"]
    module.RETRIEVAL_SETUP = "v1"
    module._SETUP = setup
    module.EMBED_MODEL = setup["embed_model"]
    module.MAX_CHUNK = setup["max_chunk"]
    module.CHUNK_OVERLAP = setup["chunk_overlap"]
    module.CHUNK_DESCRIPTIONS = setup["chunk_descriptions"]
    module.CHUNK_DESCRIPTIONS_FILE = module.CACHE_DIR / setup["descriptions_file"]
    module.RERANK_CANDIDATES = setup["rerank_candidates"]
    module.OFFTOPIC_THRESHOLD = setup["offtopic_threshold"]
    module.VECTOR_STORE = "numpy"
    module.PROMPT_VERSION = "v1"


def main() -> None:
    """Answer the given held-out questions with the v1 setup and save them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", required=True, help="comma-separated question ids")
    parser.add_argument("log")
    parser.add_argument("jsonl", type=Path)
    arguments = parser.parse_args()
    ids = arguments.ids.split(",")
    logging.basicConfig(
        level=logging.INFO,
        filename=arguments.log,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    use_v1_setup()
    from berlin_rag.corpus.descriptions import chunk_key
    from berlin_rag.corpus.loading import build_corpus
    from berlin_rag.generation.answer import AnswerGenerator, load_answer_generator
    from berlin_rag.provenance import run_info
    from berlin_rag.retrieval.embeddings import corpus_fingerprint
    from berlin_rag.usage import usage_delta, usage_totals

    _, chunks = build_corpus()
    fingerprint = corpus_fingerprint(chunks)
    if fingerprint != V1_VECTORS:
        raise SystemExit(f"v1 chunks give vectors {fingerprint}, not {V1_VECTORS}")
    if not (config.CACHE_DIR / f"vectors_{fingerprint}.npy").exists():
        raise SystemExit(f"No vector cache vectors_{fingerprint}.npy; would re-embed.")

    cases = json.loads(HELDOUT_FILE.read_text(encoding="utf-8"))["questions"]
    unknown = set(ids) - {case["id"] for case in cases}
    if unknown:
        raise SystemExit(f"Not in heldout.json: {sorted(unknown)}")
    cases = [case for case in cases if case["id"] in ids]

    base = load_answer_generator()
    generator = AnswerGenerator(
        base.retriever, cache=None, prompt_version="v1", guardrails=False
    )
    assert generator.prompt.name == "v1" and not generator.guardrails
    assert base.retriever._retriever._store is None  # numpy search

    settings = {
        "prompt": "v1",
        "guardrails": False,
        "retrieval_setup": "v1",
        "vectors": fingerprint,
        "embed_model": config.EMBED_MODEL,
        "vector_store": "numpy",
        "rerank_pool": config.RERANK_CANDIDATES,
        "top_k": config.TOP_K,
        "cap": config.MAX_PER_SOURCE,
        "chat_model": config.CHAT_MODEL,
        "expansion_model": config.EXPANSION_MODEL,
        "rerank_model": config.RERANK_MODEL,
        "rerank_revision": config.RERANK_REVISION,
    }
    done = set()
    if arguments.jsonl.exists():
        done = {
            json.loads(line)["id"]
            for line in arguments.jsonl.read_text(encoding="utf-8").splitlines()
        }
    for number, case in enumerate(cases, 1):
        if case["id"] in done:
            continue
        start = time.perf_counter()
        usage_before = usage_totals()
        for attempt in range(3):
            try:
                result = generator.generate(case["question"])
                break
            except Exception:  # noqa: BLE001
                logging.exception("%s attempt %d failed", case["id"], attempt + 1)
                if attempt == 2:
                    raise
                time.sleep(10)
        seconds = round(time.perf_counter() - start, 1)
        record = {
            "id": case["id"],
            "question": case["question"],
            "answer": result.text,
            "refused": result.refused,
            "blocked": result.blocked,
            "citations": result.citations,
            "citation_errors": result.citation_errors,
            "chunks": [chunk_key(chunk) for chunk, *_ in result.hits],
            "seconds": seconds,
            "usage": usage_delta(usage_before, usage_totals()),
            "settings": {**settings, **run_info()},
        }
        with arguments.jsonl.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        status = "REFUSED" if result.refused else "ok"
        print(f"[{number}/{len(cases)}] {case['id']} {status} {seconds}s", flush=True)


if __name__ == "__main__":
    main()
