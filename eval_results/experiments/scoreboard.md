# Retrieval experiments: scoreboard

Best row per stage (dev questions only): highest Hit@k, then MRR@k. Differences under 2 points count as a tie; then the row with fewer context tokens wins. Latency is retrieval only (expansion, query embedding, dense search, BM25, reranker); API = expansion + query embedding.

| Stage | Hit@k | Coverage@k | MRR@k | Latency P50 / P95 | API P50 / P95 | Context tokens | Settings |
|---|---:|---:|---:|---:|---:|---:|---|
| smoke | 80.0% | 60.0% | 0.500 | 0.01 / 0.01 s | 0.00 / 0.00 s | 843.8 | index=live, model=text-embedding-3-small, query_form=original, fusion=w70, rerank=0, top_k=6, cap=2, twins=keep |
| 1 | 88.7% | 49.1% | 0.622 | 0.93 / 1.13 s | 0.00 / 0.00 s | 2235.0 | index=fixed-1500-150, model=text-embedding-3-small, query_form=english, fusion=w70, rerank=20, top_k=6, cap=2, twins=keep |
| 1-describe | 89.6% | 44.3% | 0.695 | 0.78 / 0.90 s | 0.17 / 0.28 s | 975.7 | index=section-750-0-desc, model=text-embedding-3-large, query_form=english, fusion=w70, rerank=20, top_k=6, cap=2, twins=keep |
| 2 | 90.6% | 42.4% | 0.632 | 1.14 / 1.38 s | 0.17 / 0.27 s | 984.4 | index=section-750-0, model=text-embedding-3-large, query_form=english, fusion=w70, rerank=20, top_k=6, cap=2, twins=keep |
| 3 | 90.6% | 42.4% | 0.632 | 0.84 / 1.00 s | 0.17 / 0.28 s | 984.5 | index=section-750-0, model=text-embedding-3-large, query_form=english, fusion=w70, rerank=20, top_k=6, cap=2, twins=one |
| 3b | 90.6% | 42.4% | 0.632 | 0.84 / 1.04 s | 0.17 / 0.28 s | 986.1 | index=section-750-0, model=text-embedding-3-large, query_form=english, fusion=w70, rerank=20, top_k=6, cap=2, twins=keep, nlist=0, nprobe=0 |
