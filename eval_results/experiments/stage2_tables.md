# Stage 2: embedding models

Every row is scored the same way: hybrid 70/30, m3 rerank of the top 20, top 6, cap 2; plus equal token budgets. Sorted by Hit, then MRR.

| Index | Model | Query form | Hit@6 | MRR@6 | Hit@1000 tok | MRR@1000 tok | Hit@1500 tok | MRR@1500 tok |
|---|---|---|---:|---:|---:|---:|---:|---:|
| section-750-0 | text-embedding-3-large | original | 90.6% | 0.637 | 90.6% | 0.637 | 92.5% | 0.639 |
| section-750-0 | text-embedding-3-large | english | 90.6% | 0.632 | 90.6% | 0.632 | 92.5% | 0.634 |
| section-750-0 | text-embedding-3-small | original | 83.0% | 0.630 | 83.0% | 0.630 | 84.9% | 0.633 |
| section-750-0 | text-embedding-3-small | english | 83.0% | 0.627 | 83.0% | 0.627 | 84.9% | 0.630 |
| section-750-0 | BAAI/bge-m3 | original | 81.1% | 0.619 | 79.2% | 0.616 | 83.0% | 0.621 |
| section-750-0 | BAAI/bge-m3 | english | 81.1% | 0.614 | 79.2% | 0.611 | 83.0% | 0.616 |
