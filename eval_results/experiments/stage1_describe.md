# Stage 1: with and without descriptions

Every row is scored the same way: hybrid 70/30, m3 rerank of the top 20, top 6, cap 2; plus equal token budgets. Sorted by Hit, then MRR.

| Index | Descriptions | Hit@6 | MRR@6 | Hit@1000 tok | MRR@1000 tok | Hit@1500 tok | MRR@1500 tok |
|---|---|---:|---:|---:|---:|---:|---:|
| section-750-0 | no | 90.6% | 0.632 | 90.6% | 0.632 | 92.5% | 0.634 |
| section-750-0 | yes | 89.6% | 0.695 | 88.7% | 0.693 | 93.4% | 0.699 |
