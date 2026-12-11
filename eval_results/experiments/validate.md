# Validation: retrieval on held-out (v1 vs v2)

Validation only: reported, never used to choose or change a setting. Held-out labels were written after the settings were chosen.

- **v2 (live):** retrieval run now with the v2 setup (chunks embedded with their descriptions; dev from the stage-1 describe step); latency is the measured retrieval time (the API part is the query embedding; the saved held-out expansions have no time).
- **v2 without descriptions:** the same setup and the same chunks, embedded without descriptions; dev from stage 2.
- **v1 (old):** not rerun; scored from the saved top 6 of the held-out answer run and of the dev run. Token budgets and latency are not available for it.
- Held-out totals leave out h04 (used for tuning); it is shown below them.

| Setup | Questions | n | Hit@6 | MRR@6 | Coverage@6 | Hit@1000 tok | MRR@1000 tok | Hit@1500 tok | MRR@1500 tok | Latency P50 / P95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | dev | 106 | 89.6% | 0.691 | 45.3% | – | – | – | – | – |
| v1 | held-out | 69 | 91.3% | 0.764 | 52.2% | – | – | – | – | – |
| v2 | dev | 106 | 89.6% | 0.695 | 44.3% | 88.7% | 0.693 | 93.4% | 0.699 | 0.78 / 0.90 s |
| v2 | held-out | 69 | 92.8% | 0.805 | 49.3% | 89.9% | 0.800 | 94.2% | 0.807 | 0.77 / 0.97 s |
| v2 without descriptions | dev | 106 | 90.6% | 0.632 | 42.4% | 90.6% | 0.632 | 92.5% | 0.634 | 1.14 / 1.38 s |
| v2 without descriptions | held-out | 69 | 92.8% | 0.758 | 52.2% | 91.3% | 0.756 | 95.7% | 0.762 | 0.62 / 0.84 s |
| v1 | h04 (tuned on) | 1 | 100.0% | 1.000 | 0.0% | – | – | – | – | – |
| v2 | h04 (tuned on) | 1 | 100.0% | 1.000 | 0.0% | 100.0% | 1.000 | 100.0% | 1.000 | 0.80 / 0.80 s |
| v2 without descriptions | h04 (tuned on) | 1 | 100.0% | 1.000 | 0.0% | 100.0% | 1.000 | 100.0% | 1.000 | 0.70 / 0.70 s |
