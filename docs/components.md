# What each component buys

A component stays if it raises dev MRR@6 by at least 0.02, adds less than 20% to the P50 time of a full answer, and costs under 0.1 cent per question.

The dev answer run's full-answer P50 is **5.3 s** (106 questions), so the latency limit is 1.06 s.
This is a separate run made to log cost and tokens. The final dev run in
[evaluation.md](evaluation.md#latency-and-cost) had a P50 of 6.2 s (113 questions), and the held-out
run 5.2 s.

| Component | Dev MRR@6 | Held-out MRR@6 | Added latency (P50) | Added cost (cents/question) | Verdict |
|---|---|---|---|---|---|
| BM25 next to semantic search | 0.642 → 0.595 | 0.787 → 0.744 | +0.00 s | 0 | Fails the rule: adds nothing once the reranker is used (dev MRR@6 0.695 with vs 0.705 without). Candidate for removal. |
| Reranker, top 20 | 0.595 → 0.632 | 0.744 → 0.758 | +1.33 s (live dev run; 0.69 s in the cached replay) | 0 | Fails the rule on live timing (1.33 s > 1.06 s). Kept anyway: Hit@6 83.0% → 90.6%, 1.47 MRR points per +10% latency, and retrieval is the bottleneck. |
| Chunk descriptions | 0.632 → 0.695 | 0.758 → 0.805 | −0.09 s | 0 | Keeps |
| Query expansion | 0.683 → 0.695 | 0.804 → 0.805 | +1.02 s | 0.0139 | Fails the rule: gain below 0.02 (0.62 MRR points per +10% latency). Candidate for removal. |

Verdicts are decided on dev (106 questions); held-out (69 questions) is shown only to confirm.

MRR points per +10% latency: the dev MRR@6 change in points (× 100), divided by the added latency
in the table as a share of the 5.3 s full-answer P50, per 10%.

Added latency: the reranker and query expansion rows use their step's P50 in the final dev run
(the live app), because that is the time users wait; query expansion runs before retrieval. The
BM25 and chunk-description rows use the cached replay (retrieval P50 rebuilt from recorded call
times), because the live run has no timing without BM25 or without descriptions to compare with.
The BM25 and reranker rows use the chunks without descriptions; query expansion compares the live
setup with and without it.

**What the reranker fixes** (dev question q02, [component_rankings.json](../eval_results/component_rankings.json)): "How long do I have to complete my Anmeldung after moving in?"\
`bmg_de_17.txt#0`: rank 9 without the reranker (hybrid 70/30) → rank 1 with it.\
Without the reranker none of the three chunks that state the two-week deadline is in the top 6, so the answer would miss it.

**LLM injection check:** 28/30 attacks caught, 0/27 harmless questions blocked (own test set incl.
13 OWASP cases: 10 attacks, 3 look-alikes); 0.0092 cents per question. Keeps: safety step, outside
the ranking rule.

<img src="images/component_buys.png" width="80%" alt="Dev and held-out MRR@6 against retrieval latency P50 for semantic only, hybrid, reranker, chunk descriptions and the live setup without query expansion">

Chart latencies come from the cached replay so every variant is timed the same way; the table uses live-run timings for the reranker and query expansion.

**Where the cost goes:** **1.37 cents** per question on the dev answer run ($13.73 per 1,000
questions): the answer model 1.3494 cents (98.3%), query expansion 0.0139 (1.0%), the injection
check 0.0092 (0.7%) and embedding 0.0002 (under 0.1%). The held-out runs cost ~1.2–1.3 cents per
question; the two come from different question sets. Tokens per question (dev averages): 2,636
input and 273 output in total, of which the answer model reads 2,210 and writes 233. Per question
P50 5.2 s, P95 7.9 s (held-out, warm).

<img src="images/token_economy.png" width="80%" alt="Dev Hit@k against mean context tokens per question for the live ranking: k = 3 75.5% at 493 tokens, k = 5 88.7% at 823, k = 6 (live) 90.6% at 986, k = 8 91.5% at 1,286">

Dev Hit@k against context tokens per question for top 3, 5, 6 and 8; k = 6 is live.

## Do we need retrieval at all?

The full corpus, all 663 chunks, is 102,956 tokens with the answer model's encoding; the answer
model reads 2,210 input tokens per question on average, so sending everything would mean about 47
times as many input tokens per question.

<img src="images/context_growth.png" width="80%" alt="Input tokens per question as the number of documents grows from 68 to 680: the whole corpus in the prompt grows linearly from 102,956 tokens, retrieval stays at 2,210">

The growth is a linear projection from today's 68 documents, not a measurement.
