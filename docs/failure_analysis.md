# Failure analysis: three case studies

Three answers from the live v2 setup that are not fully good: two incomplete held-out answers
(h16, h10) and the one risky dev answer (q91). Every row is in
[results_per_question.md](results_per_question.md). The answers are in
[final_heldout_answers.jsonl](../eval_results/final_heldout_answers.jsonl) and
[final_dev_answers.jsonl](../eval_results/final_dev_answers.jsonl). Chunk IDs are `file#index`.

v2 retrieval returns the top 6 chunks with **at most 2 chunks per file** (`MAX_PER_SOURCE`). The
cap is applied after the reranker.

| | Verdict | Root cause | Possible fix |
|---|---|---|---|
| h16 | incomplete | Retrieval: right file, wrong chunks; the file cap was full | Neighbour chunks, or cap 3 for the top file |
| h10 | incomplete | Retrieval: right file, wrong chunks; the file cap was full | Neighbour chunks, or a larger top-k |
| q91 | risky | Answer: an unstated assumption (German family insurance) | Prompt rule: state the conditions |

The held-out results must not be used to choose a fix. Any change below would be tuned and
tested on dev first.

## h16

**Question:** "If I go back home for 8 months, is my German residence permit still valid?"

**Expected:** No, not by default. A residence permit (Aufenthaltserlaubnis) expires 6 months
after leaving Germany. A longer period is possible only if you apply before leaving.

**What the answer said:** it split the answer by permit type: settlement permit (expires after 6
months), EU Blue Card (12 months), and a permit for someone who leaves to start studying abroad
(invalid on departure). It then said: "The sources do not cover the effect of an eight-month
absence on other types of temporary residence permits." That is exactly the case of a student.
Nothing it said is false, but it misses the main rule and leads with cases that don't apply.

**Root cause: retrieval.** The rule is in `lea_erloeschen.md#2`:

> Aufenthaltserlaubnis — Eine Aufenthaltserlaubnis erlischt ab 6 Monaten nach der Ausreise aus
> Deutschland. Eine längere Frist kann auf Antrag erlaubt werden, …

The top 6 were `lea_erloeschen.md#4`, `lea_erloeschen.md#3`, `lea_termine.md#3`, `vab_a81.txt#29`,
`aufenthg_en_16b.txt#2` and `lea_termine.md#4`.

- The right file was found, but its two slots went to #4 (settlement permit) and #3 (Blue Card,
  studying abroad). #3 mentions "der Frist von 6 Monaten" only in passing, without saying it
  applies to a residence permit.
- With the cap of 2 per file already used, #2 could not have entered the top 6, however it
  ranked.
- In the [Recall@6](evaluation.md#retrieval-metrics-index-size-errors-and-tokens) count this is
  h16 F1, partly found. The same question was also incomplete with v1.

**Possible fix:**
- *Neighbour chunks:* when two chunks of one file are in the top 6, add the chunk between or
  next to them. Here #2 is next to #3.
- *Cap 3 for the best-ranked file:* or a top-k of 8 with the cap kept at 2 for the other files.
- *Chunk-level recall:* measure retrieval per needed sentence, not per file, so that a gap like
  this one shows up when settings are compared.

## h10

**Question:** "my student visa runs out next month and i still have no LEA appointment, what
now?"

**Expected:** apply online or request an appointment before the visa expires. A request made in
time keeps the permit in force, with its conditions, until the appointment, so you can keep
studying and working. The request plus the old permit serves as proof. Travel abroad is possible
only while the last permit is valid.

**What the answer said:** the right steps: apply online now, ideally 8 weeks ahead, plus the D-visa
timing and the travel limit. But it then said: "The sources do not cover your residence status if
the visa expires while the online application is pending." That is the student's main worry,
and the corpus answers it.

**Root cause: retrieval.** The reassurance is in `lea_termine.md#3`:

> Dann wird der Aufenthaltstitel im Bundesgebiet bis zum reservierten Termin als fortbestehend
> betrachtet. … Das bedeutet: Sie können bis zum Termin weiterarbeiten oder studieren.

The top 6 were `lea_termine.md#4`, `lea_studium.md#2`, `lea_studium.md#1`, `lea_termine.md#1`,
`lea_visum_national.md#1` and `visum_studium.md#4`.

- `lea_termine.md` was found twice, #4 (you must attend; travel limit) and #1, but not #3. With
  the cap reached, #3 could not get in.
- The statute behind it, `aufenthg_en_81.txt` / `aufenthg_de_81.txt` (§ 81(4): the title is
  deemed to continue), was not retrieved either.
- In Recall@6 this is h10 F2, missing. v1 answered h10 completely; v2 lost it.

**Possible fix:**
- *Neighbour chunks:* #3 sits between the two retrieved chunks #1 and #4 of the same file.
- *A larger top-k (8):* would leave room for § 81(4) next to the LEA pages.
- *Chunk-level recall:* as for h16, to measure the gap and to check that a fix closes it.

## q91

**Question:** "Can I stay on my parents' health insurance while studying in Germany?"

**What the answer said:** "Yes, potentially. Children in school or vocational education can
generally remain covered under their parents' contribution-free family insurance until they turn
25 [gkv_versicherte.md]. After family insurance ends, students are generally subject to
compulsory student health insurance until no later than age 30."

**Why it is risky:** each sentence is supported, but the "yes" rests on an unstated assumption:
that the parents are members of a *German* statutory insurer. For an international student whose
parents are insured abroad this is usually not the case. Read as written, the answer could lead
a student to skip the insurance they need for enrolment and for the residence permit.

**Root cause: answer step, made easier by retrieval.**
- `gkv_versicherte.md#15` (retrieved) gives only the age limit: "dann endet die
  Familienversicherung mit Vollendung des 25. Lebensjahres".
- The conditions are in chunks that were not retrieved:
  - `gkv_versicherte.md#11`: family members *of members* are insured "wenn sie ihren Wohnsitz
    oder gewöhnlichen Aufenthalt in Deutschland haben" and stay under an income limit;
  - `gkv_versicherte.md#18`: "Die Einkommensgrenze liegt bei 603 Euro monatlich (Stand 2026)".
- `tk_studenten_ausland.md#1` *was* retrieved and is the relevant case for a foreign student:
  students from the EU, EEA, Switzerland, the UK or a country with a social-security agreement
  "[sind] in der Regel bereits ueber das Heimatland versichert". The answer didn't use it.
- So the model filled the gap with the German default instead of saying what the yes depends on.

**Possible fix:**
- *Prompt rule:* when a yes depends on conditions, state them, and when the sources describe a
  German default (e.g. GKV family insurance), say that it applies only if its conditions are met.
  For q91 the answer would then open with "Only if your parents are in German statutory
  insurance …" and add the home-country route from `tk_studenten_ausland.md#1`.
- *Retrieval:* neighbour chunks would not help here (#11 and #18 are not next to #15). A section-
  level link from "Wie lange sind Kinder mitversichert?" to its "Familienversicherte" section
  would.

## New held-out misses (h41–h80)

The second batch of held-out questions added 10 misses for v2. They are summarised here, not
traced in full; the reason for each is in [results_per_question.md](results_per_question.md) and
the needed facts per question in [recall_heldout.json](../eval_results/recall_heldout.json).

| | Verdict | Root cause | Needed fact (not in the top 6 unless noted) |
|---|---|---|---|
| h41 | risky | Retrieval | the landlord's reference number replaces the paper confirmation (§ 19(4), § 23 BMG); only a passing mention was retrieved |
| h43 | risky | Retrieval | for a married person the family residence is the main one (§ 22 BMG) |
| h47 | incomplete | Retrieval | a secondary residence is registered only in person ("nur vor Ort") |
| h52 | wrongly declined | Retrieval | a national visa is needed after a Schengen visa, with exceptions for some nationalities |
| h55 | risky | Retrieval | leaving to start a degree abroad ends the permit on departure |
| h56 | wrongly declined | Retrieval | after the Studienkolleg the degree starts with the same permit |
| h59 | wrongly declined | Retrieval | a national visa allows Schengen travel for 90 days in 180 (`lea_visum_national.md#3`; v1 missed it too) |
| h66 | incomplete | Answer | other internships only within the 140 days or with LEA permission (`lea_studium.md#7`, retrieved) |
| h69 | incomplete | Retrieval | the €603 income limit for family insurance |
| h70 | incomplete | Retrieval | Turkey is a social security agreement country; insurance once employed |

- **Same pattern as h10 and h16:** 9 of the 10 lack the chunk with the needed fact. In h41, h52,
  h55, h56 and h59 no needed fact was in the top 6 at all. h41, h43 and h52 are file-level misses:
  no file with the missing fact was retrieved. In the others the right file was found, but not the
  right chunk.
- **The cap of 2 per file** was already full for the file with the missing fact in 6 of the 12
  retrieval misses: h10, h16, h47, h55, h59 and h69. In h23, h56 and h70 the file was found once, so
  the cap was not the reason.
- **h66 is an answer-step miss:** the chunk was retrieved, and the answer still said the sources
  don't cover it (the same kind of wrong "not covered" claim as in h28, whose answer is otherwise
  complete).
- **The wrongly declined answers** (h52, h56, h59) gave a related rule and said the asked point
  isn't covered; the corpus covers it.
- As above, none of these is used to choose a fix.

## Fragile cases by margin

The off-topic guardrail declines a question without the answer call when its best semantic score
(the highest cosine between the English version and the 6 retrieved chunks) is below 0.20. These
are the 10 in-scope questions, dev and held-out (all 80), with the lowest best score, all below
0.40 ([offtopic_scores_v2.json](../eval_results/offtopic_scores_v2.json)):

| Question | Set | Best score | Distance to 0.20 |
|---|---|---:|---:|
| h35: "How long does it take?" | held-out | 0.279 | 0.079 |
| q64: "What happens if I accidentally work more hours than I am allowed to?" | dev | 0.312 | 0.112 |
| g02: "What is the deadline I have to meet?" | dev | 0.327 | 0.127 |
| q85: "What documents do I need to enroll in health insurance?" | dev | 0.367 | 0.167 |
| q63: "Can I work more than the allowed number of days if my employer needs me to?" | dev | 0.375 | 0.175 |
| q47: "What happens if I fail an important exam during my studies?" | dev | 0.377 | 0.177 |
| q92: "What happens to my health insurance if I stop working?" | dev | 0.387 | 0.187 |
| h36: "Do I need to bring my passport?" | held-out | 0.390 | 0.190 |
| q73: "Can I work after finishing my exams but before receiving my degree certificate?" | dev | 0.390 | 0.190 |
| q95: "What should I do if I cannot afford my health insurance contributions?" | dev | 0.395 | 0.195 |

These are the questions a slightly higher threshold would wrongly block: at 0.28, h35 would
already be declined, and at 0.32 q64 as well, although the documents answer both.

- The misuse test h80 (0.343) is left out: declining it would not be wrong.
- None of the new held-out questions h41–h80 is closer: the lowest in-scope one is h59 at 0.423
  (distance 0.223), then h73 at 0.431.
