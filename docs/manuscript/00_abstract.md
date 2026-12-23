# Abstract

**Context.** Grounded language and conversational repair: when is a question better than a guess? This study addresses **When is a question better than a guess?** within the Active Inference Institute GNN program, field: Communication.

**Approach.** - 8 synthetic scene/dialogue groups × 24 scenes (4 objects; color/shape/size
  attributes). Train groups 0–5, held-out groups 6–7 (**48 held-out scenes**;
  no group overlap).
- Speaker utterance mentions one or two target attributes; listener candidates
  are objects matching all mentioned values. Synthetic `human_asked` labels use
  an entropy + group-bias probability; a Laplace-smoothed empirical baseline by
  candidate count is fit on train groups and scored on held-out labels.
- Policies under a shared deterministic truthful simulated respondent and
  turn budgets 1/2/3: `never_ask`, `always_ask` (fixed color then shape while a
  guess turn remains), and `entropy_threshold` (ask the attribute maximizing
  expected entropy reduction while entropy > 0.5 bits and a guess turn remains).

**Findings.** - **Gate passes:** group split disjoint; train labels 54 asked/both classes and
  held-out labels 21 asked/both classes; clarification baseline finite;
  shared respondent and budgets; 7 tests, 5 evidence files replayed.
- **Human clarification prediction (held-out 48 scenes):** empirical baseline
  Brier **0.1607** / log loss **0.4973**; `never_ask` accuracy 0.5625, Brier
  0.4375; `always_ask` accuracy 0.4375, Brier 0.5625; `entropy_threshold`
  accuracy **0.8125**, Brier **0.1875**, log loss **0.5173**.
- **Simulated respondent:** at turn budget 3, `never_ask` accuracy 0.7708 with
  0 questions; `always_ask` 0.9792 with 2.0 mean questions and **0.500**
  unnecessary-question rate (asks even when candidates unique); `entropy_threshold`
  **1.0000** accuracy with **0.521** mean questions and **0.000** unnecessary
  questions. At budget 2, entropy_threshold already reaches 1.000 vs 0.9375 for
  always_ask.
- Full tables: evidence/report.md (`evidence/report.md`), analysis.json (`evidence/analysis.json`).

**Scope.** Synthetic scenes, synthetic human clarification labels and a deterministic
truthful simulated respondent; **CoDraw-iCR was not downloaded**. Group split
blocks scene-family leakage only in this fixture. Counterfactual answers depend
on the declared respondent model; no human clarification effect or real
dialogue claim follows. See docs/review.md (`docs/review.md`).

**Outlook.** The verified pilot and manuscript provide a reproducible baseline for follow-up analyses under the stated gate and release boundary. See [@fig:design], [@fig:results], [@fig:sensitivity] and [@fig:checks].

**Keywords:** communication; paired simulation; evidence registry; reproducibility
