# Discussion

## What the evidence supports

- **Gate passes:** group split disjoint; train labels 54 asked/both classes and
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

The comparison is bounded by the recorded gate and release boundary: Release a replay showing alternative referents and the question that would separate them. Counterfactual answers require a respondent model. A recorded dialogue supplies one realized path.

## Relation to prior work and program context

The anchors recorded for this study @anchor16x1 provide the domain framing; methodological and provenance practice follows [@morris2019simulation; @nosek2018preregistration; @gnnsoftware; @ontologyvfive; @fepsoftware]. The pilot does not claim empirical or field validation beyond its synthetic or constructed fixtures.

## Threats to validity and limitations

Synthetic scenes, synthetic human clarification labels and a deterministic
truthful simulated respondent; **CoDraw-iCR was not downloaded**. Group split
blocks scene-family leakage only in this fixture. Counterfactual answers depend
on the declared respondent model; no human clarification effect or real
dialogue claim follows. See docs/review.md (`docs/review.md`).

## Implications and next tests

The study's scale path is: Start with a speaker describing a scene to a listener, then add several partners, shared reference and evolving conventions. Extend linguistic inference into consequential action. Next tests should preserve the committed gate, separate synthetic fixtures from empirical data, and evaluate acquisition, inference or policy alternatives under matched budgets.

## Conclusion

Grounded language and conversational repair is a verified, reproducible local study. Its headline results, gate checks and limitations are recorded in the committed evidence and summarized in the results; empirical and deployment claims remain outside this pilot unless independently validated.
