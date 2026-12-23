# Results

Primary evidence is shown in [@fig:results], secondary comparison in [@fig:sensitivity] and gate verification in [@fig:checks].

Local exploratory synthetic reference-game pilot for GNN Research Study 16. No remote write or public release occurred.

## Gate checks

- Scene/dialogue group split disjoint: **True** (6 train / 2 held out).
- Labels both classes: train **True** (asked 54), held out **True** (asked 21).
- Clarification baseline finite: **True**; held-out scenes: **48**; shared respondent/budgets: **True**.

## Human clarification prediction on held-out scene groups

| Predictor | Accuracy | Brier | Log loss | Predicted ask rate |
|---|---:|---:|---:|---:|
| empirical candidate-count baseline | — | 0.1607 | 0.4973 | — |
| never_ask | 0.5625 | 0.4375 | 1.0666 | 0.0000 |
| always_ask | 0.4375 | 0.5625 | 1.3413 | 1.0000 |
| entropy_threshold | 0.8125 | 0.1875 | 0.5173 | 0.5000 |

## Simulated respondent accuracy by turn budget (held-out scenes)

| Policy | Budget 1 accuracy | Budget 2 accuracy | Budget 3 accuracy | Mean questions  at 3 | Mean turns  at 3 | Unnecessary question rate  at 3 |
|---|---:|---:|---:|---:|---:|---:|
| never_ask | 0.7708 | 0.7708 | 0.7708 | 0.000 | 1.000 | 0.000 |
| always_ask | 0.7708 | 0.9375 | 0.9792 | 2.000 | 3.000 | 0.500 |
| entropy_threshold | 0.7708 | 1.0000 | 1.0000 | 0.521 | 1.521 | 0.000 |

## Interpretation boundary

Synthetic reference scenes, synthetic human clarification labels and a deterministic truthful simulated respondent; CoDraw-iCR was not downloaded. Counterfactual answers depend on the declared respondent model and do not establish human clarification effects. Group split blocks scene-family leakage only in this synthetic fixture.
