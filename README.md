# Grounded language and conversational repair: when is a question better than a guess?

**Status: unreleased research preprint; no DOI assigned.** Publication-ready manuscript for Grounded language and conversational repair in the Active Inference Institute GNN domain series, with the verified pilot code, pinned evidence, tests, historical receipt, six-chapter manuscript and tracked PDF, HTML and offline receipt.

## Question

When is a question better than a guess?

## Findings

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

## Reproduce

```sh
PYTHON=python3.15 sh run.sh check
PYTHON=python3.14 sh run.sh check
PYTHON=python3.15 sh run.sh evidence
PYTHON=python3.15 sh run.sh paper   # requires TEMPLATE_ROOT pinned Template checkout
```

`sh run.sh check` runs the pilot tests plus publication checks. `sh run.sh evidence` verifies the committed evidence manifest and source hashes. The tracked artifacts are `paper/gnn-domain-language.pdf`, `paper/gnn-domain-language.html` and `paper/receipt.json`.

## Scope and boundary

Release a replay showing alternative referents and the question that would separate them. Counterfactual answers require a respondent model. A recorded dialogue supplies one realized path.

See `docs/review.md` and `docs/claims.md` for limitations and claim provenance. Data and software provenance follow citation and FAIR-data practice.
