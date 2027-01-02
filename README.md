# Grounded language and conversational repair: when is a question better than a guess?

[Read the paper](paper/gnn-domain-language.pdf) · [Manuscript source](docs/manuscript/) · [Reproduce the work](docs/release.md) · [Evidence](evidence/) · [Source release v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-language/tree/v2026.12.23)

Daniel Ari Friedman · Active Inference Institute · [daniel@activeinference.institute](mailto:daniel@activeinference.institute)

**Preprint** · [DOI 10.5281/zenodo.25580011](https://doi.org/10.5281/zenodo.25580011) · [Concept DOI 10.5281/zenodo.25580010](https://doi.org/10.5281/zenodo.25580010) · [Zenodo record 25580011](https://zenodo.org/records/25580011) · [alphaXiv AI Track discussion](https://www.alphaxiv.org/abs/2612.grounded-language-conversational-repair) · [Source release v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-language/releases/tag/v2026.12.23) · [Offline HTML](paper/gnn-domain-language.html) · [Source on main](https://github.com/ActiveInferenceInstitute/gnn-domain-language/tree/main)

**Status: published research preprint; DOI [10.5281/zenodo.25580011](https://doi.org/10.5281/zenodo.25580011) · Source release [v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-language/tree/v2026.12.23).** Publication-ready manuscript for Grounded language and conversational repair in the Active Inference Institute GNN domain series, with the verified pilot code, pinned evidence, tests, historical receipt, six-chapter manuscript and tracked PDF, HTML and offline receipt.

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

### Replay after the pilot gate correction

The gate checks the exact scene IDs and their assigned groups in both splits.
It requires one result per held-out scene, policy, and budget, checks each
recorded answer against the target object, and verifies finite baseline scores.
The published evidence keeps its original source hashes. The separate
`replay.json` binds the published manifest to the current source hashes.
Run `sh run.sh evidence` to check both bindings and `sh run.sh verify` to
regenerate the pilot and compare its outputs byte for byte. To regenerate
the receipt, use the `code_files` mapping from a fresh
`python -m language_study.study run --out NEW_DIRECTORY` manifest after
checking that its evidence file hashes match the published manifest. Set
`manifest_sha256` to the SHA-256 of the published `evidence/manifest.json`.
