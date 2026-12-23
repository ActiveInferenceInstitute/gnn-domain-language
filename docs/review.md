# Protocol, review and gate disposition

- **Question:** When is a question better than a guess?
- **Pinned synthetic protocol:** 8 scene groups × 24 scenes (seeds 16000+id;
  group biases listed in protocol). 4 distinct objects/scene with attributes
  color/shape/size; utterance mentions one or two target attributes; listener
  candidate set matches all mentioned values; human_asked label from
  clip(0.14 + 0.38*entropy + 0.12*group_bias) seeded draw. Train groups 0–5;
  held-out groups 6–7. Simulated respondent answers attributes truthfully and
  deterministically; policies never_ask / always_ask / entropy_threshold
  (threshold 0.5 bits, max turns 1/2/3, final deterministic guess).
- **Gate satisfied locally:** disjoint group split; train/held labels both
  classes; empirical Laplace candidate-count clarification baseline trained on
  training groups and scored on held-out; shared respondent/budgets; deterministic
  replay.
- **Findings:** entropy-threshold policy matches held-out human clarification
  labels best (accuracy .8125 vs .5625 never / .4375 always; Brier .1875 vs
  .4375/.5625, empirical baseline .1607). In simulation entropy_threshold
  achieves 1.0 accuracy with .521 mean questions and zero unnecessary
  questions; always_ask reaches .9792 with 2.0 questions and 50% unnecessary
  question scenes; never_ask .7708 with 0 questions.
- **Out of scope:** CoDraw-iCR ingestion, human annotations, noisy or strategic
  respondents, multi-turn speaker behavior, real dialogue leakage tests.
- **Boundary:** synthetic protocol only; no remote/public/archive action;
  prior receipts preserved.
