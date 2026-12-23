# Introduction

Release a replay showing alternative referents and the question that would separate them. Counterfactual answers require a respondent model. A recorded dialogue supplies one realized path.

This paper reports **Grounded language and conversational repair** in the GNN program's Shared understanding track at stage `Extend`. The motivating question is: **When is a question better than a guess?** The study tests the comparison "Withhold later turns. Compare always-ask, never-ask and entropy-threshold policies. Score human clarification prediction on held-out dialogues and scene accuracy per turn with a simulated respondent." in a bounded local design.

**Research questions and contributions.** The pilot builds: - 8 synthetic scene/dialogue groups × 24 scenes (4 objects; color/shape/size
  attributes). Train groups 0–5, held-out groups 6–7 (**48 held-out scenes**;
  no group overlap).
- Speaker utterance mentions one or two target attributes; listener candidates
  are objects matching all mentioned values. Synthetic `human_asked` labels use
  an entropy + group-bias probability; a Laplace-smoothed empirical baseline by
  candidate count is fit on train groups and scored on held-out labels.
- Policies under a shared deterministic truthful simulated respondent and
  turn budgets 1/2/3: `never_ask`, `always_ask` (fixed color then shape while a
  guess turn remains), and `entropy_threshold` (ask the attribute maximizing
  expected entropy reduction while entropy > 0.5 bits and a guess turn remains). It retains all local evidence and reports limitations and release boundaries explicitly.

## Relation to prior work

The study is anchored in the sources recorded with the proposal @anchor16x1 and follows simulation-study, preregistration, FAIR-data and software-citation practice [@morris2019simulation; @nosek2018preregistration; @gnnsoftware; @ontologyvfive; @fepsoftware]. These sources provide domain context and methodological discipline; they do not validate the synthetic pilot or imply field performance.

## Design at a glance

The study design is summarized in [@fig:design].

| Element | Choice |
|:---|:---|
| Question | When is a question better than a guess? |
| Field / program | Communication / Shared understanding |
| Mechanism | Infer intended objects, relations and shared knowledge from an instruction and partial scene. Ask a contrastive question, place an object or revise. Minimize scene errors and unnecessary turns. |
| Comparison | Withhold later turns. Compare always-ask, never-ask and entropy-threshold policies. Score human clarification prediction on held-out dialogues and scene accuracy per turn with a simulated respondent. |
| Data | CoDraw-iCR release files with dialogue IDs, scenes, clarification turns and their applicable terms. Supply a separately versioned simulated respondent. |

The remainder describes the protocol and methods (Section 2), reports the committed results (Section 3), discusses validity boundaries and next tests (Section 4), and records reproduction and claim provenance (Section 5).
