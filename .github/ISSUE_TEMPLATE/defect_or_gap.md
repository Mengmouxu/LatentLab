---
name: "Critique a Conclusion / Report a Defect or Fairness Gap"
about: "Challenge one of the 9 preliminary conclusions, report a fairness gap, or propose an ablation in Latent Journey"
title: "[Critique / Gap] "
labels: ["fairness-or-critique", "discussion"]
assignees: ""
---

## 1. Which Question & Thesis Does This Address?
- [ ] **Question 1 · `Why JEPA?`** *(Theses 1–4: Clean reflex boundary, camouflage safety moat, parallel deadlock/3-pair search, frozen encoder for RL/VLMs)*
- [ ] **Question 2 · `What JEPA?`** *(Theses 5–9: Non-collapsed != plannable, ~75% trust-region usage fix, Frozen `DINOv2` vs Scratch `HA-CALI`, `0.13 ms` `Open-Jev`, ~25% architecture gaps)*
- [ ] **Code / Reproducibility Bug**

## 2. Observation & Evidence
<!-- Describe the exact failure mode, fairness critique, or counter-hypothesis. Reference raw `benchmarks/*.json` paths or files if applicable. -->

## 3. Proposed Fair Test Under the 4-Lock Protocol
<!-- What locked transition budget, baseline comparison, or ablation grid would cleanly test or falsify this claim? -->

## 4. Checklist
- [ ] Checked [`docs/WHY_JEPA_AND_WHAT_JEPA.md`](../../docs/WHY_JEPA_AND_WHAT_JEPA.md) & [`docs/deep_dives/EXPERIMENT_LEDGER.md`](../../docs/deep_dives/EXPERIMENT_LEDGER.md)
- [ ] Interested in running / co-authoring a PR for this experiment (optional)
