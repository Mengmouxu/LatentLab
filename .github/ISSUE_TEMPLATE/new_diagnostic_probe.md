---
name: "Propose a Diagnostic Probe or Claim a Next-Gen JEPA Track"
about: "Propose a fixed-setting task that exposes a JEPA limitation, or claim a NEXT-* / SCALE-* / PLUGIN-* community track"
title: "[Track / Probe] "
labels: ["community-track", "fixed-setting-bench"]
---

## 1. Contribution Type
- [ ] **Path 1 — New Diagnostic Probe ("JEPA-Breaker" Task)** (`CPU / 1 GPU`, ~40 LOC in `latentlab/envs/`)
- [ ] **Path 2 — Next-Gen JEPA Algorithmic / Systems Fix** (`NEXT-01` Object-Slots / `NEXT-02` Stochastic Residuals / `NEXT-03` Jump-JEPA / `NEXT-04` SLAM-JEPA / `NEXT-05` `<3 ms` Compiled CEM)
- [ ] **Path 3 — Open-Source World-Model Adapter or `Open-Jev` NL Rule Compiler** (`PLUGIN-01` / `PLDM` / `DreamerV3` / `DINOv3`)
- [ ] **Path 4 — Multi-GPU Scaling Relay** (`SCALE-01` Backbone LoRA / `SCALE-02` ManiSkill3-LIBERO / `SCALE-03` BrowserGym / `SCALE-04` Waymax / `SCALE-05` Open ARC-2)

## 2. Diagnostic Question (Not "Chasing SOTA" — What Hypothesis Does This Test?)
> Describe the exact physical, causal, memory, or systems failure mode this task or module isolates:

## 3. Fixed-Setting Fairness Plan (4-Lock Protocol)
- **Transition / Step Budget:** (e.g., locked `18,000` offline transitions, `50` held-out evaluation seeds)
- **Baselines Compared:** (e.g., Classical CV/PD, Online `DrQ-SAC`, `LeWM`, Frozen `DINO-WM`, `H-JEPA + Open-Jev`)
- **Provenance Tag:** (`100% From-Scratch` / `Frozen Backbone + Scratch Predictor` / `Zero-Shot or LoRA VLM`)
- **Metrics Reported:** (`SR % ± 95% CI`, `ms/step & Hz`, `Train/Eval Crashes or Traps`, `CollapseGuard` report)
