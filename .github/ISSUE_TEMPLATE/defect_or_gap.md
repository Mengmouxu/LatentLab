---
name: Defect / Param Sweep / Critique
about: Log a technical defect, positioning critique, or hyperparameter sweep idea for LatentDive
title: "[P1][Track 2][Category] Concise title"
labels: ["collaborator-sync", "defect-or-gap"]
assignees: ""
---

## 1. Two-Pillar Classification
- **Research Pillar:**
  - [ ] **方向一 · 探索 JEPA 的定位** *(Why JEPA? — Speed/Search moat, Fair VLM/Diff/AR Pareto, System 2 × System 1.5 synergy, Real-world CUA/MC)*
  - [ ] **方向二 · 分析 JEPA 现有的问题** *(How Next-Gen JEPA? — Collapse phase boundary, Dense vs Sparse duality, Stochastic rollouts, POMDP memory, Deadlocks)*
- **Severity:** `P0 (Blocker / Reviewer Red-Flag)` / `P1 (Core Algorithm or System Gap)` / `P2 (Param Sweep / Stats / UX)`
- **Category:** `评测公平性` / `范式定位` / `算法/表征` / `参数搜索` / `搜索/随机性` / `3D/POMDP` / `长程规划` / `真实系统/MC` / `统计/稳定性` / `交互模态`
- **Linked Param Sweep / File:** (e.g., `S-01`, `S-06`, `benchmarks/showdown_2048_all.json`)
- **Provenance Scope:** `From-Scratch MicroJEPA` / `Frozen V-JEPA2 + Scratch 321M` / `Zero-Shot Qwen3.5` / `LoRA-SFT` / `Hybrid`

## 2. Observation & Evidence
<!-- Describe the exact failure mode, fairness gap, metric anomaly, or positioning critique. Include raw numbers or JSON paths. -->

## 3. Proposed Fix or Parameter Search Grid
<!-- What hyperparameter grid (e.g., alpha_task, grid size, lambda_vicreg, K_samples, lora_r) or architecture change should we test? Estimate H200 GPU hours if possible. -->

## 4. Collaborator Sync Checklist
- [ ] Checked [`docs/COLLABORATOR_SYNC.md`](../../docs/COLLABORATOR_SYNC.md) (`D-01`..`D-12` & `S-01`..`S-06`)
- [ ] Willing to claim & run this experiment (optional)
