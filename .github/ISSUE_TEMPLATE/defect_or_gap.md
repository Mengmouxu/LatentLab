---
name: Defect / Experimental Gap / Critique
about: Log a technical defect, fairness critique, failure mode, or missing baseline for LatentDive
title: "[P1][Category] Concise defect or gap title"
labels: ["collaborator-sync", "defect-or-gap"]
assignees: ""
---

## 1. Classification
- **Severity:** `P0 (Blocker / Reviewer Red-Flag)` / `P1 (Core Algorithm or System Gap)` / `P2 (Stats / Stability / UX)`
- **Category:** `评测公平性` / `算法/表征` / `搜索/随机性` / `3D/POMDP` / `长程规划` / `真实系统/MC` / `统计/稳定性` / `交互/视觉`
- **Affected Benchmark / File:** (e.g., `benchmarks/showdown_2048_all.json`, `latentdive/models/micro_jepa.py`)
- **Provenance Scope:** `From-Scratch MicroJEPA` / `Frozen V-JEPA2 + Scratch 321M` / `Zero-Shot Qwen3.5` / `Hybrid`

## 2. Observation & Evidence
<!-- Describe the exact failure mode, metric anomaly, fairness gap, or reproduction issue. Include numbers or JSON paths if available. -->

## 3. Proposed Fix / Control Experiment
<!-- How should we fix or verify this? Estimate GPU budget (e.g. 1x H200, 1 day) if possible. -->

## 4. Collaborator Sync Checklist
- [ ] Checked [`docs/COLLABORATOR_SYNC.md`](../../docs/COLLABORATOR_SYNC.md) so this isn't a duplicate of `D-01`..`D-10`
- [ ] Willing to claim & implement (optional)
