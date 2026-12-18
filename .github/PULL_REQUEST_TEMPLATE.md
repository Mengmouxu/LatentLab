## Summary
<!-- Briefly describe what this PR changes and which Research Pillar it serves. -->

- [ ] **Track 1 (`Why JEPA?`)** — Positioning, fair baselines, Pareto scaling, System 2 × 1.5 hybrid
- [ ] **Track 2 (`How Next-Gen JEPA?`)** — Anti-collapse, duality, stochastic rollouts, POMDP memory, MCTS/H-JEPA
- [ ] **Downstream Community Track** — Live desktop CUA OS driver / MineRL / closed-loop simulator plugin
- [ ] **Repo Hygiene / Docs / Tests**

## Linked Issue / Defect / Sweep
<!-- e.g. Fixes D-04, completes S-03 -->

## Training Provenance & Scope Disclosure (Required for Benchmark PRs)
- **Provenance:** `From-Scratch` / `Frozen Backbone + Scratch Predictor` / `Zero-Shot` / `LoRA-SFT` / `N/A`
- **Eval Mode:** `Closed-Loop Pixel` / `Offline Held-Out` / `Dry-Run Interface` / `N/A`
- **Seeds & Raw JSON:** (e.g., `3 seeds`, saved to `benchmarks/xxx.json`)

## Checklist
- [ ] `ruff check latentdive/ tests/` passes with 0 errors
- [ ] `pytest -v tests/` passes on CPU
- [ ] No hardcoded personal paths (e.g. `/pfs/`, `/root/`, `/home/`)
- [ ] No large checkpoints (`.pt` / `.safetensors`) or raw datasets committed
