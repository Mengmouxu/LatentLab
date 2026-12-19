## Summary
<!-- Briefly describe what this PR contributes under the 4-Lock Fair Comparison Protocol. -->

- [ ] **Question 1 (`Why JEPA?`)** — New "JEPA-Breaker" probe, fair external baseline adapter, `<3 ms` compiled CEM (`NEXT-05`), or `PLUGIN-01`
- [ ] **Question 2 (`What JEPA?`)** — Next-gen architecture fix (`NEXT-01` Object-Slots / `NEXT-02` Stochastic / `NEXT-03` Jump-JEPA / `NEXT-04` SLAM-JEPA)
- [ ] **Community Co-Scaling (`SCALE-01`–`SCALE-04`)** — Foundation LoRA, `ManiSkill3`/`LIBERO`, `BrowserGym`, `Waymax` / `ARC-AGI-2`
- [ ] **Clean Negative Result / Repo Hygiene / Docs / Tests**

## 4-Lock Fair Comparison Disclosure (Required for Benchmark PRs)
- **Lock 1 · Transition / Step Budget & Seeds:** (e.g., locked `18,000` offline transitions, `50` eval seeds)
- **Lock 2 · Provenance Tag:** `Classical` / `RL Online` / `RL Offline` / `From-Scratch JEPA` / `Frozen Backbone + Scratch Predictor` / `Zero-Shot or LoRA VLM`
- **Lock 3 · Speed + Safety + Collapse Accounting:** (`SR % ± 95% CI`, `ms/step & Hz`, `Train/Eval Crashes`, `CollapseGuard` report)
- **Lock 4 · Raw JSON Output:** (e.g., `benchmarks/v08_<track>_<name>.json`)

## Pre-Submit Checklist
- [ ] `ruff check latent_journey/ latentlab/ tests/ scripts/` passes with 0 errors
- [ ] `python scripts/run_latent_journey.py --smoke-all` and `pytest -v tests/` pass on CPU
- [ ] No hardcoded personal paths (e.g. `/pfs/`, `/root/`, `/home/`)
- [ ] No model checkpoints (`.pt` / `.safetensors`), `data_cache/`, or large videos committed
