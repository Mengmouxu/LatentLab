# Contributing to Latent Journey (`v0.8.0`)

Welcome to **Latent Journey** — *Charting How Future Action-Conditioned JEPA Should Be Built Through Fixed-Budget, Fair Multi-Paradigm Probes Across Meaningful Control and Reasoning Tasks*.

> **Read First:** [`docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md`](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md) defines our **4-Lock Fair Comparison Protocol**, our **honest `4× H200` scaling boundary**, **6 single-GPU Next-Gen JEPA TODOs (`NEXT-01`–`NEXT-05`, `PLUGIN-01`)**, and **multi-GPU community scaling relays (`SCALE-01`–`SCALE-05`)**. Check [`docs/COLLABORATOR_SYNC.md`](docs/COLLABORATOR_SYNC.md) before starting long runs so contributors and coding agents never duplicate GPU work.

## What Makes a Great PR Here ("Not Chasing SOTA")

We value **diagnostic clarity and strict fairness** over leaderboard numbers:
1. **New "JEPA-Breaker" Diagnostic Tasks (`Path 1`, ~40 LOC, CPU-fast):** A compact closed-loop task that cleanly isolates a physical/causal failure mode of current JEPA (and benchmarks Classical Control, RL, `LeWM`, `DINO-WM`, and `H-JEPA` under identical budgets).
2. **Same-Budget Next-Gen JEPA Modules (`Path 2`, `NEXT-01`–`NEXT-05`, `1 GPU`):** Object-slot latents for multi-particle piles, stochastic residual predictors for occluded POMDPs, hybrid discrete-continuous jump rollouts for modal UIs, `SLAM-JEPA` 3D memory, or `<3 ms` compiled CUDA-Graph/Triton `CEM` kernels.
3. **Open-Source Ecosystem Adapters & `Open-Jev` Rule Compilers (`Path 3`, `1 GPU`):** Fair same-data adapters for `PLDM`, `DreamerV3`, `Diffusion Policy`, `DINOv3`, or natural-language → `Open-Jev` (`<0.3 ms`) constraint compilation.
4. **Clean Negative Results (`First-Class Citizens`):** Showing rigorously *why* an architecture or regularizer fails under locked settings is merged and credited alongside positive breakthroughs.

## Quick Verification Before Opening a PR

```bash
pip install -e ".[dev]"
ruff check latent_journey/ latentlab/ tests/ scripts/
pytest -v tests/
```

## PR Hygiene Checklist

- **4-Lock Fair Protocol:** State exact data/step budget, provenance tag (`From-Scratch` vs `Frozen Pretrained Backbone` vs `VLM` vs `Classical`), step latency (`ms/step` & `Hz`), safety violations (`train` & `eval` crashes/traps), and `CollapseGuard` metrics (`mean_std`, `min_std`, `eRank`, `fake_erank_trap`).
- **Lean Git History:** Commit raw evaluation JSON under `benchmarks/`; never commit `.pt`/`.safetensors` weights, `data_cache/`, large raw videos, or hardcoded personal paths.
