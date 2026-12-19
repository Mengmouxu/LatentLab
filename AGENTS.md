# AGENTS.md — Coding Agent Onboarding for LatentLab

> Read this file first, then read [`docs/CONTROL_VS_RL_VS_JEPA.md`](docs/CONTROL_VS_RL_VS_JEPA.md) (`v0.6` Classical Control vs RL vs JEPA speed & accuracy), [`docs/COMMUNITY_PROBES_AND_DATAMIX.md`](docs/COMMUNITY_PROBES_AND_DATAMIX.md) (`v0.5` probes & Data-Mix laws), [`docs/LATENT_SPACE_SCIENCE_REPORT.md`](docs/LATENT_SPACE_SCIENCE_REPORT.md), and [`docs/COLLABORATOR_SYNC.md`](docs/COLLABORATOR_SYNC.md).

## 1. Repository Identity (Locked)
- **Name:** `LatentLab` (`v0.6.0`, Apache-2.0) — keep this name and package slug.
- **Single Primary Mission:** *Move beyond toy JEPA settings — probe action-conditioned JEPA from real application angles (Desktop CUA, Robotics, 3D FPS, 3D voxel exploration, strategy/physics games, visual operator search) to answer Why JEPA and How to build next-gen JEPA.*
- **Two Research Pillars:**
  1. **Track 1 (`P1_WHY`):** Positioning JEPA — *"Why JEPA?"* (speed/search moat, fair Pareto vs. Flow-Diff / VQ-AR / VLM, System 2 × System 1.5 synergy).
  2. **Track 2 (`P2_HOW`):** Diagnosing JEPA's limits — *"How to build next-gen JEPA?"* (collapse phase map, dense vs. sparse duality, stochastic rollouts, POMDP memory, long-horizon deadlocks, LR/optim tuning).
- **Out-of-Scope for Core Sprint (Downstream Community Plugin Tracks):** Do **not** build live OS desktop screen capture/injection or full JVM `MineRL-VPT` loops unless explicitly assigned — keep them isolated under `latentlab/runtime/` and `latentlab/adapters/minecraft.py`.

## 2. Hard Invariants (Never Break or Misstate)
1. **Scientific Honesty & Provenance (`0% Full SFT`):**
   - `MicroJEPA` / `JEPA-V` / `FlowDiff-WM` / `VQ-AR`: **100% from scratch**.
   - Macro `321.1M`: **frozen** `facebook/vjepa2-vitg-fpc64-384` + from-scratch predictor.
   - `Qwen3.5-2B`: tested both **zero-shot** and **`S-06` LoRA-SFT** (`r=16`, `1,120` samples, `2` epochs).
   - Always label ARC probe as **`Goal-Conditioned ARC-Ops`** (NOT official ARC Prize few-shot induction).
   - Always label `LIBERO`/`ViZDoom`/`Mind2Web+AC` results as **offline held-out metrics** (NOT closed-loop sim SR).
2. **Never evaluate JEPA health by Step-1 L1, `eRank`, OR `isotropy` alone** — collapse *lowers* L1 by `2×–3×` and dead models can hit fake `eRank=57–69, iso=0.92–0.97` with `mean_std=0.0002`! Always log `mean_std`, `min_std`, `Val GT-IDM`, `CF_ratio`, and closed-loop task accuracy.
3. **Never commit secrets, `.pt`/`.safetensors` checkpoints, `data_cache/`, large videos, or hardcoded personal paths** (`/pfs/`, `/root/.cache/`, `/home/`). Use env vars, CLI flags, or `huggingface_hub.hf_hub_download`.
4. **Never touch `benchmarks/*.json` retroactively** — write new experiments to new JSON filenames (e.g. `benchmarks/sweep_S00_*.json`).
5. **Verified `v0.4` Defaults:** Micro AdamW `lr=8e-4, wu=0.10, wd=5e-2, β=(0.9,0.95)`, Macro `321M` `lr=7.2e-4`, regularizer `SIGReg(0.10)+EMA(0.992)` (never `EMA=0.90`!), search `L2/Cosine + dedup_cos=0.992`, and **always BC/policy-anchor imagined rollouts / Dyna RL**. See [`docs/LATENT_SPACE_SCIENCE_REPORT.md`](docs/LATENT_SPACE_SCIENCE_REPORT.md).

## 3. Verified Local Checks & Commands
```bash
# Mandatory before every commit (matches docs/ci-template.yml)
ruff check latentlab/ tests/
pytest -v tests/

# Inspect configured LR & hyperparameter sweeps (CPU-safe)
python scripts/run_sweep.py --sweep ALL --dry-run

# Execute S-00 Stage-1 MicroJEPA LR / Warmup / WD screen (GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/run_sweep.py --sweep S-00_micro_lr_optim --run-s00 --steps 2400

# Reproduce v0.3 valid modes (NOTE: there is NO --mode all)
python scripts/run_v03_innovations.py --mode innovations
python scripts/run_v03_innovations.py --mode minicraft
python scripts/run_v03_innovations.py --mode snake
python scripts/run_v03_innovations.py --mode breakout
```

## 4. Multi-Agent Workflow Contract
1. Check `docs/COLLABORATOR_SYNC.md` §2 (**Experiment State Ledger**) and pick **one** `QUEUED` task/sweep whose prerequisites are met.
2. Mark it `IN_PROGRESS` with your handle/branch before launching long GPU runs so sibling agents avoid collisions.
3. Save raw JSON results to `benchmarks/` and keep edits strictly inside the task's **Allowed File Scope**.
4. Update the task row to `DONE` with exact numbers, JSON path, and seeds; run `ruff` + `pytest` before committing.

## 5. Key Locations
- Core library (`4.4k LOC`): `latentlab/{encoders,adapters,models,envs,planner,runtime,data,visualizer}/`
- Sweep configs & launcher: `configs/h200_4gpu.yaml`, `configs/sweeps_lr_hparam.yaml`, `scripts/run_sweep.py`
- Raw verified artifacts: `benchmarks/*.json`
- Single source of truth: `docs/COLLABORATOR_SYNC.md` · `docs/BESTPAPER_EVALUATION.md` · `docs/ARCHITECTURE.md`
