# AGENTS.md — Coding Agent Onboarding for Latent Journey (`v1.1.0`)

> Read this file first, then read:
> 1. [`examples/README.md`](examples/README.md) (3 ~100-line single-file runnable scripts)
> 2. [`docs/ROADMAP.md`](docs/ROADMAP.md) (`[x]` built modules -> `.py` files, `[ ]` concrete next tasks, and the 4 fair comparison rules)
> 3. [`docs/RESULTS.md`](docs/RESULTS.md) (3 single-question summary charts, 5-row comparison table, and collapsible `<details>` ablations)
> 4. [`docs/deep_dives/EXPERIMENT_LEDGER.md`](docs/deep_dives/EXPERIMENT_LEDGER.md) (72-experiment raw JSON reproducibility ledger).

## 1. Repository Identity (Locked)
- **Project Name:** **Latent Journey** (`v1.1.0`, Apache-2.0; Python packages `latent_journey` and backward-compatible `latentlab`).
- **Full Title:** *Latent Journey: Charting How Future Action-Conditioned JEPA Should Be Built — Through Fixed-Budget, Fair Multi-Paradigm Probes Across 14 Meaningful Control and Reasoning Tasks*.
- **Single Primary Mission (Not SOTA-Chasing):** *Evaluate action-conditioned JEPA under locked data, compute, seed, and latency settings across 14 meaningful diagnostic worlds against Classical Control, RL, Diffusion/AR, VLMs, and open-source JEPA/Open-Jev variants — treating clean failure modes as first-class signals for how next-gen JEPA must be built.*

## 2. Hard Invariants (Never Break or Misstate)
1. **Scientific Honesty, Provenance & Scaling Boundary:**
   - Clearly label training provenance: **100% from-scratch** (`MicroJEPA`, `ContinuousControlJEPA`, `MinimalOpenJEPA` [`LeWM` / `EB-JEPA`], `HazardAwareHJEPA`, `FlowDiff-WM`, `VQ-AR`, `PPO`, `DrQ-SAC`, `IQL`), **frozen pretrained vision backbone + scratch predictor** (`DINOWMWorldModel` [`facebook/dinov2-small`], Macro `321.1M` [`facebook/vjepa2-vitg-fpc64-384`]), **VLM** (`Qwen3.5-2B` zero-shot & `S-06` LoRA-SFT), and **Classical Control** (privileged state vs zero-training RGB CV).
   - Distinguish the two ARC protocols clearly: **`Goal-Conditioned ARC-Ops`** (`v0.2`–`v0.4`, given `(x_0, x_goal)`) vs **`3-Pair Few-Shot ARC Rule Induction`** (`v0.7` `G-04`, given 3 `(input_k, output_k)` demo pairs + unseen `test_input`, zero access to `test_output`, over the 12-operator DSL).
   - Always label `LIBERO` / `ViZDoom` / `Mind2Web+AC` numbers as **offline held-out metrics**, and explicitly state the **`4× H200` scaling boundary** (why multi-node pretraining, `Open-X`/`ManiSkill3`, and live `OSWorld`/`BrowserGym` VMs are open community scale tracks in [`docs/ROADMAP.md`](docs/ROADMAP.md)).
2. **Never evaluate JEPA health by Step-1 L1, `eRank`, OR `isotropy` alone:**
   - Dead encoders (`mean_std = 0.0002`) can fake `eRank = 57–69` and `isotropy = 0.92–0.97`. Use `CollapseGuard` (`latentlab/models/jepa_ecosystem.py`) and closed-loop control SR.
3. **Never commit secrets, `.pt`/`.safetensors` checkpoints, `data_cache/`, large videos, or hardcoded machine-local user directories.**
4. **Never overwrite historical `benchmarks/*.json` files** — write new runs to new versioned JSON files.
5. **Verified `v1.1` Algorithmic & Systems Defaults:**
   - Optimizer & anti-collapse: AdamW `lr=8e-4, wu=0.10, wd=5e-2, β=(0.9,0.95)`, `SIGReg(0.10) + EMA(0.992)` + `CollapseGuard`.
   - Distractor + POMDP hazard control: **`HA-CALI` (joint `IDM + Hazard V/R` subspace) + `GRU-Unrolled CEM`** (never IDM-only `CALI` when exogenous uncontrollable traffic/hazards determine survival!).
   - Multi-particle contact + `SE(2)` pose: **`DualStreamSpatialKeypointJEPA`** (`8×8` peak-contact + `16×16` `SE(2)` keypoints, `latentlab/models/foundational_laws.py`).
   - Discrete UI modal jumps: **`HazardAwareHJEPA(..., discrete_jump_gate=True)`** + hybrid click-preserving CEM (`97.5% ± 3.5%` 4-step popup GUI SR, `-28.4%` jump `L1`).
   - Sub-3ms compiled planning + runtime safety shield: **`CUDAGraphSpatialCEMPlanner`** (`2.90 ms / 345.3 Hz`, `24×` speedup) + **`OpenJevConstraintJudge`** (`0.13 ms` per `576` imagined states).

## 3. Verified Local Checks & Commands
```bash
# Mandatory before every commit (CPU-fast, <6s)
ruff check latent_journey/ latentlab/ examples/ tests/ scripts/
pytest -v tests/

# Quick 5-second single-file runnable examples
python examples/01_compare_when_to_use_jepa.py --quick
python examples/02_train_dual_stream_jepa.py --quick
python examples/03_sub3ms_cudagraph_planner.py --quick

# Reproduce latest 3-seed breakthroughs (scripts/repro/)
python scripts/repro/run_v10_todo1_todo2_benchmarks.py --mode todo2 --gpu 0
python scripts/repro/run_v11_jump_gated_gui_3seed.py --mode seed --seed 42 --gpu 0 --out /tmp/v11_s42.json
```

## 4. Multi-Agent Workflow Contract
1. Check [`docs/ROADMAP.md`](docs/ROADMAP.md) §2 (`[ ]` open tasks) and [`docs/deep_dives/EXPERIMENT_LEDGER.md`](docs/deep_dives/EXPERIMENT_LEDGER.md) before launching GPU jobs.
2. Save raw JSON results to `benchmarks/`, follow the 4 fair comparison rules in [`docs/ROADMAP.md`](docs/ROADMAP.md), and run `ruff` + `pytest` before committing.
