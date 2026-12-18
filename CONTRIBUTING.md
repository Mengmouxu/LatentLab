# Contributing to LatentDive

Thanks for joining! **LatentDive** is a **reproducible, honest JEPA-for-Control science bench & millisecond latent search engine** organized around **Two Core Research Pillars** (see [`docs/COLLABORATOR_SYNC.md`](docs/COLLABORATOR_SYNC.md)):

1. **Track 1 — Positioning JEPA (*"Why JEPA?"*):** Fair Pareto comparisons against Flow-Diffusion, VQ-AR, and VLMs (`Qwen3.5` Zero-Shot & LoRA-SFT), latency/throughput scaling laws, and System-2 × System-1.5 hybrids.
2. **Track 2 — Diagnosing JEPA's Limits (*"How to Build Next-Gen JEPA?"*):** Anti-collapse phase boundaries (`S-02`), Dense vs. Sparse representation duality (`S-01`), stochastic rollouts (`S-03`), long-horizon planning & deadlocks (`S-04`), and 3D POMDP temporal memory (`S-05`).

> **Note on Scope:** Live OS desktop CUA drivers (macOS/Linux/Windows screen capture & injection) and real `MineRL / VPT` training are scoped as **Downstream Community Plugin Tracks** — welcome as modular PRs, separate from the core probe & benchmark suite.

## High-Impact Contribution Areas

### Core Science Bench (`Track 1` & `Track 2`)
- **Parameter Sweeps (`S-01`–`S-06`):** Check [`docs/COLLABORATOR_SYNC.md`](docs/COLLABORATOR_SYNC.md#3-参数搜索与系统扫描矩阵parameter-search--sweep-matrix) — pick an unassigned sweep, save raw JSON to `benchmarks/`, and update the summary table.
- **Defect Fixes (`D-01`–`D-12`):** LoRA-SFT `Qwen3.5-2B` baseline (`D-01`), Goal-Conditioned → Few-Shot 3-Pair ARC hybrid (`D-02`), Stochastic latent residuals (`D-04`), 4-frame POMDP memory (`D-05`), `H-JEPA` + Latent MCTS (`D-06`), `CollapseGuard` callback (`D-09`).
- **New Encoders / Baselines (`latentdive/encoders/`, `latentdive/models/baselines.py`):** Drop-in adapters for `V-JEPA 2.1`, `DINOv3`, `LeWM`, or stronger diffusion/AR baselines under matched budgets.
- **Unit Tests & Repro Hygiene (`tests/`):** Expand CPU-safe tests (losses, anti-collapse metrics, datasets, baselines) and consolidate standalone `scripts/` into clean config-driven runners.

### Downstream Community Plugin Tracks
- **Live Desktop CUA OS Backends (`latentdive/runtime/`):** Plug `ScreenCaptureKit` (macOS), `PipeWire`/`ydotool` (Linux), or `DXGI`/`UIA` (Windows) into the desktop runtime interface with instant human-yield safety.
- **Real Minecraft & Closed-Loop Simulators (`latentdive/adapters/minecraft.py`):** Connect real `MineRL`/`MineDojo`/VPT datasets, or closed-loop `LIBERO` / `OSWorld` / `ViZDoom` evaluation wrappers.

## Development Setup

```bash
git clone https://github.com/WayneJin0918/LatentDive.git
cd LatentDive
pip install -e ".[dev]"
ruff check latentdive/ tests/
pytest -v tests/
```

## Pull Request Checklist

- **Scientific Honesty:** Clearly state training provenance (*100% From-Scratch* vs. *Frozen Backbone + Scratch Predictor* vs. *Zero-Shot* vs. *LoRA-SFT*) and distinguish offline metrics from closed-loop rollouts.
- **Reproducibility:** No hardcoded personal filesystem paths (use CLI flags, env vars, or `huggingface_hub.hf_hub_download`).
- **Verification:** `ruff check latentdive/ tests/` and `pytest -v tests/` must pass on CPU (defined in `docs/ci-template.yml`).
- **Artifacts:** Commit raw evaluation JSON under `benchmarks/` (not `.pt` checkpoints or large raw videos — keep git lean!).
