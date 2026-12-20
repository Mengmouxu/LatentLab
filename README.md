<div align="center">
  <img src="assets/logo_nanolatent.png" alt="NanoLatent" width="460" />

  <p><b>Minimal, High-Throughput Parallel JEPA Dynamics Solver — for LLM Synergy, Policy &amp; RL</b></p>

  <p>
    <a href="examples/00_fleet512_parallel_anchor.py"><b>512-World Example</b></a> ·
    <a href="demo/index.html"><b>Blog &amp; Interactive Demo</b></a> ·
    <a href="docs/ROADMAP.md"><b>Roadmap &amp; TODOs</b></a> ·
    <a href="docs/RESULTS.md"><b>Results &amp; Appendix</b></a> ·
    <a href="README_ZH.md"><b>中文首页</b></a>
  </p>
</div>

---

## Why `NanoLatent`? (What JEPA Is Actually For)

Pixel Diffusion models are **expensive renderers** (10–20 iterative denoising steps per frame). Multimodal LLMs are **slow semantic reasoners**. **JEPA's natural role is the fast *parallel latent dynamics solver & planner* sitting right between them**:

1. **Built to Pair with LLMs (System 2 × System 1.5)**: A `2B` VLM compiles a natural-language goal & safety rule **once at `t=0`** into a 4-float constraint tensor; hundreds of parallel JEPA solvers then simulate tens of thousands of future branches per millisecond to prune runtime hazards.
2. **Stronger than Diffusion for Policy Search & RL**: Skipping pixel reconstruction lets a single H200 run **`512,000` differentiable `512`-actor imagined RL transitions in `15.7 s`** (lifting 0-step policy SR from `90.6% → 100.0%`, **`86×` faster** than a `1.03B DiT` diffusion world model).
3. **The Real Bottleneck Is Two Engineering Layers**: Minimal open-source JEPAs (`LeWM` + Python loops) fail out of the box. `NanoLatent` packages the **training stability stack** (`CollapseGuard`, policy trust-region anchoring, dual-stream contact+keypoints, discrete UI jump gates) and **parallel rollout infra** (`BatchedFleetJEPAPlanner`: Triton + BF16 `CUDAGraph`s) in clean, hackable PyTorch.

---

## Flagship Benchmark: `LiveDispatch-512` (vs. `1.03B Diffusion` & `2B VLM`)

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="512-World Showdown" width="100%" />
</p>

<p align="center">
  <img src="assets/fig_3_is_world_model_thinking.png" alt="LiveDispatch-512 Concurrent Worlds" width="100%" />
</p>

Evaluated across **512 concurrent live worlds** (4 physical & UI control regimes × 128 held-out missions with unseen natural-language safety directives, locked `18,000` offline transitions/regime on `4× NVIDIA H200`):

| Method (Locked 18k Offline Data, 0 Train Crashes) | 512-World Success | Unseen Hazard Crash | 512-World Step (`4× H200`) | Core Bottleneck / Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3.5-2B` Alone** *(2.2B Pretrained VLM)* | `0.0%` | `100.0%` *(blindspot)* | `4,351 ms` | Understands English rules, fails continuous multi-step contact physics. |
| **Naive JEPA** *(`LeWM` + Python Loop)* | `9.4%` | `40.6%` *(popup trap)* | `1,884 ms` | Euclidean L2 traps on locks/walls; Python kernel loop starves GPU. |
| **`1.03B DiT Diffusion` World-Model MPC** | `24.2%` | `12.5%` | `21,563 ms` *(21.6 s)* | Multi-step pixel ODE denoising hits a brutal **`401×`** parallel compute wall. |
| **`1.03B DiT Diffusion` 10-Step Policy** | `32.2%` | `13.3%` | `410 ms` | Open-loop action cloning cannot detour unseen runtime language hazards. |
| **`Qwen3.5-2B` + `512× NanoLatent`** | **`83.4%`** *(Latch/GUI `100%`)* | **`3.9%`** *(`60.2%` w/o LLM)* | **`53.8 ms`** *(`0.105 ms`/world)* | **1-shot LLM rule compile + `98,304` parallel rollouts/tick (`401×` faster, `1.96M` steps/s peak).** |

---

## 30-Second Quickstart

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

# Run the single-file parallel JEPA solver + imagined RL example in ~5s (drop --quick for full 512 worlds)
python examples/00_fleet512_parallel_anchor.py --quick

# Inspect all 24 baselines and 14 environments (including 2048 / ARC / Sokoban sanity probes)
nanolatent --list --summary
```

---

## Minimal Repo Map

- **[`nanolatent/`](nanolatent/__init__.py) & [`latentlab/models/fleet_parallel.py`](latentlab/models/fleet_parallel.py)** — `BatchedFleetJEPAPlanner`, `1.03B DiT` Rectified-Flow Diffusion baseline, and `512`-actor vectorized imagined RL.
- **[`examples/`](examples/README.md)** — **4 ~100-line single-file scripts** (`00` 512-world parallel fleet, `01` classical vs JEPA, `02` dual-stream keypoints, `03` single-world `2.90 ms` CUDA-Graph CEM).
- **[`docs/RESULTS.md`](docs/RESULTS.md)** — Engineering recipe chart (training stack + parallel throughput) + collapsible tables & arcade/puzzle appendix backed by **73 immutable JSON logs** in `benchmarks/`.
- **[`docs/ROADMAP.md`](docs/ROADMAP.md)** — `[x]` built code modules and `[ ]` open community tasks with target files & pass criteria.

## License

Apache-2.0.
