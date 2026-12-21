<div align="center">
  <img src="assets/logo_latentlab.png" alt="LatentLab" width="480" />

  <p><b>An Open Empirical Testbed Probing Two Core Questions: Why JEPA, and What JEPA</b></p>

  <p>
    <a href="index.html"><b>Blog Homepage &amp; 10s Motion Demo</b></a> ·
    <a href="examples/07_jepa_pretrain_rl_moe_infra_todo.py"><b>Pretrain / RL / MoE &amp; Scaling TODOs</b></a> ·
    <a href="examples/README.md"><b>8 Single-File Examples</b></a> ·
    <a href="docs/ROADMAP.md"><b>Open Questions &amp; Roadmap</b></a> ·
    <a href="README_ZH.md"><b>中文首页</b></a>
  </p>
</div>

<p align="center">
  <img src="assets/latentlab_10s_hero.gif" alt="LatentLab 10s Motion Demo: Single Case -> 64x64 Parallel Worlds -> LatentLab Logo" width="100%" />
</p>

---

## Our Niche: `Why JEPA` and `What JEPA`

Rather than chasing closed-leaderboard SOTA on a single domain or packaging product wrappers, `LatentLab` focuses on answering two foundational questions for the open-source community with **matched compute budgets, clean code, and honest preliminary baselines**:

- **`Part I · Why JEPA?` (Ecological Niche & Complementarity)**: With mature diffusion policies (`1B DiT` and few-step distillation), autoregressive VLMs (`Qwen3.5-2B`), and classical/RL controllers already available, where does multi-step counterfactual planning in latent space actually earn its keep — and how should it pair with slow-thinking VLMs/LLMs?
- **`Part II · What JEPA?` (Stabilization, Training & Scaling Recipe)**: Why do off-the-shelf passive visual JEPAs often stall on closed-loop control? Across constant collapse vs. distractor variance hijacking, LLM-style three-stage training (`Pretrain → SFT → RL`), and batched parallel execution, what works so far and what remains unsolved?

> **Scope Note (Not Yet Scaled Up · Preliminary Catalyst)**: Current experiments in `LatentLab` **have not yet been scaled to large-scale foundation pretraining**. All runs use matched hardware and a modest fixed training budget (`3` seeds `42, 123, 2026`) as an **honest preliminary starting point (`抛砖引玉`)** to spark community investigation rather than claim final scaling laws. Rather than conflating toy checks with benchmark testing, our environments follow a strict **three-tier functional division (`Toy` = Training Probe · `Simple` = Standard Test · `Hard` = Community Frontier)**, paired with runnable blueprints &amp; open TODOs for **JEPA Pretrain Infra, Latent-GRPO RL Infra, preliminary Sparse MoE-JEPA, and `1.1B–3.8B` distributed scaling**.

<p align="center">
  <img src="assets/fig_4_3tier_progression.png" alt="LatentLab 3-Tier Roles: Toy (Train Probe) -> Simple (Test) -> Hard (Frontier)" width="88%" />
</p>

| Setting | Functional Role | Purpose &amp; Representative Environments |
| :--- | :---: | :--- |
| **Toy** | **Training Probe**<br>*(训练探针)* | **Online training-time health monitor** ([`run_toy_training_probe`](latentbench/scoreboard.py), excluded from test scores): `<5s` probes run *during training* to catch constant collapse, Fake-`eRank`, distractor variance hijacking (`Ctrl-Var`), and action-deafness early. |
| **Simple** | **Standard Test**<br>*(标准测试)* | **Closed-loop benchmark test suite**: single-stage simulation tasks (3D rigid-body lift/wipe, headless Chromium actions, 3D arena navigation, few-shot rule induction) used to test and compare trained models against cross-paradigm pass lines. |
| **Hard** | **Community Frontier**<br>*(联合社区探索边界)* | **Co-explored open capability frontier**: unsaturated multi-stage 3D contact/stacking, 3-stage popup web flows, 3D POMDP mazes, and Depth-5 OOD search — seeded with honest preliminary baselines to explore JEPA's upper boundary together with the community. |

---

## Part I · `Why JEPA?` — Cross-Paradigm Niche, Few-Step DiT &amp; `VLM + JEV` Complementarity

> Detailed task breakdowns, hyperparameter sweeps, and failure analyses live in the **[Blog Homepage (`index.html`)](index.html)** (mirrored at **[`demo/index.html`](demo/index.html)**) and **[`docs/RESULTS.md`](docs/RESULTS.md)**.

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="Part I: Why JEPA - Cross-Paradigm Baselines, Few-Step DiT, and Qwen + JEV" width="100%" />
</p>

| Method | Simple | Hard | Acc | Speed | Eff | Robust | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pixel RL | 10.5 | 5.3 | 7.6 | 85.5 | 4.2 | 25.2 | 26.9 |
| Classical MPC | 14.3 | 15.0 | 14.7 | 83.9 | 36.0 | 45.9 | 40.6 |
| Qwen3.5-2B | 28.2 | 18.0 | 22.6 | 34.6 | 64.6 | 62.4 | 43.4 |
| 1.03B DiT (10-Step) | 41.2 | 17.8 | 28.4 | 47.0 | 74.7 | 61.1 | 49.6 |
| 1.03B DiT (2-Step) | 37.5 | 13.5 | 24.3 | 69.3 | 63.9 | 65.3 | 51.5 |
| Qwen3.5-2B (+MLP) | 32.7 | 18.1 | 24.6 | 61.4 | 70.3 | 72.8 | 53.2 |
| **Qwen3.5-2B (+JEV)** | 46.5 | **30.6** | 37.8 | 56.6 | **100.0** | 77.3 | **63.9** |
| JEPA (Untuned) | 28.5 | 7.2 | 16.8 | 80.2 | 44.2 | 79.8 | 50.7 |
| JEPA (Pretrain) | 14.8 | 9.4 | 11.8 | 73.6 | 33.7 | 54.6 | 39.2 |
| JEPA (SFT) | 46.7 | 30.5 | 37.8 | 80.2 | **100.0** | 86.7 | 70.9 |
| JEPA (RL, No KL) | 22.3 | 8.1 | 14.5 | 80.2 | 41.4 | 77.9 | 48.9 |
| JEPA (RL, +KL) | 38.2 | 26.3 | 31.7 | 80.2 | 90.6 | **88.2** | 67.3 |
| **JEPA (512× Parallel)** | **51.5** | 27.3 | **38.2** | **99.0** | **100.0** | 87.6 | **75.1** |

<p align="center">
  <img src="assets/fig_3_is_world_model_thinking.png" alt="Part I: Why JEPA - Where Multi-Step Latent Search Gains and Where It Stalls" width="100%" />
</p>

### Preliminary Observations on `Why JEPA?`
1. **Fast Multi-Step Counterfactual Planning (vs. `1.03B DiT` &amp; Few-Step Distillation)**: `2-Step Reflow` distillation accelerates reactive diffusion policies `7.9×` (`49.6 → 51.5`, avoiding the `41.8` mode-averaging drop of naive `1-Step` Euler). However, for **multi-step world-model planning (MPC)**, diffusion must still invoke its `1B` backbone at every imagined step (`2.39 s` across `512` worlds even at `1-Step`), whereas encoding observations once and rolling out a lightweight compiled latent predictor runs in **`53.8 ms`** (`44×–441×` faster) and yields its largest gains on combinatorial deadlocks, 3D POMDPs, and articulated latches (while stochastic diffusion retains an edge on single-step bimodal actions).
2. **Complementarity with VLMs (`Qwen3.5-2B + JEV Head`)**: Coupling `Qwen3.5-2B` semantic conditioning with a target-decoupled **`JEV` latent world-planning head** (avoiding frame-to-frame VLM hidden-state jitter in `z_{t+1}`) runs **`9.8×` faster** than autoregressive action tokens (`446 ms` vs `4.35 s` / `512` worlds) and lifts `Overall` from `43.4` (`53.2` with a direct MLP head) to **`63.9`** (**`30.6%` on `Sim-Hard`**), pointing toward a practical `System 2 VLM × System 1.5 JEPA` division of labor.

---

## Part II · `What JEPA?` — Anti-Collapse Zoo (15 Methods &amp; Credits), 3-Stage Training &amp; Open Limits

### 1. Anti-Collapse &amp; Variance-Hijacking Ablation (15 Methods · 3 Seeds · 24 Credited Repos)

In action-conditioned world models, preventing **constant collapse** (`Std → 0`, where scale-invariant spectral `eRank` still reads `48.8` on FP32 dust) is not enough; **distractor variance hijacking** causes task-agnostic regularizers to spend `90%+` of latent capacity on animated background noise while losing tiny cursors or 3D gripper contact. Under a matched backbone and budget ([`latentlab/models/anti_collapse_zoo.py`](latentlab/models/anti_collapse_zoo.py), raw log [`benchmarks/v16_anti_collapse_zoo_ablation.json`](benchmarks/v16_anti_collapse_zoo_ablation.json)), we compare **15 methods across 4 families** and credit their official open-source repositories:

<p align="center">
  <img src="assets/fig_5_anti_collapse_ablation.png" alt="Part II: What JEPA - 15-Method Anti-Collapse Ablation and Controllable Variance" width="100%" />
</p>

| Method | Family | Std | eRank | Ctrl-Var | Clean (%) | Dist/OOD (%) | 3D Grasp (%) | Official Open-Source Credits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Unregularized | Control | 0.0002 | 48.8 *(Fake)* | 0.0% | 3.1 ± 2.6 | 4.2 | 0.0 | — *(No EMA / No Reg collapse control)* |
| SimSiam | Asymmetric / EMA | 0.7945 | 3.7 | 48.7% | 30.2 ± 17.0 | 15.6 | 0.0 | [facebookresearch/simsiam](https://github.com/facebookresearch/simsiam) |
| EMA + Target LN | Asymmetric / EMA | 0.1333 | 24.8 | 54.5% | 17.7 ± 2.9 | 14.6 | 0.0 | [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa) · [vjepa2](https://github.com/facebookresearch/vjepa2) · [mila-iqia/spr](https://github.com/mila-iqia/spr) |
| DINO Centering | Asymmetric / EMA | 0.2036 | 22.5 | 50.8% | 25.0 ± 9.2 | 14.6 | 0.0 | [facebookresearch/dino](https://github.com/facebookresearch/dino) · [dinov2](https://github.com/facebookresearch/dinov2) |
| Barlow Twins | Cov / Whitening | 0.0392 | **147.8** | 32.7% | 12.5 ± 2.6 | 14.6 | 8.3 | [facebookresearch/barlowtwins](https://github.com/facebookresearch/barlowtwins) |
| VICReg | Cov / Whitening | 0.9278 | 59.1 | 9.3% | 20.8 ± 2.9 | 17.7 | 8.3 | [facebookresearch/vicreg](https://github.com/facebookresearch/vicreg) · [eb_jepa](https://github.com/facebookresearch/eb_jepa) · [vicregl](https://github.com/facebookresearch/vicregl) |
| W-MSE Whitening | Cov / Whitening | 0.2757 | 5.3 | 14.3% | 5.2 ± 3.9 | 4.2 | 4.2 | [htdt/self-supervised](https://github.com/htdt/self-supervised) · [vturrisi/solo-learn](https://github.com/vturrisi/solo-learn) |
| MMCR Capacity | Cov / Whitening | 0.1958 | 28.7 | 10.6% | 3.1 ± 4.4 | 4.2 | 0.0 | [ThomasYerxa/mmcr](https://github.com/ThomasYerxa/mmcr) |
| Align &amp; Uniform | Dist / Simplex | 0.2367 | 80.1 | 2.8% | 6.2 ± 8.8 | 11.5 | 0.0 | [ssnl/align_uniform](https://github.com/ssnl/align_uniform) |
| SimNorm | Dist / Simplex | 0.1764 | 32.1 | 52.0% | 18.8 ± 11.7 | 10.4 | 4.2 *(Door 29.2)* | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) · [lavoiems/simplicial-embeddings](https://github.com/lavoiems/simplicial-embeddings) |
| **SIGReg** | Dist / Simplex | 0.9134 | 19.5 | 16.8% | 29.2 ± 6.4 | 19.8 | 4.2 *(Door 20.8)* | [galilai-group/lejepa](https://github.com/galilai-group/lejepa) · [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) |
| SADL | Dist / Simplex | 0.6133 | 35.3 | 19.8% | 20.8 ± 6.4 | 5.2 | 4.2 | [zju3dv/SADL](https://github.com/zju3dv/SADL) |
| DISReg + C-SWM | Control-Grounded | 0.7456 | 30.8 | 21.8% | 21.9 ± 0.0 | 9.4 | 0.0 *(Nav 83.3)* | [mkarmann/motion-jepa](https://github.com/mkarmann/motion-jepa) · [tkipf/c-swm](https://github.com/tkipf/c-swm) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) |
| **DINO-WM (Frozen)** | Control-Grounded | 0.4130 | 18.9 | 23.1% | **59.4 ± 8.8** | **36.5** | 0.0 *(Nav 100)* | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) · [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |
| **EMA + SIGReg + HA-CALI** | Control-Grounded | **0.9495** | 10.2 | **71.0%** | **52.1 ± 1.5** | **32.3** | **45.8** | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) · [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) · [danijar/dreamerv3](https://github.com/danijar/dreamerv3) |

### 2. LLM-Style Three-Stage Training (`Pretrain → SFT → RL`) &amp; Parallel Infrastructure

<p align="center">
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="Part II: What JEPA - Three-Stage Training Dynamics and 512-World Planning Latency" width="100%" />
</p>

### Preliminary Observations &amp; Open Questions on `What JEPA?`
1. **`SIGReg` Leads EMA-Free SSL, While Frozen Features &amp; Controllable Subspaces Complement Each Other**: Under our small fixed budget, `SIGReg` (`29.2%`) is the steadiest EMA-free regularizer (outperforming distractor-hijacked `VICReg` and metric-distorting `W-MSE`). **Frozen `DINO-WM` (`59.4%`)** excels at macro navigation and UI layout yet scores `0%` on millimeter 3D jaw grasp, whereas from-scratch **`EMA + SIGReg + HA-CALI`** reaches **`71.0%` controllable variance** and **`45.8%` 3D grasp** (`±1.5%`) — motivating pretrained backbones paired with lightweight `HA-CALI LoRA` adaptation.
2. **Imagined Latent RL Requires Prior Anchoring**: Passive pretraining alone (`39.2`) lacks action causality, and unanchored imagined RL (`48.9`) exploits world-model error within 3 rollout steps; SFT-prior KL anchoring (`67.3`, `88.2` robustness) offers a workable baseline, while preference-based `Latent-GRPO / DPO` for fine contact remains open.
3. **Long-Horizon `Sim-Hard` Remains Wide Open**: Unscaled modest-budget runs stay at `2.4%` on 3D two-cube stacking and `8.3%` on 3-stage browser workflows, motivating the runnable **JEPA Pretrain, Latent RL, Sparse MoE, and `1.1B–3.8B` Large-Scale Training TODOs** below.

---

## Preliminary Infra Exploration &amp; Open Scaling TODOs (Pretrain · Latent-GRPO · Sparse MoE)

Scaling JEPA from controlled probes to foundation world models requires JEPA-specific training and rollout infrastructure: mixing massive unlabeled video with scarce action labels, preventing imagined-RL reward hacking without fragile value critics, and expanding dynamics capacity across discontinuous physical regimes. Under [`latentlab/infra/`](latentlab/infra/), we ship runnable PyTorch reference modules and preliminary micro-probes (**no full large-scale training required to verify**; raw log [`benchmarks/v17_infra_and_moe_preliminary_probe.json`](benchmarks/v17_infra_and_moe_preliminary_probe.json)) as open community TODOs:

| Open Track | Reference Module | Preliminary Mechanism Design (Runnable Today) | Micro-Probe Signal &amp; Community Scaling TODO |
| :--- | :--- | :--- | :--- |
| **Pretrain Infra**<br>*(Mask Pruning + Distributed Isotropy)* | [`pretrain_infra.py`](latentlab/infra/pretrain_infra.py) | `SpatioTemporalBlockMasker` context-only token pruning + secondary CUDA-stream `AsyncEMA` + differentiable cross-rank `DistributedIsotropyReducer` | **`3.39×` online ViT speedup** on `1,024`-token video tubelets while preventing small-microbatch `SIGReg` rank starvation; **`TODO-PRE-1`**: jagged `FlexAttention` packing. |
| **Pretrain Data Mix**<br>*(95% Unlabeled Video Bridge)* | [`pretrain_infra.py`](latentlab/infra/pretrain_infra.py) | `LatentActionBridge` parameter-free `FSQ` inverse-latent-action bottleneck unifying unlabeled video &amp; action trajectories in one predictor pass | Trains the action predictor jointly with only `5%` action labels; **`TODO-PRE-2`**: large-scale web video + embodied/GUI streaming &amp; label-ratio phase curves. |
| **Latent RL Infra**<br>*(Pessimistic `Latent-GRPO`)* | [`rl_infra.py`](latentlab/infra/rl_infra.py) | `VectorizedLatentImaginationEnv` + critic-free `LatentGRPOTrainer` + `<3%`-param orthogonal ensemble epistemic pessimism + `HallucinationCalibrationBuffer` | **`871.5k` imagined transitions/s** across `2,048` GPU worlds; cuts world-model reward-trap exploitation from `97.7% → 0.0%` (`+31.8%` true return over SFT); **`TODO-RL-1..2`**: async Dyna replay calibration. |
| **Sparse MoE-JEPA**<br>*(Preliminary Exploration)* | [`moe_jepa.py`](latentlab/infra/moe_jepa.py) | `1` Shared Smooth Inertial Expert + `E` Routed Regime Experts with **auxiliary-loss-free bias load balancing** (`AuxFreeTopKRouter`, preserving latent geometry) | 3-seed micro-probe spontaneously specializes routing across smooth motion, stiff contact &amp; UI jumps (`JS/KL=0.167`), while exposing `2.1×` unfused dispatch overhead; **`TODO-MOE-1`**: `Grouped-GEMM` + `EP`. |
| **Large-Scale Training**<br>*(1.1B–3.8B Blueprints)* | [`scale_todo.py`](latentlab/infra/scale_todo.py) · [`examples/05`](examples/05_scale_1b_jepa_3stage_todo.py) | `Action-JEPA-1.1B-Dense` (`ViT-g/14` + `12L` Predictor, FSDP2) and `MoE-Action-JEPA-3.8B-A1.1B` (`16` experts Top-2, `1.14B` active, FSDP2 + `EP=8/16`) | **`TODO-SCALE-1`**: multi-node `Pretrain → HA-CALI LoRA → Pessimistic Latent-GRPO` training to test whether `Sim-Hard` 3D stacking &amp; multi-tab web flows break `60%+` (see [`docs/ROADMAP.md`](docs/ROADMAP.md)). |

---

## Quickstart

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"   # Optional 3D MuJoCo & Chromium sim: pip install -e ".[sim]"

# 1. Inspect the 3-tier evaluation board & plug-in task/solver API
latentbench --tiers --leaderboard
python examples/04_latentbench_leaderboard.py

# 2. Run the 512-world planner, 15-method anti-collapse playground, Pretrain/RL/MoE infra & 1B–3.8B TODOs
python examples/00_fleet512_parallel_anchor.py --quick
python examples/06_anti_collapse_zoo_playground.py
python examples/07_jepa_pretrain_rl_moe_infra_todo.py --dry-run
python examples/05_scale_1b_jepa_3stage_todo.py --dry-run
```

## License

Apache-2.0.
