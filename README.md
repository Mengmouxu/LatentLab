<div align="center">
  <img src="assets/logo_latentlab.png" alt="LatentLab" width="460" />

  <p><b>Open Research Lab &amp; Fast Parallel Planning Testbed for JEPA World Models</b></p>

  <p>
    <a href="demo/index.html"><b>Project Page &amp; Blog</b></a> ·
    <a href="examples/05_scale_1b_jepa_3stage_todo.py"><b>1B 3-Stage Reference TODO</b></a> ·
    <a href="examples/README.md"><b>6 Single-File Examples</b></a> ·
    <a href="docs/ROADMAP.md"><b>Community Roadmap</b></a> ·
    <a href="README_ZH.md"><b>中文首页</b></a>
  </p>
</div>

<p align="center">
  <img src="assets/latentbench_8x8_showcase.gif" alt="LatentLab 8x8 Parallel Latent Planning Rollouts" width="100%" />
</p>

---

## What is `LatentLab`?

`LatentLab` investigates a focused scientific and systems question: **under matched data and compute budgets, where do latent-space world models (JEPA) outperform pixel RL, diffusion policies, and autoregressive VLMs — where do they fail — and how should we train and parallelize them?**

To prevent 2D toy inflation, representative probe tasks (spanning 3D rigid/articulated contact physics, live headless browser DOM workflows, 3D partial-observability mazes, and compositional rule search) are stratified into three difficulty tiers, with **`Toy` strictly excluded from primary capability scores** (`Primary Acc = 45% × Simple + 55% × Hard`):

<p align="center">
  <img src="assets/fig_4_3tier_progression.png" alt="LatentLab 3-Tier Evaluation Ladder" width="90%" />
</p>

| Tier | Weight | Role &amp; Representative Probe Environments |
| :--- | :---: | :--- |
| **Toy** | 0% *(Isolated)* | `<5s` diagnostic probes for isolating fake-`eRank` collapse and background variance hijacking. |
| **Sim-Simple** | 45% | Single-stage simulation probes (3D MuJoCo 7-DoF Panda lift/wipe, headless Chromium actions, 3D arena navigation, few-shot rule induction). |
| **Sim-Hard** | 55% | Multi-stage contact &amp; long-horizon probes (3D spring-latch door opening, two-cube stacking with wrist PiP, 3-stage dark-pattern web workflows, 3D key-lava POMDP maze, Depth-5 OOD rule search). |

---

## Summary Results (Fixed Budget · 3 Seeds: `42, 123, 2026`)

> Full per-task breakdowns, hyperparameter sweeps, and failure analyses are presented in the **[Project Page &amp; Research Blog (`demo/index.html`)](demo/index.html)** and **[`docs/RESULTS.md`](docs/RESULTS.md)**.

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="Overall Evaluation Scores and Difficulty-Tier Scaling" width="100%" />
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
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="Three-Stage Training Recipe and 512-World Planning Latency" width="100%" />
</p>

<p align="center">
  <img src="assets/fig_3_is_world_model_thinking.png" alt="Where Latent Planning Gains and Open Hard Tasks" width="100%" />
</p>

### 5 Locked Takeaways
1. **Collapse Regulation &amp; Controllable Subspaces Matter**: Untuned JEPA (`50.7`) barely clears non-JEPA baselines; adding isotropic `SIGReg` and controllable subspace alignment (`HA-CALI`) lifts `Overall` to **`70.9`** (and 3D spring-latch door opening from `40.5% → 78.6%`).
2. **LLM-Style `Pretrain → SFT → RL` Requires KL Anchoring**: Passive pretraining alone (`39.2`) lacks action causality, and unanchored imagined RL (`48.9`) exploits world-model error within 3 rollout steps; SFT-anchored KL RL stabilizes **`67.3`** with peak **`88.2`** OOD robustness.
3. **Few-Step DiT Distillation Helps Reactive Policies, Not Multi-Step MPC**: Naive `1-Step` Euler collapses (`41.8`), while `2-Step Reflow` distillation speeds up direct policies `7.9×` and lifts DiT `Overall` to **`51.5`**; yet even **`1-Step 1.03B DiT` MPC takes `2.39 s` across 512 worlds** (**`44×` slower** than **`53.8 ms`** Compiled Parallel JEPA) because the `1B` backbone must run at every imagined rollout step.
4. **`Qwen3.5-2B + JEV Head` Demonstrates VLM × JEPA Complementarity (`43.4 → 63.9`)**: Mixing raw VLM hidden states directly into the JEPA prediction target $z_{t+1}$ causes rollout target jitter; decoupling clean spatial dynamics from Qwen semantic subgoal/shield conditioning lifts `Qwen3.5-2B` from `43.4` (`53.2` with a direct MLP head) to **`63.9` Overall** and **`30.6%` on `Sim-Hard`** (`9.8×` faster than AR token decoding).
5. **`Sim-Hard` Remains Unsaturated, With a `1B` 3-Stage Scaling Blueprint Ready**: Small-budget runs remain at `2%–10%` on 3D two-cube stacking and 3-stage browser workflows; **[`examples/05_scale_1b_jepa_3stage_todo.py`](examples/05_scale_1b_jepa_3stage_todo.py)** provides a runnable **`1.08B` Action-JEPA (`ViT-g` + `Latent-GRPO`) 3-stage reference skeleton** for community scaling.

---

## Quickstart

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"   # Optional 3D MuJoCo & Chromium sim: pip install -e ".[sim]"

# 1. Inspect the 3-tier evaluation board & plug-in task/solver API
latentbench --tiers --leaderboard
python examples/04_latentbench_leaderboard.py

# 2. Run the 512-world parallel planner & 1.08B 3-stage JEPA reference skeleton (TODO)
python examples/00_fleet512_parallel_anchor.py --quick
python examples/05_scale_1b_jepa_3stage_todo.py --dry-run
```

Want to contribute an open `Sim-Hard` environment or scale the `1B` 3-stage pipeline? See **[`docs/ROADMAP.md`](docs/ROADMAP.md)**.

## License

Apache-2.0.
