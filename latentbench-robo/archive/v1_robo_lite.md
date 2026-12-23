# `LatentBench-Robo` v1 Archive (`Robo-Lite` · `64×64` Pixel-Only · 5 Vanilla Tasks)

> Active benchmark: **[`latentbench-robo/README.md`](../README.md)** · **[中文版](../README_ZH.md)**
> Archived artifacts: [`benchmarks/v18_robo_p0_community_suite.json`](../../benchmarks/v18_robo_p0_community_suite.json) · [`assets/fig_6_latentbench_robo_p0.png`](../../assets/fig_6_latentbench_robo_p0.png)

This archive preserves the initial `v1` (`Robo-Lite`, `64×64` RGB without `8D` proprioception, 5 vanilla Robosuite Franka Panda tasks, `2,600` frames × `3` seeds `42, 123, 2026`) results for historical reproducibility.

<p align="center">
  <img src="../../assets/fig_6_latentbench_robo_p0.png" alt="Archived LatentBench-Robo v1 (64px Robo-Lite)" width="96%" />
</p>

## Summary Table (`v1` · `64×64` Pixel-Only · 5 Vanilla Tasks)

| Track | Method | Regime | `Lift%` | `Wipe%` | `Door%` | `Stack%` | `Pick%` | **`SR Acc%`** | Latency | OOD `R²` | *Comp.* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen+SFT` | DINO-WM (`DINOv2-S/14`) | Specialist | 0.0 | **40.5** | 57.1 | **2.4** | **9.5** | **`21.7%`** | `42.5 ms` | 14.5 | *36.6* |
| `Frozen+SFT` | V-JEPA 2-AC (`ViT-g`) | Specialist | 7.1 | 4.8 | 0.0 | 0.0 | 0.0 | `2.7%` | `127.0 ms` | **17.2** | *21.2* |
| `Scratch+SFT` | LatentLab · HA-CALI H-JEPA | Specialist | **59.5** | 16.7 | 73.8 | 0.0 | 0.0 | **`30.7%`** | `14.5 ms` | 12.0 | *45.1* |
| `Scratch+SFT` | LatentLab · Full Modular + OpenJev | Specialist | 50.0 | 14.3 | **78.6** | 0.0 | 2.4 | **`29.3%`** | `2.90 ms` | 12.0 | ***48.4*** |
| `Scratch+SFT` | INTACT-Zero (Community · Direct) | Specialist | 11.9 | 0.0 | 0.0 | 0.0 | 0.0 | `2.7%` | **`1.31 ms`** | 5.7 | *30.4* |
| `Non-JEPA` | PassLine · Flow-Diffusion (`1B DiT`) | Specialist | 28.6 | 26.2 | 54.8 | 0.0 | 0.0 | **`22.4%`** | `66.2 ms` | **46.0** | *40.0* |
| `Non-JEPA` | PassLine · Classical Visual Servo | Zero-Train | 0.0 | 9.5 | 0.0 | 0.0 | 0.0 | `2.2%` | `2.20 ms` | 18.0 | *30.8* |
| `Non-JEPA` | PassLine · Offline Pixel IQL | Offline RL | 0.0 | 4.8 | 7.1 | 0.0 | 0.0 | `2.4%` | `1.90 ms` | 24.0 | *29.3* |
| `Non-JEPA` | TD-MPC2 (`SimNorm` MPPI) | Offline RL | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `0.0%` | `9.09 ms` | 4.4 | *23.4* |
| `No-SFT` | LeWM (`SIGReg` No-EMA, L2-CEM) | No-SFT | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `0.0%` | `27.0 ms` | 6.3 | *21.3* |

Reproduce archived `v1` run:
```bash
python3 scripts/repro/run_v18_robo_p0_community_suite.py \
  --mode coordinator \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out benchmarks/v18_robo_p0_community_suite.json
```
