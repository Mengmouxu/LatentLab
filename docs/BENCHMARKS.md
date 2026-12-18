# LatentDive Tri-Domain Benchmark & Anti-Collapse Report

All numbers below are measured on **strictly held-out real trajectories** (zero train/val episode overlap), encoded causally with Meta's frozen **`facebook/vjepa2-vitg-fpc64-384`** (1B ViT-Giant, 384px) and trained on **4× NVIDIA H200 (564GB HBM3e)** in 12m 58s (900 steps, Global Batch = 160, BF16 + `torch.compile`).

## Datasets & Strict Holdout Splits

| Domain | Dataset Source | Action Space | Train Clips (6-step) | Held-Out Val Clips |
| :--- | :--- | :--- | :---: | :---: |
| **Robotics** | `physical-intelligence/libero` | 7-DoF continuous EEF + gripper | 2,034 (64 episodes) | 509 (16 unseen episodes) |
| **Gaming** | `Yunncheng/gamewam-vizdoom` | 9-DoF continuous/multi-key + 18 maneuver classes | 1,080 (18 episodes) | 360 (6 unseen episodes) |
| **CUA (Skydive)** | `osunlp/Multimodal-Mind2Web` + `smolagents/android-control` | Cursor `(x, y)` + scroll + 6 event types + 128 key buckets | 2,769 (1,390 Desktop + 1,379 Mobile) | 585 (Official `test_website` + `test`) |
| **Total** | **Tri-Domain Unified** | **Shared `d_model=1024` Embodiment Adapter** | **5,883 clips (35,298 frames)** | **1,454 clips (8,724 frames)** |

## Measured Held-Out Results (`best.pt` — 321.1M Parameters)

| Domain | 1-Step L1 (vs Copy) | 1-Step Gain | 3-Step Rollout Gain | 1-Step CosSim | IDM MAE / Acc | Policy MAE / Acc | Reactive Speed | KV-MPPI (`K=128`) | MPPI Gain vs Rand |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Robotics (LIBERO)** | `0.1815` (`0.2038`) | **+10.9%** | **+13.5%** | `0.9575` | `0.183` | `0.162` | **2,085 FPS** (`0.48 ms`) | `606.5 ms` | **+17.1%** |
| **Gaming (ViZDoom)** | `0.3469` (`0.4333`) | **+19.9%** | **+24.1%** | `0.8523` | `0.197` / **50.4%** | `0.211` / **41.5%** | **2,098 FPS** (`0.48 ms`) | **`199.2 ms`** | **+2.8%** |
| **CUA Skydive (Mind2Web+AC)** | `0.3790` (`0.4262`) | **+11.1%** | **+18.1%** | `0.8090` | `0.151` / **80.3%** | `0.152` / **78.0%** | **2,097 FPS** (`0.48 ms`) | `398.3 ms` | **+17.5%** |

## Anti-Collapse Ablation (`v0.1` Naive vs `v0.2` 4-Pillar Anti-Collapse)

| Metric | `v0.1` Naive AdaLN + Coupled IDM | `v0.2` 4-Pillar Anti-Collapse (Ours) |
| :--- | :---: | :---: |
| Training Stability (900 steps, BF16) | Diverged to `NaN` at Step 475 | **Zero NaN, smooth convergence** |
| Robotics Val IDM Loss | `0.0885` (before NaN) | **`0.0432`** (-51%) |
| Gaming Val IDM Loss | `1.4588` (before NaN) | **`0.8861`** (-39%) |
| CUA Val IDM Loss | `2.0176` (before NaN) | **`1.1501`** (-43%) |
| Gaming 3-Step Rollout Gain | `+20.85%` | **`+24.18%`** |
| Robotics 3-Step Rollout Gain | `+7.85%` | **`+14.40%`** |
| Counterfactual Action Margin Loss | Not enforced | **`0.0033`** (action-sensitive) |

## Reproducing All Results on 4× GPUs

```bash
OMP_NUM_THREADS=4 torchrun --nproc_per_node=4 scripts/prepare_tri_domain_data.py --output-dir ./data_cache
OMP_NUM_THREADS=4 torchrun --nproc_per_node=4 scripts/train_ddp.py --config configs/h200_4gpu.yaml --max-steps 900
python benchmarks/eval_tri_domain.py --checkpoint ./outputs/latentdive_tri_domain_h200/best.pt --history-json ./outputs/latentdive_tri_domain_h200/train_history.json
PYTHONPATH=. python scripts/generate_fancy_demo.py --checkpoint ./outputs/latentdive_tri_domain_h200/best.pt
```
