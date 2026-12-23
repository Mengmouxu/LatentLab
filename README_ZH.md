<div align="center">

<img src="assets/logo_latentlab.png" alt="LatentLab" width="360" />

<h3>Why JEPA, What JEPA：开源可复现的 JEPA 评测基准与工具箱</h3>

<p>
  <a href="https://pypi.org/project/latent-lab-native/"><img src="https://img.shields.io/pypi/v/latent-lab-native?style=flat-square&color=1F9D55&logo=pypi&logoColor=white" alt="PyPI" /></a>
  <a href="https://waynejin0918.github.io/LatentLab/?lang=zh"><img src="https://img.shields.io/badge/Blog%20%26%20Demo-在线预览-1A73E8?style=flat-square&logo=googlechrome&logoColor=white" alt="Blog & Demo" /></a>
  <a href="docs/RESULTS.md"><img src="https://img.shields.io/badge/实验记录-21%20Runs%20×%203%20Seeds-1F9D55?style=flat-square" alt="Results" /></a>
  <a href="docs/ROADMAP.md"><img src="https://img.shields.io/badge/Roadmap-开放%20TODO-C96442?style=flat-square" alt="Roadmap" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-202124?style=flat-square" alt="License" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Docs-English-1A73E8?style=flat-square" alt="English" /></a>
</p>

<p>
  <a href="#最新动态-news">最新动态</a> ·
  <a href="#latentbench-robo-p0-社区排行榜">Robo P0 榜</a> ·
  <a href="#核心发现">核心发现</a> ·
  <a href="#防坍缩方案消融">防坍缩消融</a> ·
  <a href="#扩展基建与开放-todo">扩展基建与 MoE</a> ·
  <a href="#快速上手">快速上手</a> ·
  <a href="examples/README.md">单文件示例</a>
</p>

<br />

<img src="assets/latentlab_10s_hero.gif" alt="LatentLab 10s Hero Demo" width="92%" />

<sub><i>单场景 3D POMDP 反事实规划 → 64×64 并行真实 Sim-Hard / Sim-Simple 世界（3D MuJoCo Panda、无头 Chromium、Sokoban、ARC-AGI）→ LatentLab。</i></sub>

</div>

<br />

## 最新动态 (News)

<div style="max-height: 210px; overflow-y: auto; border: 1px solid #d0d7de; border-radius: 8px; padding: 12px 16px;">

- **`[2026-12-24 · v1.7b / v1.6b]`** **回应社区代码与公平性审查（[Issue #1](https://github.com/WayneJin0918/LatentLab/issues/1)）**：将 [`rl_infra.py`](latentlab/infra/rl_infra.py) 升级为精确闭式对角高斯 KL + `tanh`-Squashed Normal `log_prob`，补齐 3-Seed `KL-Only` vs `Pessimism-Only` vs `KL + Pessimism` 消融（[`v17b`](benchmarks/v17b_rl_infra_fixed_kl_and_ablation.json)，`42.9 万步/秒`、全种子 `0.0%` 陷阱、真实回报 `+29.3%`）；在 15 方法表新增 `Readout Grad → Enc` 列并补跑 3-Seed 2×2 `EMA × HA-CALI × Readout` 归因消融（[`v16b`](benchmarks/v16b_hacali_readout_grad_attribution_ablation.json)）。
- **`[2026-12-23 · v1.8]`** **拆分 `Robo / CUA / Gaming` 三大垂直子榜，单列 [`latentbench-robo/`](latentbench-robo/README_ZH.md) 首发 `LatentBench-Robo` P0 社区排行榜！**
  - 正式支持并完成 **社区开源复现版 `INTACT-Zero`**（基于 [vanwayplus/open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) + [zju3dv/SADL](https://github.com/zju3dv/SADL) / [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) 适配）的 `4× H200` 3-Seed 真实闭环评测：单步仅 **`1.31 ms`（`763 Hz`，全场最快）** 免搜索直出动作，`PandaLift-3D` 达 **`11.9%`**（峰值 `28.6%`），零模板 `CLIP` 切空间对齐 `5-way` 未见改写检索 **`R@1 = 80.0%`**（`CKA = 0.860`）。
  - 同步上线全部 5 组 Robo P0 社区模型真实 3-Seed 分数：**`DINO-WM`**（`PandaWipe-3D 40.5%`、`PandaDoor-3D 57.1%`、`PandaPickPlace-3D 9.5%`）、**`V-JEPA 2-AC`**（`facebook/vjepa2-vitg-fpc64-384`，全场最高 OOD 3D 接地 `R² 17.2%`，攻破 `DINO-WM` 抓取 `0%` 墙）、**`LeWM`** 与 **`TD-MPC2`**（独立文档：[`latentbench-robo/`](latentbench-robo/README_ZH.md) · 原始数据：[`v18_robo_p0_community_suite.json`](benchmarks/v18_robo_p0_community_suite.json)）。
  - 命令行支持按子榜查看 `latentbench --leaderboard --track robo|cua|gaming|all`，并将 `CUA`（`GUI-JEPA`、`WebDreamer`、`UI-TARS`）与 `Gaming`（`DreamerV3`、`STORM`、`DIAMOND`）的社区 P0 接入开放至 [`docs/ROADMAP.md`](docs/ROADMAP.md) TODO。
- **`[2026-12-21 · v1.7]`** 开源可运行的 PyTorch **预训练 / 潜空间 GRPO RL / 稀疏 MoE-JEPA 与 `1.1B–3.8B` 扩展基建**（[`latentlab/infra/`](latentlab/infra/)，`3.39×` 块剪枝提速、`87.2 万步/秒` 想象吞吐、`AuxFreeTopKRouter`）。
- **`[2026-12-21 · v1.6]`** 发布 **15 组开源防坍缩方案消融（Anti-Collapse Zoo）**（[`anti_collapse_zoo.py`](latentlab/models/anti_collapse_zoo.py)，致谢 24 个官方开源仓库，3 Seeds），揭示背景方差劫持（`Ctrl-Var %`）与假高秩（Fake-`eRank`）。
- **`[2026-12-21 · v1.5]`** 补充 **Few-Step Reflow DiT**（2 步提速 `7.9×`，但多步 MPC 仍慢 `44.4×`）与 **`Qwen3.5-2B + JEV 规划头`**（综合分 `43.4 → 63.9`，提速 `9.8×`）。

<details>
<summary><i>展开查看更早版本动态（v0.7 – v1.4）</i></summary>

- **`[2026-12-20 · v1.4]`** 发布三级环境体系（`Toy` 训练探针 / `Simple` 标准测试集 / `Hard` 社区前沿），接入真实 3D MuJoCo 7-DoF Franka Panda、无头 Chromium DOM 与 3D POMDP 地牢。
- **`[2026-12-20 · v1.2]`** 发布 `BatchedFleetJEPAPlanner`：`512` 并发世界单步 `53.8 ms`（比 `1B DiT` MPC 快 `401×`）。
- **`[2026-12-19 · v0.7–v1.1]`** 发布 `HA-CALI`、`OpenJevConstraintJudge`、`DualStreamSpatialKeypointJEPA`、`Discrete Jump-Gate` 与 `<3 ms` `CUDAGraphSpatialCEMPlanner`。

</details>
</div>

<br />

## 项目概览

**LatentLab** 围绕两个核心命题，提供中小预算下可复现的公平基线与开放扩展蓝图（尚未大规模化，作为社区共建的起点）；现按领域拆分为 **`LatentBench-Robo` / `LatentBench-CUA` / `LatentBench-Gaming` 三大垂直子榜** 与 **跨领域通用总榜（Generalist Track）**，方便社区垂直领域世界模型一键接入：

- **Why JEPA？** 对比 `1B DiT`（含少步蒸馏）、`Qwen3.5-2B` 与传统控制/RL，潜空间多步反事实推演的真实生态位是什么？它如何与 VLM 互补？
- **What JEPA？** 在闭环控制中如何防止常数坍缩与背景方差劫持？类 LLM 三阶段训练（`Pretrain → SFT → RL`）、免搜索 `INTACT-Zero`、预训练底座（`DINO-WM` / `V-JEPA 2-AC`）、并行推理与稀疏 MoE 有哪些有效机制？

### 三大垂直子榜与社区共建分工

| 垂直子榜 | 当前状态 | 覆盖 `Simple` + `Hard` 核心任务 | 社区方案接入状态 |
| :--- | :---: | :--- | :--- |
| **`LatentBench-Robo`** | **P0 已上线 (`v1.8`)** | `PandaLift-3D`, `PandaWipe-3D`, `PandaDoor-3D`, `PandaStack-3D`, `PandaPickPlace-3D` + 3D `SE(3)` `R²` | **P0 已出分**：社区版 `INTACT-Zero`、`DINO-WM`、`V-JEPA 2-AC`、`LeWM`、`TD-MPC2` · **P1 开放 TODO**：`VLA-JEPA`、`WorldVLA`、`LeRobot/OpenPI`、`DreamZero` |
| **`LatentBench-CUA`** | **P0 开放 TODO** | `ChromiumDeploy-Sim`, `ChromiumFilter-Sim`, `ChromiumIncidentConsole-Hard` + 自然语言安全护栏 | **P0 开放 TODO**：`GUI-JEPA`、`WebDreamer`、`UI-TARS / OS-Atlas` · **P1**：`WMA-Agents`、`MobileDreamer` |
| **`LatentBench-Gaming`** | **P0 开放 TODO** | `VoxelArena3D-Sim`, `Sokoban-2Box`, `DungeonKeyLava3D-Hard`, `Sokoban-3Box` + `ARC-Depth5` | **P0 开放 TODO**：`DreamerV3`、`STORM`、`DIAMOND` · **P1**：`IRIS`、`iVideoGPT`、`JEPA-Anything` |

支持命令行按子榜查看：`latentbench --leaderboard --track robo | cua | gaming | all`（单领域社区 PR 可调用 `register_domain_solver` 直接上榜）。

---

## `LatentBench-Robo` P0 社区排行榜

> 独立子榜目录与完整实验剖析：**[`latentbench-robo/README_ZH.md`](latentbench-robo/README_ZH.md)**（[English](latentbench-robo/README.md)）

<p align="center">
  <img src="assets/fig_6_latentbench_robo_p0.png" alt="LatentBench-Robo P0 社区世界模型与 INTACT-Zero 柱状对比图" width="96%" />
</p>

在同等 `2.6k` 帧离线 3D MuJoCo 预算 × `3` 随机种子（`42, 123, 2026`）下，完成 5 项真实 7-DoF Franka Panda 闭环评测（原始数据：[`v18_robo_p0_community_suite.json`](benchmarks/v18_robo_p0_community_suite.json)，模型实现：[`intact_zero.py`](latentlab/models/intact_zero.py) · [`robo_community.py`](latentlab/models/robo_community.py)）：

- **社区开源版 `INTACT-Zero`** *（第三方非官方社区复现版，适配自 [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa) + [`zju3dv/SADL`](https://github.com/zju3dv/SADL) / [`INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA)）*：以 **`1.31 ms/步`（`763 Hz`，`Speed = 89.5`）** 拿下全场极限免搜索推理速度，`PandaLift-3D` 达到 **`11.9% ± 12.1%`**（单种子峰值 `28.6%`），综合分 **`30.4`** 超过离线像素 IQL（`29.3`），且在真实 `CLIP` 零模板语言切空间探针上达到 **`val_cos = 0.751 / val_cka = 0.860 / 5-way 未见改写 R@1 = 80.0%`**；同时也诚实验证了其无记忆单帧框架在多阶段门锁与堆叠任务（`PandaDoor/Stack/PickPlace = 0.0%`）上的结构边界。
- **`DINO-WM`（冻结 `DINOv2-S/14`）**：P0 社区榜第一（**`Overall = 36.6`**），一举刷新 **`PandaWipe-3D`（`40.5%`）**、**`PandaStack-3D`（`2.4%`）** 与 **`PandaPickPlace-3D`（`9.5%`）** 最高纪录并拿下 `PandaDoor-3D` **`57.1%`**，但在精细夹爪抓取 `PandaLift-3D` 上仍为 `0.0%`。
- **`V-JEPA 2-AC`（冻结 `ViT-g`）**：打破 `DINO-WM` 的 3D 抓取零分墙（`PandaLift-3D 7.1%`、`PandaWipe-3D 4.8%`），并取得全部 JEPA/MBRL 模型中最高的 **OOD 三维物理接地 `R²`（`17.2%`）**，主要受限于 `ViT-g` 单步 `127.0 ms` 延迟与 `6×6` 粗粒度空间池化。

| 方法（`LatentBench-Robo`） | Lift | Wipe | Door *(Hard)* | Stack *(Hard)* | Pick *(Hard)* | 单步延迟 | Speed | OOD `R²` | **Overall** | 来源与开源仓库致谢 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LatentLab · Full Modular + OpenJev** | 50.0 | 14.3 | **78.6** | 0.0 | 2.4 | `2.90 ms` | 80.9 | 12.0 | **48.4** | 从头训练 (`EMA+SIGReg+HA-CALI+OpenJev`) |
| LatentLab · HA-CALI H-JEPA (SFT) | **59.5** | 16.7 | 73.8 | 0.0 | 0.0 | `14.5 ms` | 63.4 | 12.0 | 45.1 | 从头训练 (`EMA+SIGReg+HA-CALI+CEM`) |
| PassLine · Flow-Diffusion (DiT) | 28.6 | 26.2 | 54.8 | 0.0 | 0.0 | `66.2 ms` | 47.0 | **46.0** | 40.0 | 从头训练流扩散动作分块 |
| **DINO-WM (冻结 `DINOv2-S/14`)** | 0.0 | **40.5** | 57.1 | **2.4** | **9.5** | `42.5 ms` | 51.8 | 14.5 | **36.6** | 冻结 `DINOv2` ([dino_wm](https://github.com/gaoyuezhou/dino_wm)) |
| PassLine · Classical Visual Servo | 0.0 | 9.5 | 0.0 | 0.0 | 0.0 | `2.20 ms` | 83.9 | 18.0 | 30.8 | 零训练视觉伺服 |
| **INTACT-Zero (社区开源版 · Direct)** | 11.9 | 0.0 | 0.0 | 0.0 | 0.0 | **`1.31 ms`** | **89.5** | 5.7 | **30.4** | 社区非官方复现 ([open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)) |
| PassLine · Pixel RL (Offline IQL) | 0.0 | 4.8 | 7.1 | 0.0 | 0.0 | `1.90 ms` | 85.5 | 24.0 | 29.3 | 从头离线像素 IQL |
| INTACT-Zero (+Local CEM & OpenJev) | 0.0 | 2.4 | 0.0 | 0.0 | 0.0 | `4.17 ms` | 77.0 | 5.7 | 25.5 | 社区版 INTACT-Zero + 局部 CEM |
| TD-MPC2 (`SimNorm` + Q/Pi MPPI) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `9.09 ms` | 68.5 | 4.4 | 23.4 | 从头离线 ([tdmpc2](https://github.com/nicklashansen/tdmpc2)) |
| LeWorldModel (`LeWM · SIGReg`) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `27.0 ms` | 56.7 | 6.3 | 21.3 | 从头无 EMA ([le-wm](https://github.com/lucas-maes/le-wm)) |
| **V-JEPA 2-AC (冻结 `ViT-g`)** | 7.1 | 4.8 | 0.0 | 0.0 | 0.0 | `127.0 ms` | 39.9 | **17.2** | 21.2 | 冻结 `V-JEPA 2` ([vjepa2](https://github.com/facebookresearch/vjepa2) · [jepa-wms](https://github.com/facebookresearch/jepa-wms)) |

<br />

### 三级环境设计

| 层级 | 职能定位 | 用途与代表场景 |
| :--- | :--- | :--- |
| **Toy** | `训练探针` | 嵌入训练循环的 `<5s` 监测探针（[`run_toy_training_probe`](latentbench/scoreboard.py)，不计入测试分），排查常数坍缩、假高秩与背景方差劫持。 |
| **Simple** | `标准测试` | 单阶段仿真闭环测试集（3D Panda 抓取/擦拭、无头 Chromium DOM、三维地牢、少样本规则），用于跨流派通过线评估。 |
| **Hard** | `社区前沿` | 多阶段 3D 门锁/堆叠、三阶段网页弹窗流、三维 POMDP 迷宫与 Depth-5 OOD 搜索，面向社区联合探索上限。 |

---

## 核心发现

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="Why JEPA: 跨范式基线、少步 DiT 与 Qwen + JEV" width="96%" />
</p>

1. **极速多步规划 vs. 少步 DiT** — `2-Step Reflow` 将直出扩散策略提速 `7.9×`（`49.6 → 51.5`），但多步世界模型推演（MPC）每推进一步仍需调用 `1B` 主干（`512` 世界即使 `1-Step` 仍需 `2.39 s`）；编译并行 JEPA 单步仅 **`53.8 ms`**（快 `44×–441×`），在死锁剪枝、3D POMDP 与三维门锁上优势显著。
2. **慢思考 VLM × 快推演 JEPA（`Qwen3.5-2B + JEV`）** — 将 `Qwen3.5-2B` 语义与目标解耦的 **`JEV` 潜空间规划头**结合，比自回归动作生成快 **`9.8×`**（`446 ms` vs `4.35 s`），综合分从 `43.4`（MLP 头 `53.2`）跃升至 **`63.9`**（`Sim-Hard` 达 **`30.6%`**）。
3. **想象 RL 需要策略先验锚定** — 纯无动作预训练（`39.2`）缺乏因果性；无约束想象 RL（`48.9`）3 步内就会钻世界模型误差漏洞；加入 SFT 策略 KL 锚定后恢复稳定（`67.3`，鲁棒分 `88.2`）。

| 方法 | Simple | Hard | Speed | Robust | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-2B | 28.2 | 18.0 | 34.6 | 62.4 | 43.4 |
| 1.03B DiT (2-Step Reflow) | 37.5 | 13.5 | 69.3 | 65.3 | 51.5 |
| **Qwen3.5-2B (+JEV Head)** | 46.5 | **30.6** | 56.6 | 77.3 | **63.9** |
| JEPA (SFT) | 46.7 | 30.5 | 80.2 | 86.7 | 70.9 |
| **JEPA (512× Parallel)** | **51.5** | 27.3 | **99.0** | **87.6** | **75.1** |

<details>
<summary><b>展开查看完整 13 组模型排行榜与补充分析图</b></summary>

<br />

| 方法 | Simple | Hard | Acc | Speed | Eff | Robust | **Overall** |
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
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="三阶段训练动态与并行延迟" width="96%" />
  <img src="assets/fig_3_is_world_model_thinking.png" alt="多步潜空间搜索收益与瓶颈" width="96%" />
  <img src="assets/fig_4_3tier_progression.png" alt="三级环境演进" width="88%" />
</p>

</details>

---

## 防坍缩方案消融

控制型世界模型不仅要防常数坍缩（`Std → 0`），更要防**背景干扰物方差劫持**（正则器把 `90%+` 潜空间方差浪费在动态背景噪声上）。我们在统一预算下评测了 **15 组方案**（[`anti_collapse_zoo.py`](latentlab/models/anti_collapse_zoo.py)，3 Seeds）：无 EMA 中 **`SIGReg`** 最稳（`29.2%`），**冻结 `DINO-WM`** 擅长宏观导航（`59.4%`，但 3D 抓取 `0%`），而 **`EMA + SIGReg + HA-CALI`** 将可控方差比拉至 **`71.0%`**，3D 抓取达 **`45.8%`**。

<p align="center">
  <img src="assets/fig_5_anti_collapse_ablation.png" alt="15 组防坍缩消融与可控方差" width="96%" />
</p>

<details>
<summary><b>展开查看完整 15 组防坍缩消融表与 24 个开源仓库致谢</b></summary>

<br />

| 防坍缩方案 | 类别 | Readout Grad → Enc | Std | eRank | Ctrl-Var | Clean (%) | OOD (%) | 3D Grasp (%) | 官方开源仓库致谢 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Unregularized | 对照组 | Detached | 0.0002 | 48.8 *(假高秩)* | 0.0% | 3.1 ± 2.6 | 4.2 | 0.0 | — |
| SimSiam | 非对称/动量 | Detached | 0.7945 | 3.7 | 48.7% | 30.2 ± 17.0 | 15.6 | 0.0 | [simsiam](https://github.com/facebookresearch/simsiam) |
| EMA + Target LN | 非对称/动量 | Detached | 0.1333 | 24.8 | 54.5% | 17.7 ± 2.9 | 14.6 | 0.0 | [ijepa](https://github.com/facebookresearch/ijepa) · [vjepa2](https://github.com/facebookresearch/vjepa2) · [spr](https://github.com/mila-iqia/spr) |
| DINO Centering | 非对称/动量 | Detached | 0.2036 | 22.5 | 50.8% | 25.0 ± 9.2 | 14.6 | 0.0 | [dino](https://github.com/facebookresearch/dino) · [dinov2](https://github.com/facebookresearch/dinov2) |
| Barlow Twins | 协方差/白化 | Detached | 0.0392 | **147.8** | 32.7% | 12.5 ± 2.6 | 14.6 | 8.3 | [barlowtwins](https://github.com/facebookresearch/barlowtwins) |
| VICReg | 协方差/白化 | Detached | 0.9278 | 59.1 | 9.3% | 20.8 ± 2.9 | 17.7 | 8.3 | [vicreg](https://github.com/facebookresearch/vicreg) · [eb_jepa](https://github.com/facebookresearch/eb_jepa) · [vicregl](https://github.com/facebookresearch/vicregl) |
| W-MSE | 协方差/白化 | Detached | 0.2757 | 5.3 | 14.3% | 5.2 ± 3.9 | 4.2 | 4.2 | [self-supervised](https://github.com/htdt/self-supervised) · [solo-learn](https://github.com/vturrisi/solo-learn) |
| MMCR | 协方差/白化 | Detached | 0.1958 | 28.7 | 10.6% | 3.1 ± 4.4 | 4.2 | 0.0 | [mmcr](https://github.com/ThomasYerxa/mmcr) |
| Align &amp; Uniform | 分布/单纯形 | Detached | 0.2367 | 80.1 | 2.8% | 6.2 ± 8.8 | 11.5 | 0.0 | [align_uniform](https://github.com/ssnl/align_uniform) |
| SimNorm | 分布/单纯形 | Task-Grounded | 0.1764 | 32.1 | 52.0% | 18.8 ± 11.7 | 10.4 | 4.2 | [tdmpc2](https://github.com/nicklashansen/tdmpc2) · [simplicial-embeddings](https://github.com/lavoiems/simplicial-embeddings) |
| **SIGReg** | 分布/单纯形 | Detached | 0.9134 | 19.5 | 16.8% | 29.2 ± 6.4 | 19.8 | 4.2 | [lejepa](https://github.com/galilai-group/lejepa) · [le-wm](https://github.com/lucas-maes/le-wm) |
| SADL | 分布/单纯形 | Detached | 0.6133 | 35.3 | 19.8% | 20.8 ± 6.4 | 5.2 | 4.2 | [SADL](https://github.com/zju3dv/SADL) |
| DISReg + C-SWM | 动态/控制感知 | Detached | 0.7456 | 30.8 | 21.8% | 21.9 ± 0.0 | 9.4 | 0.0 | [motion-jepa](https://github.com/mkarmann/motion-jepa) · [c-swm](https://github.com/tkipf/c-swm) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) |
| **DINO-WM (Frozen)** | 动态/控制感知 | Frozen Enc | 0.4130 | 18.9 | 23.1% | **59.4 ± 8.8** | **36.5** | 0.0 | [dino_wm](https://github.com/gaoyuezhou/dino_wm) · [dinov2](https://github.com/facebookresearch/dinov2) |
| **EMA + SIGReg + HA-CALI** | 动态/控制感知 | Task-Grounded | **0.9495** | 10.2 | **71.0%** | **52.1 ± 1.5** | **32.3** | **45.8** | [vjepa2](https://github.com/facebookresearch/vjepa2) · [le-wm](https://github.com/lucas-maes/le-wm) · [dreamerv3](https://github.com/danijar/dreamerv3) |

**2×2 归因拆解消融（`EMA` × `HA-CALI` × `Readout Grad → Enc`，3 Seeds，[`v16b_hacali_readout_grad_attribution_ablation.json`](benchmarks/v16b_hacali_readout_grad_attribution_ablation.json)）：**

| 归因组 | EMA | HA-CALI | Readout Grad → Enc | Ctrl-Var | Clean (%) | OOD (%) | 3D Grasp (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SIGReg` (No EMA) | ✗ | ✗ | Detached | 27.8% | 20.8 ± 5.3 | 10.4 | 12.5 |
| `SIGReg` (No EMA) | ✗ | ✗ | Task-Grounded | 39.2% | 30.2 ± 21.7 | **29.2** | 0.0 |
| `EMA + SIGReg` | ✓ | ✗ | Detached | 67.6% | 31.3 ± 5.1 | 25.0 | 0.0 |
| `EMA + SIGReg` | ✓ | ✗ | Task-Grounded | **72.5%** | 40.6 ± 2.6 | 25.0 | **33.3** |
| `EMA + SIGReg + HA-CALI` | ✓ | ✓ | Detached | 70.3% | 34.4 ± 9.2 | 24.0 | 4.2 |
| **`EMA + SIGReg + HA-CALI`** | ✓ | ✓ | **Task-Grounded** | 66.0% | **44.8 ± 7.8** | 27.1 | 29.2 |

> 归因结论（回应 Issue #1）：`EMA`（`+10.5 pts` Clean、`+39.8 pts` Ctrl-Var）、非 detach 的 `Task-Grounded` 读出梯度（`+9.3–10.4 pts` Clean，打通 3D 抓取）与 `HA-CALI` 辅助子空间（同读出模式下 `+3.1–4.2 pts` Clean）各自贡献清晰可加。

</details>

---

## 扩展基建与开放 TODO

[`latentlab/infra/`](latentlab/infra/) 提供可直接运行的 PyTorch 参考模块，作为社区大规模化共建入口：

| 方向 | 参考模块 | 核心机制与开放 TODO |
| :--- | :--- | :--- |
| **Pretrain Infra** | [`pretrain_infra.py`](latentlab/infra/pretrain_infra.py) | 编码前块剪枝（`3.39×` ViT 提速）、副流异步 EMA、跨卡各向同性归约与 `FSQ` 无标视频桥接。**`TODO-PRE-1..2`**：`FlexAttention` 打包与开放视频流混训。 |
| **Latent RL Infra** | [`rl_infra.py`](latentlab/infra/rl_infra.py) | `2,048` GPU 并发世界 `42.9 万步/秒`（`tanh`-squashed Normal + 精确对角高斯 KL）：3-Seed 拆解表明 `KL-only` 仍触发 `99.9%` 陷阱、`Pessimism-only` 压至 `0.5%`（`KL=69.3`），**`KL + Pessimism`** 实现 **`0.0%` 陷阱**（`KL=6.2`，真实回报较 SFT `+29.3%`，[`v17b`](benchmarks/v17b_rl_infra_fixed_kl_and_ablation.json)）。**`TODO-RL-1..2`**：在线 Dyna 回流校准。 |
| **Sparse MoE-JEPA** | [`moe_jepa.py`](latentlab/infra/moe_jepa.py) | 共享平滑专家 + 无辅助损失动态偏置路由（`AuxFreeTopKRouter`，`JS/KL=0.167` 工况分化）。**`TODO-MOE-1`**：`Grouped-GEMM` 与专家并行 `EP`。 |
| **1.1B–3.8B 蓝图** | [`scale_todo.py`](latentlab/infra/scale_todo.py) | `Action-JEPA-1.1B-Dense` 与 `MoE-Action-JEPA-3.8B-A1.1B` 分布式 FSDP2 / EP 蓝图。**`TODO-SCALE-1`**：多机三阶段大规模训练。 |

---

## 快速上手

```bash
# 直接通过 PyPI 安装（包含 `latentlab`、`latentbench` 与 `latentbench` 命令行工具）
pip install latent-lab-native                  # 如需 3D MuJoCo 与无头 Chromium：pip install "latent-lab-native[sim]"

# 或从源码安装以运行全部示例与参与开发
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

latentbench --tiers --leaderboard              # 查看三级评测看板、三大子榜与插件接口
latentbench --leaderboard --track robo         # 查看 LatentBench-Robo P0 社区榜（含社区开源版 INTACT-Zero）
python examples/00_fleet512_parallel_anchor.py --quick
python examples/06_anti_collapse_zoo_playground.py
python examples/07_jepa_pretrain_rl_moe_infra_todo.py --dry-run
```

## 目录结构

```text
LatentLab/
├── index.html                  # 交互式研究 Blog 主页与 10s Hero Demo
├── latentbench-robo/           # 独立的 LatentBench-Robo P0 子榜文档与社区版 INTACT-Zero 剖析
├── latentlab/                  # 核心 JEPA 模型、15 组防坍缩消融、环境与扩展基建
├── latentbench/                # 三级评测 CLI、排行榜与插件注册 API
├── examples/                   # 8 个单文件可运行示例（00..07）
├── benchmarks/                 # 原始 JSON 实验日志（3 Seeds）
└── docs/                       # 完整实验报告（RESULTS.md）与开放路线图（ROADMAP.md）
```

## License

基于 [Apache-2.0](LICENSE) 协议开源。
