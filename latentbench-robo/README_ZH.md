# `LatentBench-Robo` — 具身三维操作子榜

> [返回中文首页](../README_ZH.md) · [English](README.md) · [原始 3-Seed JSON](../benchmarks/v20_robo_v2_with_lewam_sft.json) · [v1 归档](archive/v1_robo_lite.md)

**`LatentBench-Robo`** 在统一的 **同预算 SFT 协议** 下，通过 **10 项专为 JEPA 设计的 3D MuJoCo 任务（`5 Simple + 5 Hard`）** 评估具身世界模型、JEPA 控制器与非 JEPA 基线。全套任务零外部数据下载、内置 `100%` 通过率脚本专家，并支持 `< 2 分钟` 的 `--quick` 快速验证。

<p align="center">
  <img src="../assets/fig_7_latentbench_robo_v2.png" alt="LatentBench-Robo 全员 SFT 统一排行榜" width="98%" />
</p>

---

## 一、统一主榜（3 Seeds · 全员同预算 SFT）

> **角色标注（按架构设计本身划分，而非按做过什么任务）**：**`Baseline`** = 非 JEPA 策略基线（`Flow-Diffusion`） · **`Generalist *`** = 领域无关的通用潜空间世界模型 / JEPA 架构，核心仅为通用动力学 `(o_t, a_t) → z_{t+1}`，不内建具身动作块流匹配或操作关键点偏置（`DINO-WM`、`LeWM`、`LatentLab`、`TD-MPC2`） · **`Specialist`** = 面向具身操作与控制专项设计的架构，将世界模型与连续动作块流匹配 + 噪声空间转向 MPC 深度耦合的具身世界动作模型（`LeWAM` WAM）、操作关键点/切空间 JEPA（`INTACT-Zero`），以及开放认领的社区 VLA（`OpenPI / VLA-JEPA / WorldVLA`）。
>
> **评测权重说明**：下表全部方法均在相同预算下进行 **逐任务 SFT（Per-Task SFT）**（每任务 `2,400` 步数据 × `3` 种子 `42, 123, 2026`，单模型共 `600` 局实时 3D 闭环）。主指标 **`SR Acc (%) = 0.45 × Simple (5T) + 0.55 × Hard (5T)`**。

| 角色标注 | 方法（`*` = 通用世界模型架构） | 骨干 / 范式 | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** | `OOD / 未见%` | 延迟 | 来源 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Specialist`** | **LeWAM（`+Noise-Steer MPC`）** | `具身 WAM (JEPA+Flow)` | 58.3% | 34.4% | **`45.2%`** | **`37.9%`** | `6.32 ms` | [MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) · [arXiv:2610.12818](https://arxiv.org/abs/2610.12818) |
| **`Baseline`** | **Flow-Diffusion（`8-Step`）** | `非 JEPA 流扩散` | 52.8% | **36.7%** | **`43.9%`** | 33.3% | `2.92 ms` | 流扩散动作分块基线 |
| **`Specialist`** | **LeWAM（`Flow-JEPA` 直出）** | `具身 WAM (JEPA+Flow)` | 60.6% | 28.3% | **`42.8%`** | 32.1% | `4.25 ms` | [MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) |
| **`Generalist *`** | **DINO-WM `*`（冻结 `DINOv2`）** | `冻结 DINOv2-S` | **67.2%** | 18.3% | **`40.3%`** | 33.3% | `6.91 ms` | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) |
| **`Generalist *`** | **LeWM `*`（`SIGReg` 无 EMA）** | `从头 JEPA` | 42.8% | 28.3% | **`34.8%`** | 32.5% | **`2.00 ms`** | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) |
| **`Generalist *`** | **LatentLab · HA-CALI + GRU `*`** | `从头 JEPA` | 39.4% | 13.9% | **`25.4%`** | 24.6% | `2.53 ms` | 跨领域 JEPA（[LatentLab](https://github.com/WayneJin0918/LatentLab)） |
| **`Generalist *`** | **TD-MPC2 `*`（`SimNorm` MPPI）** | `从头 MBRL` | 31.1% | 0.6% | **`14.3%`** | 10.4% | `3.87 ms` | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) |
| **`Specialist`** | **INTACT-Zero（社区版 · 语言）** | `具身关键点 JEPA` | 11.7% | 0.0% | **`5.2%`** | 5.8% | `2.84 ms` | 社区复现（[open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)） |
| `Specialist` | INTACT-Zero（社区版 · 视觉目标） | `具身关键点 JEPA` | 8.3% | 0.6% | `4.1%` | 3.3% | `2.28 ms` | 社区复现（Oracle 目标帧） |

<details>
<summary><b>展开 10 项任务逐项闭环成功率（Clean SR %，3-Seed 均值）</b></summary>

| 角色 | 方法 | `干扰抓` | `禁区擦` | `反义分叉` | `黑屏遮挡` | `机位色偏` | `因果锁` *(H)* | `双段堆叠` *(H)* | `7D扰动` *(H)* | `杂物分拣` *(H)* | `14D双臂` *(H)* |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Specialist` | **LeWAM（`+Noise-Steer MPC`）** | 61.1 | 75.0 | 88.9 | 13.9 | **52.8** | **83.3** | 16.7 | 25.0 | 33.3 | 13.9 |
| `Baseline` | Flow-Diffusion（`8-Step`） | 50.0 | 58.3 | 88.9 | 36.1 | 30.6 | 41.7 | 25.0 | **69.4** | 19.4 | **27.8** |
| `Specialist` | **LeWAM（`Flow-JEPA`）** | 66.7 | **83.3** | 75.0 | 30.6 | 47.2 | 69.4 | 16.7 | 11.1 | 22.2 | 22.2 |
| `Generalist *` | **DINO-WM `*`（`DINOv2`）** | **69.4** | 58.3 | **100.0** | **66.7** | 41.7 | 41.7 | 0.0 | 38.9 | 2.8 | 8.3 |
| `Generalist *` | **LeWM `*`（`SIGReg` 无 EMA）** | 2.8 | 69.4 | **100.0** | 25.0 | 16.7 | 19.4 | **27.8** | 13.9 | **66.7** | 13.9 |
| `Generalist *` | **LatentLab · HA-CALI+GRU `*`** | 8.3 | 72.2 | 75.0 | 41.7 | 0.0 | 44.4 | 0.0 | 0.0 | 25.0 | 0.0 |
| `Generalist *` | TD-MPC2 `*`（`SimNorm`） | 0.0 | 63.9 | 91.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 |
| `Specialist` | INTACT-Zero（语言切空间） | 0.0 | 8.3 | 50.0 *(未见 50%)* | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `Specialist` | INTACT-Zero（视觉目标） | 0.0 | 8.3 | 33.3 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 0.0 | 0.0 |

</details>

---

## 二、核心结论

- **`LeWAM (+Noise-Steer MPC)` 夺得总榜与 OOD 双第一（`45.2%` SR、`37.9%` OOD）**：4 模式双向 JEPA Transformer + `SIGReg` + Action Flow Matching 正面超越纯流扩散基线（`43.9%` / `33.3%`），在 `因果门锁` 达到 **`83.3%`**（超基线 `+41.6%`）、`机位色偏` 达到 **`52.8%`**；测试时噪声空间转向 MPC 为 `LeWAM` 额外带来 `Hard +6.1%` 与 `OOD +5.8%`。
- **`DINO-WM` 稳居单阶段视觉鲁棒第一（`Simple-5T 67.2%`）**：包揽 `干扰抓 (69.4%)`、`反义分叉 (100%)` 与 `周期黑屏 (66.7%)`，但在多阶段 `Hard-5T`（`18.3%`）落后于端到端 JEPA+Flow。
- **`LeWM`（`SIGReg` 无 EMA + SFT）速度最快（`2.00 ms / 500 Hz`）并拿下 `堆叠`（`27.8%`）与 `杂物分拣`（`66.7%`）双第一**：同预算 SFT 下达到 `34.8%` SR 与 `93%` OOD 保持率。
- **跨领域通才 `LatentLab · HA-CALI + GRU *` 与 `INTACT-Zero`**：`HA-CALI + GRU *` 以 `2.53 ms` 保持 `97%` OOD 留存（`25.4% → 24.6%`），在 `禁区 / 黑屏 / 因果锁 / 杂物分拣` 均优于流扩散基线；`INTACT-Zero` 在未见反义改写上实现 `50% → 50%` 零掉点。

---

## 三、任务设计与评测协议（`Robo-Std`）

<p align="center">
  <img src="../assets/demo_robo_simple_5t.gif" alt="LatentBench-Robo Simple-5T 实机 MuJoCo 演示" width="98%" /><br />
  <img src="../assets/demo_robo_hard_5t.gif" alt="LatentBench-Robo Hard-5T 实机 MuJoCo 演示" width="98%" /><br />
  <sub><i>3D MuJoCo 实机闭环演示（主视角 + 右下角腕部画中画）：上排为 5 项 Simple 任务（蓝标），下排为 5 项 Hard 任务（陶土标）。</i></sub>
</p>

- **统一观测与动作**：`128×128` 独立 `agentview + wrist` 双摄 + `8D` 本体 + `CLIP-B/32` 指令嵌入 + `4D / 7D OSC_POSE / 8D 14-DoF 双臂` 动作块（`K=4`，每 `2` 步重规划）。
- **锁定 SFT 预算**：每任务 `2,400` 步离线轨迹（`78%` 内置脚本专家 + `22%` 噪声纠偏）、`540` 步更新、`3` 独立种子（`42, 123, 2026`）。

| 级别 | 任务名 | 动作维 | 探测的 JEPA 核心机制 |
| :---: | :--- | :---: | :--- |
| `Simple` | `PandaLift-Distractor-3D` | `4D` | 动态视觉干扰条 + 红色干扰块（防坍缩 / 抗方差劫持） |
| `Simple` | `PandaWipe-HazardZone-3D` | `4D` | 桌面随机猩红禁区（反事实安全规划） |
| `Simple` | `PandaBifurcate-Antonym-3D` | `4D` | 同帧起手 4 路反义指令分叉 + 未见改写 OOD |
| `Simple` | `PandaReach-Occlusion-3D` | `4D` | 周期 4 步双摄全黑窗（POMDP 潜空间想象） |
| `Simple` | `PandaLift-CamShift-3D` | `4D` | 相机外参抖动 + 动态色偏不变性 |
| **`Hard`** | `PandaDoor-CausalLock-3D` | `4D` | 非单调弹簧锁扣（`≥ 1.05 rad`）+ 不可逆卡锁 |
| **`Hard`** | `PandaStack-Subgoal2Stage-3D` | `4D` | 两阶段抓取 → 搬运 → 堆叠任务记忆 |
| **`Hard`** | `PandaSE3-Perturb-3D` | **`7D`** | `7-DoF OSC_POSE` 偏航对齐 + 局中横向冲击恢复 |
| **`Hard`** | `PandaPickPlace-Clutter-3D` | `4D` | 杂物多格跨隔板精准分拣 |
| **`Hard`** | `PandaBimanual-SyncLift-3D` | **`8D`** | `14-DoF` 双臂同步协同抓举重锅 |

---

## 四、快速测试与开放共建

```bash
# 快速单任务验证（--quick：< 2 分钟，1 seed，900 步，零外部下载）
python3 scripts/repro/run_v20_lewam_and_lewm_sft_addon.py \
  --mode worker --task panda_door_causal --gpu 0 --quick \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" --out /tmp/robo_quick.json

# 全量 10 任务 3-Seed 复现 + 渲染图 7
python3 scripts/repro/run_v19_robo_v2_jepa_suite.py --mode coordinator --mj-python "$LATENTBENCH_MUJOCO_PYTHON" --out benchmarks/v19_robo_v2_jepa_suite.json
python3 scripts/repro/run_v20_lewam_and_lewm_sft_addon.py --mode coordinator --mj-python "$LATENTBENCH_MUJOCO_PYTHON" --out benchmarks/v20_robo_v2_with_lewam_sft.json
python3 scripts/figures/render_v19_robo_v2_chart.py
```

**开放社区认领**：`VLA-JEPA` · `WorldVLA` · `LeRobot (ACT / Diffusion)` · `OpenPI (π0)` · `DreamZero` · `NWM` · 单权重 10 任务联合通才。
