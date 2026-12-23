# `LatentBench-Robo`（`v2.0`）— 10 项 JEPA 定制 3D MuJoCo 具身操作子榜（全员 SFT 公平对比）

> [返回中文首页](../README_ZH.md) · [English Version](README.md) · [开放共建路线图](../docs/ROADMAP.md) · [v2.0 全员 SFT 原始 JSON（含 LeWAM / LeWM）](../benchmarks/v20_robo_v2_with_lewam_sft.json) · [v1.8 Lite 归档](../benchmarks/v18_robo_p0_community_suite.json)

**`LatentBench-Robo v2.0`** 是 **LatentLab** 专为 **JEPA 与具身世界动作模型（WAM）公平 SFT 对比**重设计的独立具身操作子榜。基于统一、免外部下载的 **`Robo-Std`** 接口（`128×128` 独立 `agentview + wrist` 双摄、`8D` 本体感知、`4D / 7D OSC_POSE / 8D 14-DoF 双臂`连续控制与语言指令），社区具身世界模型、JEPA 控制器、VLA 与 MBRL 方案无需适配浏览器（`CUA`）或 3D 迷宫（`Gaming`），也无需下载十余 GB 外部数据集，即可在 **10 项高区分度 3D MuJoCo 任务（`5 Simple + 5 Hard`）**上开箱评测，并支持 `< 2 分钟/任务` 的 `--quick` 快速验证模式。

<p align="center">
  <img src="../assets/fig_7_latentbench_robo_v2.png" alt="LatentBench-Robo v2.0 全员 SFT 统一对比（含 LeWAM 与 LeWM）" width="98%" />
</p>

---

## 一、为什么重设计 `Robo v2.0`？（专为 JEPA 定制，而非照搬原生 Robosuite）

原生仿真基准要么容易刷满，要么在纯像素低数据下集体落入 `0%` 死区，无法定位世界模型失败的真正机制。**`LatentBench-Robo v2.0`** 的每一项任务都在真实 MuJoCo 3D 物理上针对特定 **JEPA 核心机制或结构边界**做了定向改造，且全部内置 `100%` 通过率的脚本专家以保障极速可复现：

| # | 级别 | 任务名（`Robo-Std`） | 动作维 | 定向探测的 JEPA 核心机制 | JEPA 定制改造点 |
| :-: | :---: | :--- | :---: | :--- | :--- |
| 1 | `Simple` | **`PandaLift-Distractor-3D`** | `4D` | 防坍缩与视觉干扰方差劫持（`Ctrl-Var %`） | 画面边缘注入动态高熵纹理条 + 桌面红色干扰物块 |
| 2 | `Simple` | **`PandaWipe-HazardZone-3D`** | `4D` | 反事实安全规划（`OpenJev` 护栏） | 桌面随机移动猩红禁区（滞留 `≥ 5` 步即判定安全违规失败） |
| 3 | `Simple` | **`PandaBifurcate-Antonym-3D`** | `4D` | 零模板语言到 `Δz` 切空间对齐（`INTACT-Zero`） | 像素完全相同的起手帧，按 4 条反义指令分叉 + 未见改写指令 OOD |
| 4 | `Simple` | **`PandaReach-Occlusion-3D`** | `4D` | 周期性视觉遮挡下的潜空间想象（POMDP） | 周期注入连续 4 步双摄全黑窗，逼迫模型依赖潜空间记忆与本体推演 |
| 5 | `Simple` | **`PandaLift-CamShift-3D`** | `4D` | 机位外参与外观色偏不变性 | 每局随机相机外参抖动 + 动态 RGB 偏色变换 |
| 6 | **`Hard`** | **`PandaDoor-CausalLock-3D`** | `4D` | 非单调因果瓶颈 + 不可逆卡锁安全 | 必须先下压门把手 `≥ 1.05 rad` 解锁才能拉门，强拽触发永久卡死 |
| 7 | **`Hard`** | **`PandaStack-Subgoal2Stage-3D`** | `4D` | 两阶段长程任务记忆 vs 无记忆策略 | 双物块抓取 → 抬起 → 搬运 → 堆叠，附结构化子目标进度评分 |
| 8 | **`Hard`** | **`PandaSE3-Perturb-3D`** | **`7D`** | `7-DoF OSC_POSE` SE(3) 偏航对齐 + 抗扰恢复 | 全 6-DoF 末端位姿 + 夹爪控制，并在局中注入意外横向冲击扰动 |
| 9 | **`Hard`** | **`PandaPickPlace-Clutter-3D`** | `4D` | 杂物多格跨隔板分拣 | 在杂物环境中抓取面包越过木隔板精准落入目标格 + 腕部特写 |
| 10 | **`Hard`** | **`PandaBimanual-SyncLift-3D`** | **`8D`** | **`14-DoF` 双臂同步协同抓举** | 双 7-DoF Franka Panda（`TwoArmLift`）同时抓取重锅双耳并水平抬升 |

- **统一 `Robo-Std` 协议（全员同预算 SFT 公平对比）**：
  - **观测输入**：`128×128` 独立 `agentview + wrist` 双摄 + `8D` 本体感知 + `CLIP-B/32` 文本嵌入。
  - **锁定 SFT 预算**：每任务 `2,400` 步自生成离线轨迹（`78%` 内置脚本专家［10/10 项任务均验证 `100%` SR］+ `22%` 噪声纠偏探索），统一 `540` 步更新，`K=4` 动作分块每步滚动执行 `2` 步。
  - **3-Seed 全量评测**：`3` 组独立种子（`42, 123, 2026`），每种子每任务评测 `12` 局 Clean + `8` 局 OOD/未见改写（单模型共 `600` 局实时 3D 物理闭环）。
  - **主排序指标**：**`SR Acc (%) = 0.45 × Simple-5T SR + 0.55 × Hard-5T SR`**，与 `OOD / 未见 %`、单步延迟（`ms`）及综合工程分（*Comp.*）严格分离展示。

---

## 二、`LatentBench-Robo v2.0` 全员 SFT 统一主榜（10 任务 · 3 Seeds · `4× H200`）

> **统一单表 · 清晰三角色标注**：
> - **`Baseline`**：非 JEPA 参考基线（`Flow-Diffusion`，8 步 Rectified-Flow SFT）。
> - **`社区 Specialist`**：开源社区具身专才世界模型 / JEPA / WAM，均在相同离线预算下进行 **Task SFT** 公平对比（`LeWAM`、`DINO-WM`、`LeWM`、`TD-MPC2`、`INTACT-Zero`）。
> - **`Generalist *`**（标 **`*`**）：跨领域通才架构，统一共享于 `Robo / CUA / Gaming` 三大子域（`LatentLab · HA-CALI + GRU *`，SFT）。
>
> 原始 3-Seed 账本：[`benchmarks/v20_robo_v2_with_lewam_sft.json`](../benchmarks/v20_robo_v2_with_lewam_sft.json)。

| 角色标注 | 方法（`*` = 跨领域通才 Generalist） | 训练范式 | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** | `OOD / 未见%` | 延迟 | *Comp.* | 来源与开源致谢 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`社区 Specialist`** | **LeWAM（`+Noise-Steer MPC`）** | `JEPA+Flow SFT` | 58.3% | 34.4% | **`45.2%`** | **`37.9%`** | `6.32 ms` | ***61.0*** | 4 模式双向 Transformer + SIGReg + 噪声空间转向 MPC（[MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) · [arXiv:2610.12818](https://arxiv.org/abs/2610.12818)） |
| **`Baseline`** | **Baseline · Flow-Diffusion** | `Rectified-Flow SFT` | 52.8% | **36.7%** | **`43.9%`** | 33.3% | `2.92 ms` | *60.9* | 非 JEPA 8 步动作分块参考基线（[LatentLab](https://github.com/WayneJin0918/LatentLab)） |
| **`社区 Specialist`** | **LeWAM（`Flow-JEPA` 直出）** | `JEPA+Flow SFT` | 60.6% | 28.3% | **`42.8%`** | 32.1% | `4.25 ms` | *59.6* | 端到端 4 模式 JEPA + Action Flow Matching（[MinghaoFu/lewam](https://github.com/MinghaoFu/lewam)） |
| **`社区 Specialist`** | **DINO-WM（冻结 `DINOv2` 双摄）** | `Frozen+SFT` | **67.2%** | 18.3% | **`40.3%`** | 33.3% | `6.91 ms` | *57.4* | 冻结 `dinov2-small` 双摄 + 8D 本体 SFT（[gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm)） |
| **`社区 Specialist`** | **LeWM（`SIGReg` 无 EMA）** | `Scratch JEPA+SFT` | 42.8% | 28.3% | **`34.8%`** | 32.5% *(93% 保持)* | **`2.00 ms`** | *57.9* | 无 EMA 两项 `L_pred + SIGReg` + SFT（[lucas-maes/le-wm](https://github.com/lucas-maes/le-wm)） |
| **`Generalist *`** | **LatentLab · HA-CALI + GRU `*`** | `Cross-Domain SFT` | 39.4% | 13.9% | **`25.4%`** | 24.6% *(97% 保持)* | `2.53 ms` | *52.3* | 因果 GRU + `HA-CALI` 跨领域通才 JEPA（[LatentLab](https://github.com/WayneJin0918/LatentLab)） |
| **`社区 Specialist`** | **TD-MPC2（`SimNorm` MPPI）** | `MBRL+SFT` | 31.1% | 0.6% | **`14.3%`** | 10.4% | `3.87 ms` | *42.0* | 从头 `SimNorm` + Symlog Q/Pi MPPI（[nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2)） |
| **`社区 Specialist`** | **INTACT-Zero（社区版 · 语言）** | `Scratch JEPA+SFT` | 11.7% | 0.0% | **`5.2%`** | 5.8% *(>100% 保持)* | `2.84 ms` | *40.0* | 社区非官方复现（[vanwayplus/open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)） |
| `社区 Specialist` | INTACT-Zero（社区版 · 视觉目标） | `Scratch JEPA+SFT` | 8.3% | 0.6% | `4.1%` | 3.3% | `2.28 ms` | *36.0* | 社区非官方复现（Oracle 目标帧 + SFT） |

### 10 项任务逐项闭环成功率拆解（Clean SR %，3-Seed 均值）

| 角色 | 方法 | `干扰抓` | `禁区擦` | `反义分叉` | `黑屏遮挡` | `机位色偏` | `因果锁` *(H)* | `双段堆叠` *(H)* | `7D扰动` *(H)* | `杂物分拣` *(H)* | `14D双臂` *(H)* |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Specialist` | **LeWAM（`+Noise-Steer MPC`）** | 61.1 | 75.0 | 88.9 | 13.9 | **52.8** | **83.3** | 16.7 | 25.0 | 33.3 | 13.9 |
| `Baseline` | Baseline · Flow-Diffusion | 50.0 | 58.3 | 88.9 | 36.1 | 30.6 | 41.7 | 25.0 | **69.4** | 19.4 | **27.8** |
| `Specialist` | **LeWAM（`Flow-JEPA`）** | 66.7 | **83.3** | 75.0 | 30.6 | 47.2 | 69.4 | 16.7 | 11.1 | 22.2 | 22.2 |
| `Specialist` | **DINO-WM（`DINOv2`）** | **69.4** | 58.3 | **100.0** | **66.7** | 41.7 | 41.7 | 0.0 | 38.9 | 2.8 | 8.3 |
| `Specialist` | **LeWM（`SIGReg + SFT`）** | 2.8 | 69.4 | **100.0** | 25.0 | 16.7 | 19.4 | **27.8** | 13.9 | **66.7** | 13.9 |
| `Generalist *` | **LatentLab · HA-CALI+GRU `*`** | 8.3 | 72.2 | 75.0 | 41.7 | 0.0 | 44.4 | 0.0 | 0.0 | 25.0 | 0.0 |
| `Specialist` | TD-MPC2（`SimNorm + SFT`） | 0.0 | 63.9 | 91.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 |
| `Specialist` | INTACT-Zero（语言切空间） | 0.0 | 8.3 | 50.0 *(未见 50%)* | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `Specialist` | INTACT-Zero（视觉目标） | 0.0 | 8.3 | 33.3 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 0.0 | 0.0 |

---

## 三、核心科学发现（全员 SFT 对比 + `LeWAM` 实测的决定性结论）

1. **`LeWAM (+Noise-Steer MPC)`（`MinghaoFu/lewam`）拿下全场总榜第一（`45.2%` SR、`37.9%` OOD），正面反超纯流扩散 Baseline（`43.9%` SR、`33.3%` OOD）**：
   - 将 **4 模式双向 JEPA Transformer**（前向、后向、逆动力学 + 策略）+ **`SIGReg`** 与 **Action Flow Matching** 端到端融合后，彻底补齐了传统确定性动作头 JEPA 的多模态短板；在 `干扰抓取`（`61.1–66.7%` vs `50.0%`）、`禁区擦拭`（**`83.3%`** vs `58.3%`）、`机位色偏`（**`52.8%`** vs `30.6%`）、`因果门锁`（**`83.3%`** vs `41.7%`，**暴涨 `+41.6%`！**）与 `杂物分拣`（`33.3%` vs `19.4%`）全部战胜 `Baseline · Flow-Diffusion`。
   - **测试时噪声空间转向 MPC（Diffusion-Steering MPC）实证有效**：用学到的前向→逆向动力学一致性在噪声空间筛选流匹配候选动作（仅增 `2.07 ms` 开销），将 `LeWAM` 的 **`Hard-5T` 从 `28.3% → 34.4%`（`+6.1%`）**、**`OOD/未见` 从 `32.1% → 37.9%`（`+5.8%`）**，证明 JEPA 世界模型在测试时的隐式一致性检验能带来真金白银的闭环收益。
2. **公平补齐 SFT 后，`LeWM`（`lucas-maes/le-wm`）从 `v1.8` 的 `0.0%` 飙升至 `34.8%`（且以 `2.00 ms / 500 Hz` 居全场最快）**：
   - 此前 `v1.8` 无策略 SFT 评测中 `LeWM` 因纯 L2-CEM 停在 `0.0%`；在 `Robo-Std` 上给予同等预算 SFT 后，无 EMA 的两项 `L_pred + SIGReg` 不仅成为全场最快方案，还一举夺得 **`双阶段堆叠` 第一（`27.8%` > Flow-Diff `25.0%`）** 与 **`杂物分拣` 第一（`66.7%`）**，并同步破冰 **`14-DoF` 双臂（`13.9%`）**，OOD 留存率高达 **`93%`**（`34.8% → 32.5%`）。
3. **冻结预训练 `DINO-WM` 稳坐单阶段视觉鲁棒之王（`Simple-5T 67.2%`）**：
   - 包揽 `干扰抓`（`69.4%`）、`反义分叉`（`100.0%`）与 `周期黑屏遮挡`（`66.7%`）三项第一，但在多阶段 `Hard-5T`（`18.3%`）落后于端到端联合训练的 `LeWAM`（`34.4%`）与 `LeWM-SFT`（`28.3%`）。
4. **跨领域通才 `LatentLab · HA-CALI + GRU *` 与社区版 `INTACT-Zero` 的独特生态位**：
   - `LatentLab · HA-CALI + GRU *` 以单一跨领域通才架构保持 **`97%` OOD 留存率**（`25.4% → 24.6%`）与 `2.53 ms` 延迟，在 `禁区擦拭 (72.2%)`、`黑屏遮挡 (41.7%)`、`因果门锁 (44.4%)` 与 `杂物分拣 (25.0%)` 均优于纯流扩散基线。
   - 社区版 `INTACT-Zero`（`vanwayplus/open_solved_jepa`）在 `PandaBifurcate-Antonym-3D` 未见反义改写上保持 **`50.0% → 50.0%` 零掉点**（对比 `Flow-Diffusion` 从 `88.9% → 25.0%`）。
5. **下一代具身 JEPA 的清晰融合配方**：将 **冻结 `DINOv2 / V-JEPA 2` 视觉表征**（`67.2%` Simple 抗干扰/黑屏）+ **`LeWAM` 4 模式 Flow-JEPA 与噪声空间转向 MPC**（`#1` 总分 `45.2%`、`#1` OOD `37.9%`）+ **因果 GRU 长程记忆**融合，有望在 `7-DoF SE(3)` 与 `14-DoF 双臂` 等 Hard 前沿上进一步拉开差距。

---

## 四、极速测试与一键复现（支持 `--quick`，零外部数据下载）

```bash
# 1. 快速验证单任务（--quick：< 2 分钟，1 seed，900 步数据）
python3 scripts/repro/run_v20_lewam_and_lewm_sft_addon.py \
  --mode worker --task panda_door_causal --gpu 0 --quick \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out /tmp/robo_v20_quick.json

# 2. 复现全量 10 任务 × 3 Seeds（v19 基础 6 模型 + v20 LeWAM & LeWM-SFT 合并）
python3 scripts/repro/run_v19_robo_v2_jepa_suite.py \
  --mode coordinator --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out benchmarks/v19_robo_v2_jepa_suite.json
python3 scripts/repro/run_v20_lewam_and_lewm_sft_addon.py \
  --mode coordinator --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --v19-json benchmarks/v19_robo_v2_jepa_suite.json \
  --out benchmarks/v20_robo_v2_with_lewam_sft.json

# 3. 重新生成风格对齐的 Figure 7
python3 scripts/figures/render_v19_robo_v2_chart.py
```

---

## 五、`v1.8` 历史归档（`Robo-Lite` · `64×64` 纯像素 · 5 项原生任务）

为保持与 `v1.4`–`v1.8` 的连续可比性，`64×64` 纯像素无本体感知的 `Robo-Lite` 分赛道实测完整归档于 [`benchmarks/v18_robo_p0_community_suite.json`](../benchmarks/v18_robo_p0_community_suite.json) 与图 6（[`assets/fig_6_latentbench_robo_p0.png`](../assets/fig_6_latentbench_robo_p0.png)）。

### 开放认领：`LatentBench-Robo` P1 社区 TODO
- [ ] **`SOLVER-ROBO-P1-1`**：`VLA-JEPA`（`ginwind/VLA-JEPA`）& `WorldVLA`（`Alibaba-DAMO-Academy/WorldVLA`）
- [ ] **`SOLVER-ROBO-P1-2`**：`LeRobot (ACT / Diffusion Policy)`（`huggingface/lerobot`）& `OpenPI (π0 / π0-FAST)`（`Physical-Intelligence/openpi`）
- [ ] **`SOLVER-ROBO-P1-3`**：`DreamZero`（`dreamzero0/dreamzero`）& `NWM`（`facebookresearch/nwm`）
- [ ] **`SOLVER-ROBO-P1-4`**：单权重 10 任务联合通才（用 `1` 套共享权重同时跑通全部 10 项 `Robo v2.0` 任务）
