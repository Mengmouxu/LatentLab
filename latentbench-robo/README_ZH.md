# `LatentBench-Robo`（`v2.0`）— 10 项 JEPA 定制 3D MuJoCo 具身操作子榜

> [返回中文首页](../README_ZH.md) · [English Version](README.md) · [开放共建路线图](../docs/ROADMAP.md) · [v2.0 原始 3-Seed JSON](../benchmarks/v19_robo_v2_jepa_suite.json) · [v1.8 Lite 归档](../benchmarks/v18_robo_p0_community_suite.json)

**`LatentBench-Robo v2.0`** 是 **LatentLab** 专为 **JEPA 与具身世界模型**深度重设计的独立具身操作子榜。基于统一、免外部下载的 **`Robo-Std`** 评测接口（`128×128` 独立 `agentview + wrist` 双摄、`8D` 本体感知、`4D / 7D OSC_POSE / 8D 14-DoF 双臂`连续控制与语言指令），社区具身世界模型、JEPA 控制器、VLA 与 MBRL 方案无需适配浏览器（`CUA`）或 3D 迷宫（`Gaming`），也无需下载十余 GB 外部数据集，即可在 **10 项高区分度 3D MuJoCo 任务（`5 Simple + 5 Hard`）**上开箱评测，并支持 `< 2 分钟/任务` 的 `--quick` 快速验证模式。

<p align="center">
  <img src="../assets/fig_7_latentbench_robo_v2.png" alt="LatentBench-Robo v2.0 10 项 JEPA 定制 3D MuJoCo 闭环评测柱状图" width="98%" />
</p>

---

## 一、为什么重设计 `Robo v2.0`？（专为 JEPA 定制，而非照搬原生 Robosuite）

原生仿真基准要么过于简单容易刷满，要么在纯像素低数据下集体落入 `0%` 死区，无法定位世界模型失败的真正机制。**`LatentBench-Robo v2.0`** 的每一项任务都在真实 MuJoCo 3D 物理上针对特定 **JEPA 核心机制或结构边界**做了定向改造，且全部内置 `100%` 通过率的脚本专家以保障极速可复现：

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

- **统一 `Robo-Std` 协议（`v2.0`）**：
  - **观测输入**：`128×128` 独立 `agentview + wrist` 双摄 + `8D` 本体感知（单臂 `[eef_pos(3), axis_angle(3), gripper_qpos(2)]`，双臂 `[eef0(3), eef1(3), grip0, grip1]`）+ `CLIP-B/32` 文本嵌入。
  - **锁定预算**：每任务 `2,400` 步自生成离线轨迹（`78%` 内置脚本专家［10/10 项任务均验证 `100%` SR］+ `22%` 噪声纠偏探索），统一 `540` 步更新，`K=4` 动作分块每步滚动执行 `2` 步以保证高频闭环响应。
  - **3-Seed 全量评测**：`3` 组独立种子（`42, 123, 2026`），每种子每任务评测 `12` 局 Clean + `8` 局 OOD/未见改写（单模型横跨 10 任务共 `600` 局实时 3D 物理闭环）。
  - **主排序指标**：**`SR Acc (%) = 0.45 × Simple-5T SR + 0.55 × Hard-5T SR`**，与 OOD/未见指令成功率、单步延迟（`ms`）及综合工程分（*Comp.*）严格分离展示。

---

## 二、`LatentBench-Robo v2.0` 统一主榜（10 任务 · 3 Seeds · `4× H200`）

> **统一单表 · 用 `*` 清晰标出跨领域通才（Generalist）**：除最基础的非 JEPA 参考通过线（`PassLine · Flow-Diffusion`）外，标有 **`*`** 的方法为**跨领域通才架构（Cross-Domain Generalist）**，**未标星**的社区模型为**具身专才架构（Robo Specialist）**；全部模型在严格相同的 `2,400` 步 `128px` 双摄 + `8D` 本体数据 × `3` 种子下实测（[原始 JSON 账本](../benchmarks/v19_robo_v2_jepa_suite.json)）。

| 方法（`*` = 跨领域通才 Generalist） | 定位 | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** | `OOD / 未见%` | 延迟 | `Hz` | *Comp.* | 来源与开源致谢 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PassLine · Flow-Diffusion Policy** | `参考基线` | 52.8% | **36.7%** | **`43.9%`** | **33.3%** | `2.92 ms` | 342 | *60.9* | 8 步 Rectified-Flow 动作分块通过线（[LatentLab](https://github.com/WayneJin0918/LatentLab)） |
| **DINO-WM（冻结 `DINOv2` 双摄）** | `Specialist` | **67.2%** | 18.3% | **`40.3%`** | **33.3%** | `6.91 ms` | 145 | *57.4* | 冻结 `dinov2-small` 双摄 + 8D 本体（[dino_wm](https://github.com/gaoyuezhou/dino_wm)） |
| **LatentLab · HA-CALI + GRU JEPA `*`** | **`Generalist *`** | 39.4% | 13.9% | **`25.4%`** | 24.6% *(97% 保持)* | **`2.53 ms`** | **395** | *52.3* | 因果 GRU + `HA-CALI` 跨领域 JEPA（[LatentLab](https://github.com/WayneJin0918/LatentLab)） |
| **TD-MPC2（`SimNorm` + 本体 MPPI）** | `Specialist` | 31.1% | 0.6% | **`14.3%`** | 10.4% | `3.87 ms` | 258 | *42.0* | 从头 `SimNorm` + Symlog Q/Pi MPPI（[tdmpc2](https://github.com/nicklashansen/tdmpc2)） |
| **INTACT-Zero（社区开源版 · 语言）** | `Specialist` | 11.7% | 0.0% | **`5.2%`** | 5.8% *(>100% 保持)* | `2.84 ms` | 352 | *40.0* | 社区非官方复现（[open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)） |
| INTACT-Zero（社区开源版 · 视觉目标） | `Specialist` | 8.3% | 0.6% | `4.1%` | 3.3% | **`2.28 ms`** | **439** | *39.4* | 社区非官方复现（Oracle 目标帧模式） |

### 10 项任务逐项闭环成功率拆解（Clean SR %，3-Seed 均值）

| 方法（`*` = Generalist） | `干扰抓` | `禁区擦` | `反义分叉` | `黑屏遮挡` | `机位色偏` | `因果锁` *(H)* | `双段堆叠` *(H)* | `7D扰动` *(H)* | `杂物分拣` *(H)* | `14D双臂` *(H)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PassLine · Flow-Diffusion | 50.0 | 58.3 | 88.9 | 36.1 | 30.6 | 41.7 | **25.0** | **69.4** | 19.4 | **27.8** |
| **DINO-WM（`DINOv2` v2）** | **69.4** | 58.3 | **100.0** | **66.7** | **41.7** | 41.7 | 0.0 | 38.9 | 2.8 | 8.3 |
| **LatentLab · HA-CALI+GRU `*`** | 8.3 | **72.2** | 75.0 | 41.7 | 0.0 | **44.4** | 0.0 | 0.0 | **25.0** | 0.0 |
| TD-MPC2（`SimNorm` v2） | 0.0 | 63.9 | 91.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 |
| INTACT-Zero（语言切空间） | 0.0 | 8.3 | 50.0 *(未见 50%)* | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| INTACT-Zero（视觉目标） | 0.0 | 8.3 | 33.3 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 0.0 | 0.0 |

---

## 三、`Robo v2.0` 五条核心科学发现

1. **零死区、机制分化极清晰——每种范式都有明确胜区与短板**：
   - **冻结预训练 `DINO-WM v2` 统治单阶段视觉不变性（`Simple-5T` 均分 `67.2%`，反超 Flow-Diffusion `+14.4%`！）**：包揽 `干扰抓取`（**`69.4%`** vs `50.0%`）、`反义分叉`（**`100.0%`**）、`周期黑屏遮挡`（**`66.7%`** vs `36.1%`）与 `机位色偏`（**`41.7%`** vs `30.6%`）四项第一，也是首个攻破 **14-DoF 双臂同步抬锅（`8.3%`）**的世界模型。
   - **跨领域通才 `LatentLab · HA-CALI + GRU *` 以 `2.53 ms`（`395 Hz`）拿下安全禁区、因果门锁与杂物分拣三项全场第一**：在 `禁区擦拭`（**`72.2%`** vs `58.3%`）、`因果门锁`（**`44.4%`** vs `41.7%`）与 `杂物分拣`（**`25.0%`** vs `19.4%` Flow-Diff / `2.8%` DINO-WM）均居榜首，且在 OOD/未见扰动下保持 **`97%` 留存率**（`25.4% → 24.6%`），并在 `4` 步连续黑屏遮挡下反超无记忆 `Flow-Diffusion`（`41.7%` vs `36.1%`）。
   - **社区开源版 `INTACT-Zero`（`vanwayplus/open_solved_jepa`）实现 `100%` 未见反义改写零样本保持与 `2.28–2.84 ms` 极速**：在 `PandaBifurcate-Antonym-3D` 上，居中语言切空间对齐在未见改写指令上保持 **`50.0% → 50.0%`** 零掉点（对比 `Flow-Diffusion` 从 `88.9% → 25.0%`、`DINO-WM` 从 `100.0% → 41.7%`）。
2. **升级至 `Robo-Std`（`128px` 双摄 + `8D` 本体）彻底激活 `TD-MPC2` 与多阶段硬任务**：
   - 在 `v1.8`（`64px` 纯像素）中 `TD-MPC2` 全线 `0.0%`、`Stack` 上限仅 `2.4%`；接入 `Robo-Std` 后 `TD-MPC2` 跃升至 `禁区擦拭 63.9%`、`反义分叉 91.7%`，`Flow-Diffusion` 在 `双阶段堆叠`（`25.0%`）、`7-DoF SE(3)`（`69.4%`）与 `14-DoF 双臂`（`27.8%`）全面破冰。
3. **诚实呈现的 Hard 开放前沿——为何当前 JEPA 在 `Stack / 7-DoF SE(3) / 14-DoF 双臂` 仍落后于流扩散**：
   - `Flow-Diffusion` 仍以 `36.7%` 领跑 `Hard-5T`（对比 `DINO-WM 18.3%`、`GRU-JEPA * 13.9%`），核心原因在于连续多模态流采样天然适配双阶段切换（`Stack`）、6-DoF 旋转扰动恢复（`SE3`）与双臂耦合抓举（`Bimanual`），而当前确定性 MSE/L1 潜空间动作头容易在多模态转折点发生均值模糊。
   - **下一代具身 JEPA 清晰配方**：**冻结 `DINOv2 / V-JEPA 2` 视觉表征**（`67.2%` 抗干扰/抗色偏）+ **`HA-CALI + 因果 GRU` 世界记忆**（禁区/因果锁/杂物分拣 #1）+ **流扩散多模态动作头**（攻克 7-DoF & 14-DoF Hard 瓶颈）。

---

## 四、极速测试与一键复现（支持 `--quick`，零外部数据下载）

10 项任务均自带 `100%` 通过率脚本专家，无需手动下载十余 GB 外部数据集：

```bash
# 1. 快速验证单任务（--quick：< 2 分钟，1 seed，900 步数据）
python3 scripts/repro/run_v19_robo_v2_jepa_suite.py \
  --mode worker --task panda_wipe_hazard --gpu 0 --quick \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out /tmp/robo_v2_quick.json

# 2. 复现全量 10 任务 × 3 Seeds（4 卡并行，支持已完成分片断点续跑）
python3 scripts/repro/run_v19_robo_v2_jepa_suite.py \
  --mode coordinator \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out benchmarks/v19_robo_v2_jepa_suite.json

# 3. 重新生成风格对齐的 Figure 7 柱状图
python3 scripts/figures/render_v19_robo_v2_chart.py
```

社区具身方案独立注册（无需实现 CUA / Gaming 接口）：

```python
from latentbench import register_domain_solver

register_domain_solver("my_robo_jepa", domain="robo", builder=build_my_solver)
```

---

## 五、`v1.8` 历史归档（`Robo-Lite` · `64×64` 纯像素 · 5 项原生任务）

为保持与 `v1.4`–`v1.8` 的连续可比性，`64×64` 纯像素无本体感知的 `Robo-Lite` 分赛道实测完整归档于 [`benchmarks/v18_robo_p0_community_suite.json`](../benchmarks/v18_robo_p0_community_suite.json) 与图 6（[`assets/fig_6_latentbench_robo_p0.png`](../assets/fig_6_latentbench_robo_p0.png)）：

- **`v1.8` (`Robo-Lite`) 摘要**：`LatentLab HA-CALI H-JEPA`（`30.7%`）、`LatentLab Full Modular + OpenJev`（`29.3%`，`2.90 ms`，`Door 78.6%`）、`PassLine 1B DiT`（`22.4%`，`66.2 ms`）、`DINO-WM`（`21.7%`，`42.5 ms`，`Wipe 40.5%`）、`V-JEPA 2-AC`（`2.7%`，`127.0 ms`，JEPA 最高 OOD `R² 17.2%`）、`INTACT-Zero`（`2.7%`，`1.31 ms / 763 Hz`，`Lift 11.9%`，CLIP 未见改写 `R@1 = 80.0%`）、`LeWM`（`0.0%`）、`TD-MPC2`（`0.0%`）。

### 开放认领：`LatentBench-Robo` P1 社区 TODO
- [ ] **`SOLVER-ROBO-P1-1`**：`VLA-JEPA`（`ginwind/VLA-JEPA`）& `WorldVLA`（`Alibaba-DAMO-Academy/WorldVLA`）
- [ ] **`SOLVER-ROBO-P1-2`**：`LeRobot (ACT / Diffusion Policy)`（`huggingface/lerobot`）& `OpenPI (π0 / π0-FAST)`（`Physical-Intelligence/openpi`）
- [ ] **`SOLVER-ROBO-P1-3`**：`DreamZero`（`dreamzero0/dreamzero`）& `NWM`（`facebookresearch/nwm`）
- [ ] **`SOLVER-ROBO-P1-4`**：单权重 10 任务联合通才（用 `1` 套共享权重同时跑通全部 10 项 `Robo v2.0` 任务）
