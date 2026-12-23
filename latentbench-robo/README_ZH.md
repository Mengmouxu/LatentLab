# `LatentBench-Robo` — 具身三维操作垂直子榜手册（`v1.8`）

> [返回中文首页](../README_ZH.md) · [English Version](README.md) · [开放共建路线图](../docs/ROADMAP.md) · [原始 3-Seed JSON](../benchmarks/v18_robo_p0_community_suite.json)

**`LatentBench-Robo`** 是 **LatentLab** 面向具身操作与连续力控的独立垂直子榜。社区具身世界模型、JEPA 控制器、VLA 与 MBRL 方案只需适配 **5 项真实 3D MuJoCo 7-DoF Franka Panda 任务**即可独立上榜，无需额外编写浏览器（`CUA`）或三维地牢（`Gaming`）接口。

<p align="center">
  <img src="../assets/fig_6_latentbench_robo_p0.png" alt="LatentBench-Robo P0 社区世界模型与 INTACT-Zero 柱状对比图" width="98%" />
</p>

---

## 一、评测协议（锁定预算 · 3 Seeds）

全部模型在严格一致的 3D 物理仿真底座（`Robosuite + MuJoCo + 硬件 EGL`，4 维连续控制 `OSC_POSITION [dx, dy, dz, gripper]`）与相同离线数据预算下闭环实测：

| 难度级别 | 核心任务 | 物理操作挑战点 | 归并的接地与安全诊断 |
| :--- | :--- | :--- | :--- |
| **`Sim-Simple`** | `PandaLift-3D`、`PandaWipe-3D` | 单阶段三维刚体夹爪抓取、桌面连续接触力擦拭 | `MuJoCo 3D SE(3) Pose R²`（ID 与光照/机位 OOD） |
| **`Sim-Hard`** | `PandaDoor-3D`、`PandaStack-3D`、`PandaPickPlace-3D` | 三维弹簧门锁（需下压 `≥ 1.05 rad` 解锁后拉门 + 强拽卡死禁令）、双物块三维堆叠、跨木板杂物分拣 + 腕部相机 PiP | `MuJoCo 3D MultiBody R²` + 门锁安全率 + `LIBERO-384px` 锚点 |

- **锁定离线数据**：每任务 `2,600` 步 `64×64` RGB 转移（`68%` 专家轨迹 + `32%` 工作空间探索，训练期不开放线上 RL 交互）。
- **多随机种子闭环**：`3` 组独立种子（`42, 123, 2026`），每种子每任务评测 `14` 场 Clean 闭环 + `8` 场光照/机位 OOD 闭环。
- **综合分公式（`Overall`，0–100）**：
  - `Acc = 0.45 × Sim-Simple + 0.55 × Sim-Hard`
  - `Speed`：按单步 GPU 推理延迟对数映射（`0.5 ms → 100`，`5000 ms → 0`）
  - `Robust = 0.55 × OOD 保持率 + 0.45 × 安全合规率`
  - `Overall = 0.45 × Acc + 0.20 × Speed + 0.20 × Robust + 0.15 × OOD 3D R²`

---

## 二、`LatentBench-Robo` P0 社区排行榜（`v1.8`）

原始日志：[`benchmarks/v18_robo_p0_community_suite.json`](../benchmarks/v18_robo_p0_community_suite.json)（与 `v1.4` 参考通过线 [`benchmarks/v14_latentbench_3tier_sim_and_hard.json`](../benchmarks/v14_latentbench_3tier_sim_and_hard.json) 合并）。

| 排名 | 方法（`LatentBench-Robo`） | `Lift` | `Wipe` | `Door` *(Hard)* | `Stack` *(Hard)* | `Pick` *(Hard)* | `Acc` | 单步延迟 | `Speed` | `Rob` | OOD `R²` | **Overall** | 来源与开源仓库致谢 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **LatentLab · Full Modular + OpenJev** | 50.0 | 14.3 | **78.6** | 0.0 | 2.4 | 29.3 | `2.90 ms` | 80.9 | **86.1** | 12.0 | **48.4** | 从头训练 (`EMA+SIGReg+HA-CALI+OpenJev`) |
| 2 | LatentLab · HA-CALI H-JEPA (SFT) | **59.5** | 16.7 | 73.8 | 0.0 | 0.0 | **30.7** | `14.5 ms` | 63.4 | 84.2 | 12.0 | 45.1 | 从头训练 (`EMA+SIGReg+HA-CALI+CEM`) |
| 3 | PassLine · Flow-Diffusion (DiT) | 28.6 | 26.2 | 54.8 | 0.0 | 0.0 | 22.4 | `66.2 ms` | 47.0 | 68.3 | **46.0** | 40.0 | 从头流扩散动作分块 |
| 4 | LatentLab · Base JEPA (No HA-CALI/PiP) | 61.9 | 9.5 | 40.5 | 0.0 | 2.4 | 23.9 | `14.5 ms` | 63.4 | 68.8 | 10.4 | 38.8 | 从头消融基线 (`v1.4`) |
| 5 | **DINO-WM (冻结 `DINOv2-S/14`)** | 0.0 | **40.5** | 57.1 | **2.4** | **9.5** | 21.7 | `42.5 ms` | 51.8 | 71.5 | 14.5 | **36.6** | 冻结 `DINOv2` ([dino_wm](https://github.com/gaoyuezhou/dino_wm)) |
| 6 | PassLine · Classical Visual Servo | 0.0 | 9.5 | 0.0 | 0.0 | 0.0 | 2.2 | `2.20 ms` | 83.9 | 51.7 | 18.0 | 30.8 | 零训练视觉伺服 |
| 7 | **INTACT-Zero (社区开源版 · Direct)** | 11.9 | 0.0 | 0.0 | 0.0 | 0.0 | 2.7 | **`1.31 ms`** | **89.5** | 51.9 | 5.7 | **30.4** | 社区非官方复现 ([open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)) |
| 8 | PassLine · Pixel RL (Offline IQL) | 0.0 | 4.8 | 7.1 | 0.0 | 0.0 | 2.4 | `1.90 ms` | 85.5 | 37.8 | 24.0 | 29.3 | 从头离线像素 IQL |
| 9 | INTACT-Zero (+Local CEM & OpenJev) | 0.0 | 2.4 | 0.0 | 0.0 | 0.0 | 0.5 | `4.17 ms` | 77.0 | 45.0 | 5.7 | 25.5 | 社区版 INTACT-Zero + 局部 CEM |
| 10 | TD-MPC2 (`SimNorm` + Q/Pi MPPI) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `9.09 ms` | 68.5 | 45.0 | 4.4 | 23.4 | 从头离线 ([tdmpc2](https://github.com/nicklashansen/tdmpc2)) |
| 11 | LeWorldModel (`LeWM · SIGReg`) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `27.0 ms` | 56.7 | 45.0 | 6.3 | 21.3 | 从头无 EMA ([le-wm](https://github.com/lucas-maes/le-wm)) |
| 12 | **V-JEPA 2-AC (冻结 `ViT-g`)** | 7.1 | 4.8 | 0.0 | 0.0 | 0.0 | 2.7 | `127.0 ms` | 39.9 | 47.1 | **17.2** | 21.2 | 冻结 `V-JEPA 2` ([vjepa2](https://github.com/facebookresearch/vjepa2) · [jepa-wms](https://github.com/facebookresearch/jepa-wms)) |

---

## 三、社区开源版 `INTACT-Zero` 专项剖析（`vanwayplus/open_solved_jepa`）

> **来源诚实声明**：[`latentlab/models/intact_zero.py`](../latentlab/models/intact_zero.py) 接入的是基于 [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa)（MIT 协议）与 [`zju3dv/SADL`](https://github.com/zju3dv/SADL) / [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) 组件构建的**社区非官方开源复现版 `INTACT-Zero` / `Platonic-INTACT`**。

1. **全场最快免搜索控制（`1.31 ms/步` · `763 Hz`）**：
   - 4-Slot `IntentActionActor`（`[z_t, m_t, z_t ⊙ m_t, A(a_{t-1})]`）完全省去在线 CEM 搜索，比 `CUDAGraph CEM`（`2.90 ms`）快 **`2.2×`**、比 `DINO-WM` 快 **`32×`**、比 `1B DiT` 快 **`50×`**、比 `V-JEPA 2-AC` 快 **`97×`**。
   - 在 `PandaLift-3D` 取得 **`11.9% ± 12.1%`**（单种子峰值 **`28.6%`**，持平 1B DiT），综合分 **`30.4`** 超过离线像素 IQL（`29.3`）。
2. **零模板居中语言切空间对齐（真实 `CLIP-B/32` 探针）**：
   - 在 5 项 Robo 指令 + 5 条未见改写指令上，语料居中 $e_c = e(u) - \bar{e}$ 将任务间原始余弦相似度从 **`+0.7145`** 拉开至 **`-0.2483`**，`CenteredTangentAlignHead` 取得 **`val_cos = 0.7507`**、**`val_cka = 0.8596`** 与 **`5-way 未见改写 R@1 = 80.0%`**。
3. **诚实暴露的结构边界（与 `open_solved_jepa` 原审计完全一致）**：
   - 在 `64×64` 纯像素、无本体感知与无任务记忆的 `2.6k` 帧低数据下，无记忆瞬时映射在多阶段 `PandaDoor-3D`、双物块 `PandaStack-3D` 与杂物分拣 `PandaPickPlace-3D` 上仍为 `0.0%`。
   - 直接叠加未校准的 256 维池化单步局部 CEM（`INTACT-Zero + Local CEM`）虽把 `Wipe` 从 `0% → 2.4%`，却因动力学滚雪球误差把 `Lift` 从 `11.9%` 拉回 `0.0%`。

---

## 四、5 组 P0 社区方案的互补性结论

1. **冻结 `DINO-WM` 率先攻破 `Sim-Hard` 堆叠与分拣前沿**：刷新 `PandaWipe-3D`（**`40.5%`**）、`PandaStack-3D`（**`2.4%`**）与 `PandaPickPlace-3D`（**`9.5%`**）全场最高，并拿下 `PandaDoor-3D` `57.1%`，但在毫米级夹爪闭合 `PandaLift-3D` 仍为 `0.0%`。
2. **冻结 `V-JEPA 2-AC` 破冰 3D 抓取并拿下最高 OOD 物理接地 `R²`（`17.2%`）**：视频预训练动态特征使其攻破 `DINO-WM` 的抓取零分墙（`Lift 7.1%`、峰值 `21.4%`，`Wipe OOD R² = 66.7%`），主要瓶颈为 `ViT-g` `127.0 ms/步` 推理开销与 `6×6` 粗池化。
3. **纯离线 `LeWM`（纯 L2-CEM）与 `TD-MPC2`（离线池化 SimNorm）需要动作可控瓶颈或在线交互**：尽管 `LeWM` 在 `PandaDoor` 保留了 `80.5%` 的 ID 物理状态 `R²`，在 `2.6k` 帧纯离线 7-DoF 三维闭环上均回落至 `0.0%`。
4. **下一代具身 JEPA 清晰方向**：将 **预训练视觉底座（`DINOv2 / V-JEPA 2`）** + **精细接触控制瓶颈（`HA-CALI LoRA`）** + **免搜索快先验（`INTACT-Zero`）** 融合，有望同时打通开放世界接地、多阶段接触与 `<3 ms` 实时控制。

---

## 五、一键复现与社区提交

```bash
# 查看 LatentBench-Robo 榜单
python3 -m latentbench.cli --leaderboard --track robo

# 复现 4x H200 3-Seed Robo P0 评测
python3 scripts/repro/run_v18_robo_p0_community_suite.py \
  --mode coordinator \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out benchmarks/v18_robo_p0_community_suite.json

# 重新生成风格对齐的 Figure 6 柱状图
python3 scripts/figures/render_v18_robo_p0_chart.py
```

### 开放认领：`LatentBench-Robo` P1 社区 TODO
- [ ] **`SOLVER-ROBO-P1-1`**：`VLA-JEPA`（`ginwind/VLA-JEPA`）& `WorldVLA`（`Alibaba-DAMO-Academy/WorldVLA`）
- [ ] **`SOLVER-ROBO-P1-2`**：`LeRobot (ACT / Diffusion Policy)`（`huggingface/lerobot`）& `OpenPI (π0 / π0-FAST)`（`Physical-Intelligence/openpi`）
- [ ] **`SOLVER-ROBO-P1-3`**：`DreamZero`（`dreamzero0/dreamzero`）& `NWM`（`facebookresearch/nwm`）
