# `LatentBench v1.4` 实验结果手册：三级难度分层（Toy 隔离 / Sim-Simple / Sim-Hard）与 4 条基线结论

> 返回 **[中文首页](../README_ZH.md)** · **[5 个百行单文件示例](../examples/README.md)** · **[12 项 Hard-Track 召集令](ROADMAP.md)** · **[75 份原始 JSON 账本](deep_dives/EXPERIMENT_LEDGER.md)**

`LatentBench v1.4` 将原有的 2D 几何探针严格隔离至 **`Tier 1 · Diagnostic / Toy`（不计入主榜总分）**，并在 `4× NVIDIA H200` 上使用 **真实 3D MuJoCo `7-DoF Franka Panda`（硬件 EGL 渲染 + 腕部相机画中画）**、**真实无头 Chromium 浏览器（Playwright DOM/CSS3）**、**3D 透视钥匙-铁门-岩浆-哨兵 POMDP 地牢**与 **`Depth-5` 随机调色板置换 ARC-AGI** 完成了 **3 随机种子（`42, 123, 2026`）** 闭环评测（落盘于 [`benchmarks/v14_latentbench_3tier_sim_and_hard.json`](../benchmarks/v14_latentbench_3tier_sim_and_hard.json)）。

---

## 一、去 Toy 主榜总分与三级真实度难度衰减（Pass Gate = `49.6`）

![LatentBench v1.4 Overall Score & 3-Tier Dropoff](../assets/fig_1_when_to_use_jepa.png)

- **左图（去 Toy 主榜总分，`Acc = 45% × Sim-Simple + 55% × Sim-Hard`）**：
  - 四条非 JEPA 参考通过线中，`1.03B DiT / 流扩散策略` 取得最高综合分 **`49.6 / 100`**（设为官方守门线），`Qwen3.5-2B` 为 `43.4`（语义网页 `CUA` 最强达 `37.0%`，但 20Hz 三维连续力控仅 `4.0%`），传统视觉伺服 `40.6`，像素 RL `26.9`。
  - `LatentBench` 调优基线（`70.9`）与 `512×` 编译并行全模块 JEPA（**`74.8–75.1`**）大幅跨过守门线 `+25.5` 分。
- **右图（三级阶梯衰减：`Tier 1 Toy → Tier 2 Sim-Simple → Tier 3 Sim-Hard`）**：
  - 在 `Tier 1 (Toy)` 上各方法普遍虚高（`47%–62%`）；进入真实物理与真实浏览器 `Tier 2 (Sim-Simple)` 后，像素 RL 跌至 `10.5%`、传统视觉伺服跌至 `14.3%`，而并行模块化 JEPA 保持 **`51.5%`**；
  - 进入多阶段三维接触与局部观测 `Tier 3 (Sim-Hard)` 后，四条通过线全部跌至 **`5.3%–18.0%`**，即使当前最强的 JEPA 基线也诚实回落至 **`27.3%–30.5%`**，证明基准**绝不刷满、留有巨大开放科研纵深**。

---

## 二、类 LLM 三阶段训练（`Pretrain → SFT → RL`）与 `512` 世界并行提速

![3-Stage JEPA Pipeline & 512-World Parallel Speed](../assets/fig_2_why_naive_jepa_fails.png)

- **结论 2（三维仿真与浏览器下的三阶段现象）**：
  1. `Stage 1 Pretrain`（纯无标签动作动力学 + `CEM-L2`）：主榜总分仅 **`39.2`**（在 `PandaDoor-3D` 弹簧门锁与 `Chromium` 多标签网页上均为 `0%`），过不了 `49.6` 守门线；
  2. `Stage 2 + SFT`：总分跃升至 **`70.9`**（`PandaLift-3D 59.5%`、`PandaDoor-3D 73.8%`、`DungeonKeyLava3D 55.6%`）；
  3. `Stage 3a + Unanchored RL (β=0)`：不加策略先验约束在潜空间最大化想象奖励，在 3D `PandaDoor` 上从 `73.8%` **直接崩盘至 `0.0%`**，总分跌回 `48.9`（未过守门线）；
  4. `Stage 3b + KL-Anchored RL (β=0.40)`：稳住 3D `PandaDoor`（`73.8% ± 6.7%`）并将 Chromium `CUA` 从 `9.3%` 提升至 `15.2%`（`Robust = 88.2` 全场最高），但同时暴露出 3D `PandaLift` 精细夹爪闭合驻留阶段标量奖励头过早诱导抬升的问题——直接引出社区 **`TODO-B2: Latent-GRPO / DPO`**。
- **结论 3（`512` 世界并行吞吐）**：`BatchedFleetJEPAPlanner` 在 `4× H200` 上单步推进 `512` 并发世界仅 **`53.8 ms`**（比 `1.03B DiT MPC` 的 `21.6 s` 快 **`401×`**，比 `Qwen3.5-2B` 的 `4.35 s` 快 **`81×`**）。

---

## 三、`Sim-Hard` 细分任务前沿：哪些已突破，哪些急需社区贡献？

![Sim+Hard Trick Stack & Tier-3 Sim-Hard Frontier](../assets/fig_3_is_world_model_thinking.png)

| `Tier 2 / Tier 3` 真实仿真任务 | 级别 | `Pixel RL` | `1B DiT / Flow` | `无模块 / 贪心 JEPA` | **`LatentBench JEPA`** | 核心科学发现与社区开放入口 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`PandaLift-3D`** *(MuJoCo 7-DoF 抓取)* | `Sim-Simple` | `0.0%` | `28.6%` | `2.4%` *(未调优)* | **`59.5%`** | 学习率预热 + `SIGReg` 对三维刚体抓取至关重要 |
| **`PandaWipe-3D`** *(MuJoCo 接触擦拭)* | `Sim-Simple` | `4.8%` | **`26.2%`** | `9.5%` | `16.7%` *(OOD R² `58%`)* | 连续力轨迹分块是扩散强项，启发 `JEPA+动作块` 融合 |
| **`PandaDoor-3D`** *(三维弹簧锁扣+拉门)* | **`Sim-Hard`** | `7.1%` | `54.8%` | `40.5% ± 20.5%` *(单相机)* | **`78.6% ± 10.1%`** *(双摄+护栏)* | **腕部相机画中画 + `HA-CALI` + 门闩护栏涨分 `+38.1%`**，三维铰链 `R² = 94.1%` |
| **`PandaStack-3D` & `PickPlace-3D`** | **`Sim-Hard`** | `0.0%` | `0.0%` | `1.2%` | **`1.2%–2.4%`** *(3D R² `46%`)* | **真实未饱和瓶颈**：`2.6k` 帧从头训练不足以覆盖双物体 6D 组合空间 → 召集 **`TODO-D2 (V-JEPA 2 + SE3 LoRA)`** & **`HARD-ROBO-1..3`** |
| **`ChromiumDeploy-Sim`** *(真实 DOM)* | `Sim-Simple` | `0.0%` | **`66.7%`** | `22.2%` | `33.3%` | 扩散双峰采样天然适应离散点击阈值；启发多模态动作头 |
| **`ChromiumIncidentConsole-Hard`** | **`Sim-Hard`** | `0.0%` | `8.3%` | `5.6%` | **`8.3%`** *(零误触率 `92%+`)* | 三阶段弹窗→切 Tab→滚动避删库长程瓶颈 → 召集 **`HARD-CUA-1..3`** |
| **`VoxelArena3D-Sim`** *(3D 石柱神殿)* | `Sim-Simple` | `41.7%` | `55.6%` | `94.4%` | **`100.0%`** | 三维平滑第一视角导航已被 JEPA 完全解决 |
| **`DungeonKeyLava3D-Hard`** *(3D POMDP)* | **`Sim-Hard`** | `0.0%` | `0.0%` | `22.2%` *(无 EMA)* | **`55.6%`** *(分层子目标)* | L 走廊寻钥匙开铁门彻底击穿无记忆策略；移动哨兵单点探针易过度刹车 → 召集 **`TODO-D1 (Latent Flow)`** |
| **`Sokoban-3Box-9×9-Hard`** | **`Sim-Hard`** | `23.3%` | `20.0%` | `88.3%` *(无 LTT)* | **`98.3% ± 2.4%`** *(+LTT)* | 潜空间状态置换去重 + 墙角死锁剪枝显著减少搜索展开 |
| **`ARC-Depth5-OOD-Hard`** *(调色板置换)* | **`Sim-Hard`** | `0.0%` | `24.0%` | `30.7%` *(贪心宽度 1)* | **`72.0% ± 8.6%`** *(Beam-28)* | 潜空间距离引导束搜索在 `24.8 万` 组合分支中提分 **`+41.3%`** |

---

## 四、跨流派进阶补强实验：Few-Step DiT 蒸馏 & `Qwen3.5-2B + JEV Head`（`v15`，3 Seeds: `42, 123, 2026`）

为进一步检验“**如果给 DiT 做少步蒸馏加速、给 Qwen 接上 JEV 潜空间世界/规划头会怎样？**”，我们在 `4× H200` 上补充了完整 3-Seed 实验（原始数据：[`benchmarks/v15_fewstep_dit_and_qwen_jev_head.json`](../benchmarks/v15_fewstep_dit_and_qwen_jev_head.json)）：

1. **Few-Step DiT（朴素少步 vs `2-Rectified Flow + 一致性蒸馏`）**：
   - **朴素 `1-Step` 欧拉截断崩塌**：不经蒸馏直接把 10 步流模型截断为 1 步，在双峰与接触任务上发生均值模糊（`Overall` 从 `49.6` 跌至 `41.8`，`ChromiumDeploy` 从 `52.8% → 25.0%`）。
   - **`2-Step Reflow` 蒸馏将非 JEPA 通过线推高至 `51.5`**：`512` 世界直出策略耗时降低 **`7.9×`**（`529.6 ms → 67.3 ms`，1 步仅 `33.8 ms`），同时保住 `VoxelArena-3D (88.9%)` 与 `ChromiumDeploy (52.8%)`，使 DiT 综合总分升至 **`51.5`**。
   - **但做多步反事实规划（MPC）时，1 步 1B DiT 仍慢 `44.4×`**：即便降到 **`1-Step`**，用 `1.033B DiT` 在 512 世界展开 `N=16 × H=4` 规划单步仍需 **`2,388.6 ms`（`2.39 s`）**，比仅编码一次、在轻量潜空间推演的编译并行 JEPA（**`53.8 ms`**）慢 **`44.4×`**；而无搜索的纯反应式 2 步 DiT 在三维钥匙迷宫 POMDP 上仍为 `0.0%`。
2. **`Qwen3.5-2B + JEV Head`（把 `Qwen` 综合分从 `43.4 → 53.2 → 63.9`，`Sim-Hard` 达 `30.6%`）**：
   - **机制发现（VLM 目标解耦律）**：若把 24 层 `Qwen3.5-2B` 的原始隐状态直接塞进 JEPA 预测目标 $z_{t+1}^{\text{tgt}}$，相邻帧高层语义高频抖动会严重干扰多步推演（`ChromiumDeploy` 从 `38.9%` 掉到 `19.4%`）；将 **空间动力学流形 $z_t \to z_{t+1}$ 与 Qwen 语义子目标/策略/护栏条件化解耦**后，训练与多步测试展开完全零偏移。
   - **直出 `MLP Head`（`53.2`）vs `+ JEV Head`（`63.9`）**：相比自回归吐动作 token（`206 ms/步`，总分 `43.4`），单次前向直出连续 `MLP`（`17.4 ms/步`）打通了三维连续控制（`PandaDoor-3D` 达 `52.8%`，总分 `53.2`），但缺乏前瞻与安全剪枝（`ChromiumFilter 0%`、迷宫安全率 `36.1%`）；接上 **`JEV Head` 多步潜空间规划与 `OpenJev` 护栏**后（`27.2 ms/步`，512 世界 `445.7 ms`，快自回归 Qwen `9.8×`），准确率 `Acc` 从 `22.6` 跃升至 **`37.8`**（**`Sim-Hard` 达全场最高 `30.6% ± 1.3%`**，`ChromiumFilter` `0% → 25.0%`，`PandaDoor-3D` 光照/机位 OOD 保持率从 `34.8%` 提至 `75.0%`），强力印证了 **VLM 慢语义 × JEPA 快潜空间世界模型** 的天然互补性！
