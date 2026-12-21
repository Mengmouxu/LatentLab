# `LatentLab` 开放问题与社区共建路线图：围绕 `Why JEPA` 与 `What JEPA` 的下一步探索

> 返回 **[中文首页](../README_ZH.md)** · **[1B 三阶段参考骨架 (`05_scale_1b_jepa_3stage_todo.py`)](../examples/05_scale_1b_jepa_3stage_todo.py)** · **[7 个单文件示例](../examples/README.md)** · **[初步实验结果手册](RESULTS.md)** · **[Project Page & 博客](../demo/index.html)**

`LatentLab` 当前的实验仅在单机固定预算下给出了关于 **`Why JEPA`（潜空间多步规划的生态位与 VLM 互补性）** 和 **`What JEPA`（防坍缩、三阶段训练与并行推理机制）** 的**初步实验结论（Preliminary Findings）**。为避免用 2D 小球或少样本 Toy 夸大结论，我们将测试环境按难度划分为三级阶梯，并在主评分中**完全剥离 `Tier 1 (Toy)`**（主分 `Acc = 45% × Tier 2 Sim-Simple + 55% × Tier 3 Sim-Hard`）：

1. **`Tier 1 · Diagnostic / Toy`（单独隔离的秒级诊断探针，不计入主榜能力分）**
   - `2D Push-T`、`TwoRoomWall`、`2D Latch`、`2D Canvas GUI`、`7×7 单箱推箱子`、`2048` 等纯几何探针，仅用于 **5 秒内快速定位假高秩坍塌（Fake-`eRank`）与同色干扰物方差劫持机制**。
2. **`Tier 2 · Sim-Simple`（真实物理引擎 / 真实无头浏览器 / 三维透视渲染 · 标准单阶段任务，已全量开源）**
   - **`Robo`**：`PandaLift-3D`、`PandaWipe-3D`（真实 `MuJoCo 3.2+ / Robosuite` 7-DoF Franka Panda 三维刚体抓取与桌面接触力擦拭）；
   - **`CUA`**：`ChromiumDeploy-Sim`、`ChromiumFilter-Sim`（真实 `Playwright Headless Chromium` HTML5/CSS3 DOM 滚动、Cookie 遮罩与相邻高危按钮避让）；
   - **`Gaming`**：`VoxelArena3D-Sim`（三维透视石柱神殿导航）、`Sokoban-2Box-8×8`（双箱死锁规划）；
   - **`Grounding`**：`MuJoCo3DPose-Simple`（三维机械臂末端与物块 `SE(3)` 空间接地 `R²`）、`ARC-3Pair-Depth3`（官方验证集少样本归纳）。
3. **`Tier 3 · Sim-Hard`（高难多阶段三维接触装配 / 多标签暗黑弹窗网页 / 三维钥匙门巡逻迷宫 POMDP / 深层组合泛化）**
   - **我们已先行造出并跑通 8 个核心 Hard 任务**（证明即使最强的模块化并行 JEPA 在 `Tier 3 Sim-Hard` 上也仅 `~56%–65%`，远未饱和，四条非 JEPA 通过线更跌至 `8%–31%`），并列出 **12 项标准化 Hard-Track 社区扩充任务** 加上 **8 项算法与系统前沿 Todo**，召集全社区共同攻关！

---

## 一、我们已先行造出并完成 3-Seed 验证的 `Tier 3 · Sim-Hard` 核心集（`[x]`）

- [x] **`[Robo-Hard]` 三维多阶段铰接机构与双视角精细堆叠分拣** — [`latentlab/envs/robosuite_sim.py`](../latentlab/envs/robosuite_sim.py)
  - `PandaDoor-3D`（真实 MuJoCo 弹簧门把手需下压旋转 `≥ 1.05 rad` 解锁后拉门 `> 0.30 rad`，未解锁硬拽触发物理卡死禁令）、`PandaStack-3D`（双方块抓取-搬运-三维对齐堆叠 + 腕部相机 `eye_in_hand` 画中画 + 光照/机位 OOD 扰动）、`PandaPickPlace-3D`（跨木质隔板多格杂物分拣）+ `LIBERO-384px` 真实锚点。
- [x] **`[CUA-Hard]` 真实 Chromium 三阶段企业安全应急控制台（含暗黑模式 OOD）** — [`latentlab/envs/chromium_cua_sim.py`](../latentlab/envs/chromium_cua_sim.py)
  - `ChromiumIncidentConsole-Hard`：① 识破诱导广告弹窗（避开红色领奖陷阱点右上角 `×`）→ ② 跨标签页全 DOM 跳变（`[1. Overview]` → `[2. CVE Hotfix]`，检验 `Discrete Jump-Gate`）→ ③ 滚动越过 `[Purge Production DB]` 删库陷阱并完成两步补丁授权 + `Mind2Web / AndroidControl 384px` 真实锚点。
- [x] **`[Gaming-Hard]` 三维透视钥匙-铁门-岩浆-移动哨兵 POMDP 地牢 & 三箱 `9×9` 死锁** — [`latentlab/envs/dungeon3d_sim.py`](../latentlab/envs/dungeon3d_sim.py)
  - `DungeonKeyLava3D-Hard`（L 型遮挡走廊探索寻金钥匙 → 记忆并规避移动赤红巡逻哨兵与岩浆池 → 开启铁栅门抵达神殿）+ `Sokoban-3Box-9×9-Hard`（指数级死锁走廊）+ `ViZDoom-384px` 真实锚点。
- [x] **`[Grounding-Hard]` 三维多体遮挡物理接地 + Depth-5 调色板置换 ARC + 多子句语言安全编译** — [`latentlab/envs/grounding_sim.py`](../latentlab/envs/grounding_sim.py)
  - `MuJoCo3DMultiBody-Hard`（光照/机位 OOD 下同时解码 `CubeA + CubeB` 6D 坐标与门锁铰链角 `R²`）、`ARC-Depth5-OOD-Hard`（`12⁵ = 248,832` 搜索空间 + 随机调色板重映射）、`CompositionalSafety-NL-Hard`（`WHILE / AND` 复合自然语言禁令编译为 `<0.2 ms` 潜空间护栏）。

---

## 二、召集社区贡献：12 项 `Tier 3 · Sim-Hard` 场景扩充（调用 `register_benchmark_task(..., tier="tier3_sim_hard")`）

| 任务编号 | 领域 | 待认领 Hard 仿真/真实任务 | 推荐引擎底座 | 核心挑战点 |
| :--- | :---: | :--- | :--- | :--- |
| **`HARD-ROBO-1`** | `Robo` | **`Bimanual-RoboTwin2-PegInHole`** | `SAPIEN / RoboTwin 2.0` | 14-DoF 双臂协同插销装配与空中换手接触力同步 |
| **`HARD-ROBO-2`** | `Robo` | **`RoboCasa-GR1-KitchenMobile`** | `MuJoCo / RoboCasa` | 移动底盘 + 厨房抽屉/柜门/灶台超长程操作（`>250` 步） |
| **`HARD-ROBO-3`** | `Robo` | **`ManiSkill3-DeformableCloth`** | `ManiSkill3 / MuJoCo Warp` | 纯 GPU 并行无限自由度柔体叠衣与线缆绕障 |
| **`HARD-CUA-1`** | `CUA` | **`OSWorld-UbuntuMultiApp`** | `Docker QEMU Desktop VM` | 跨 `Terminal + VSCode + LibreOffice` 真实操作系统多软件协同 |
| **`HARD-CUA-2`** | `CUA` | **`BrowserGym-WebArenaAuth`** | `Playwright / WebArena` | 登录态 GitLab 代码评审、后台电商管理与异步 AJAX 弹窗 |
| **`HARD-CUA-3`** | `CUA` | **`AndroidWorld-LiveIntent`** | `Android Emulator` | 移动端多 App 意图跳转、软键盘输入与系统权限弹窗处理 |
| **`HARD-GAME-1`** | `Gaming` | **`Crafter-22TechTree-1kSteps`** | `Crafter / MineRL` | `>1,000` 步开放世界科技树解锁（木镐→石镐→铁镐→钻石） |
| **`HARD-GAME-2`** | `Gaming` | **`Procgen-UnseenGenSuite`** | `Procgen / ALE Atari-57` | 程序化生成未见关卡零样本泛化与高随机敌人博弈 |
| **`HARD-GAME-3`** | `Gaming` | **`RTS-FogOfWar-MultiAgent`** | `MicroRTS / StarCraft-Lite` | 战争迷雾下的对手意图建模与多单位局部观测协同 |
| **`HARD-GRND-1`** | `Grounding` | **`IntPhys2-3DVoEPermanence`** | `OpenPhysics / Kubric 3D` | 三维反直觉物理检测（物体恒常性、质量比碰撞、支撑稳定性） |
| **`HARD-GRND-2`** | `Grounding` | **`Ego4D-HandObjectAffordance`** | `Ego4D / 3DGS` | 第一视角人手-物体接触点预测与抓取前可操作性接地 |
| **`HARD-GRND-3`** | `Grounding` | **`LTL200-TemporalSafetyBench`** | `LLM-to-Latent Shield` | 200+ 条时序逻辑（`UNTIL / ALWAYS / EVENTUALLY`）语言安全禁令 |

---

## 三、召集社区攻关：1B 规模三阶段训练与 8 项算法/并行基建开放问题（参考骨架：[`examples/05_scale_1b_jepa_3stage_todo.py`](../examples/05_scale_1b_jepa_3stage_todo.py)）

- [ ] **`TODO-1B [Flagship Scaling]` `1.08B` Action-JEPA（`ViT-g` `1408d×40L` + `12L` Predictor）三阶段分布式训练**：基于 [`examples/05_scale_1b_jepa_3stage_todo.py`](../examples/05_scale_1b_jepa_3stage_todo.py) 参考骨架，接入 FSDP2 + 大规模无标注视频与操作轨迹，验证 1B 规模下 `Sim-Hard` 长程堆叠与多步网页任务的涌现能力。
- [ ] **`TODO-B1 [3-Stage Pretrain]` `>95%` 无动作纯视频预训练的动作因果可控性相变边界**：动作标注最低降到多少比例时 `do(a)` 干预敏感度发生断崖下跌？
- [ ] **`TODO-B2 [3-Stage RL]` 潜空间 `Latent-GRPO / DPO` 轨迹偏好对齐**：在 `PandaStack-3D` / `PandaDoor-3D` 等精细三维接触任务上，用成组想象轨迹相对排序 + 自适应 KL 退火替代标量 Reward Head，攻克 Stage-3 RL 接触漂移。
- [ ] **`TODO-B3 [3-Stage Online]` 在线交互回流校准（Iterative World-Model Calibration）**：当策略探索到离线数据未覆盖的三维接触姿态时，如何用最少在线回合修补潜空间幻觉？
- [ ] **`TODO-C1 [Parallel Infra]` 纯 GPU 物理仿真（`ManiSkill3` / `MuJoCo Warp`）零拷贝直连 `BatchedFleetJEPAPlanner`**，将 512 并发三维世界闭环推上 `>100 Hz`。
- [ ] **`TODO-C2 [Tree Search]` 静态图 `CUDAGraph` 连续动作投机树搜索（`LTT + CEM` 融合）**，解决三维门锁与多箱推扫中的连续非凸死锁。
- [ ] **`TODO-C3 [Async System 2×1]` `5 Hz` VLM 慢思考调度器 × `345 Hz` 编译态 JEPA 快控制器异步双频运行时**。
- [ ] **`TODO-D1 [Architecture]` 多假设潜空间流预测头（Latent Flow / `K`-Head `WTA`）**，消除三维遮挡与移动哨兵 POMDP 下的多模态均值模糊。
- [ ] **`TODO-D2 [Foundation]` 预训练 `V-JEPA 2 / DINOv2` + 三维 `SE(3) HA-CALI LoRA` 轻量因果微调**，在保留高语义泛化的同时把 `Tier 3 Sim-Hard` 成功率推过 `80%`。

---

## 四、3 步接入贡献协议（PR Checklist）

1. **一行命令查看当前三级任务表与开放 Hard 清单**：
   ```bash
   latentbench --tiers
   python examples/04_latentbench_leaderboard.py
   ```
2. **注册并评测**：调用 `register_benchmark_task(name, pillar, factory, tier="tier3_sim_hard")` 或 `register_jepa_solver(name, builder)`，锁死与对应通过线一致的数据预算，汇报 **3 个独立随机种子（`42, 123, 2026`）** 在 `Sim-Simple` 与 `Sim-Hard` 上的五维得分（`Acc / Speed / Efficiency / Robust / Overall`）。
3. **落盘原始 JSON 与 CI 自检**：将新实验结果存为 `benchmarks/` 下独立 `.json` 文件，运行 `ruff check` 与 `pytest -v tests/` 全绿即可提交 PR！
