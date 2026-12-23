# `LatentLab` 开放问题与社区共建路线图：围绕 `Why JEPA` 与 `What JEPA` 的下一步探索

> 返回 **[中文首页](../README_ZH.md)** · **[预训练/RL/MoE 基建与扩展骨架 (`07_jepa_pretrain_rl_moe_infra_todo.py`)](../examples/07_jepa_pretrain_rl_moe_infra_todo.py)** · **[8 个单文件示例](../examples/README.md)** · **[初步实验结果手册](RESULTS.md)** · **[研究博客](../index.html)**

`LatentLab` 当前的实验**尚未进行大规模化预训练，仅在有限的固定中小预算下作为抛砖引玉**，围绕 **`Why JEPA`（潜空间多步规划的生态位与 VLM 互补性）** 和 **`What JEPA`（防坍缩、三阶段训练与并行推理机制）** 给出可复现的**初步实验线索（Preliminary Findings）**。我们将三层实验环境按**训练、测试与边界探索**的真实研发流程明确分工：

1. **`Toy` Setting → 训练探针（`Training Probe`，[`run_toy_training_probe`](../latentbench/scoreboard.py)）**
   - **用来做训练期在线监控**（不计入闭环测试总分）：`2D Push-T`、`TwoRoomWall`、`2D Latch`、`2D Canvas GUI` 等轻量几何探针，专门嵌入训练循环中，在 `<5s` 内实时监测常数坍缩、假高秩（Fake-`eRank`）、同色干扰物方差劫持（`Ctrl-Var`）与动作因果响应，在浪费算力前快速定位训练病灶。
2. **`Simple` Setting → 标准测试集（`Standard Test Suite`，已全量开源）**
   - **用来做训练后的公平闭环测试**：在真实物理引擎、真实无头浏览器与三维透视渲染的标准单阶段任务上对标各跨流派参考通过线：
   - **`Robo`**：`PandaLift-3D`、`PandaWipe-3D`（真实 `MuJoCo 3.2+ / Robosuite` 7-DoF Franka Panda 三维刚体抓取与桌面接触力擦拭）；
   - **`CUA`**：`ChromiumDeploy-Sim`、`ChromiumFilter-Sim`（真实 `Playwright Headless Chromium` HTML5/CSS3 DOM 滚动、Cookie 遮罩与相邻高危按钮避让）；
   - **`Gaming`**：`VoxelArena3D-Sim`（三维透视石柱神殿导航）、`Sokoban-2Box-8×8`（双箱死锁规划）；
   - **`Grounding`**：`MuJoCo3DPose-Simple`（三维机械臂末端与物块 `SE(3)` 空间接地 `R²`）、`ARC-3Pair-Depth3`（官方验证集少样本归纳）。
3. **`Hard` Setting → 联合社区探索边界（`Community Frontier Exploration`）**
   - **用来联合开源社区共同探索 JEPA 的能力边界**：聚焦多阶段三维铰接接触与双物块堆叠、多标签暗黑弹窗网页、三维钥匙门巡逻迷宫 POMDP 与深层组合泛化。**我们已先行构建并开源 8 个核心种子难题与诚实的未饱和摸底基线**（例如三维堆叠当前仅 `2.4%`、多阶段网页仅 `8.3%`，远未饱和），同时开放 **12 项待认领 Hard 扩展场景** 与 **Pretrain / RL / MoE / 大规模训练 TODO**，邀请全社区共同探索与推进边界！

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

## 二、三大垂直子榜（`Robo / CUA / Gaming`）社区方案接入路线图（`v1.8`）

为便于社区垂直领域世界模型低门槛上榜，`LatentBench` 现支持按 **`LatentBench-Robo`**、**`LatentBench-CUA`**、**`LatentBench-Gaming`** 独立提交与打分（调用 `register_domain_solver(name, domain, builder)`，查看 `latentbench --leaderboard --track robo|cua|gaming|all`）。

### 已完成（`[x]`）：[`LatentBench-Robo`](../latentbench-robo/README_ZH.md) P0 社区世界模型首发（3 Seeds · `4× H200`）
- [x] **`[ROBO-P0-1]` 社区开源版 `INTACT-Zero / Platonic-INTACT`** — [`latentlab/models/intact_zero.py`](../latentlab/models/intact_zero.py) · 致谢 [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa)（非官方社区复现版）+ [`zju3dv/SADL`](https://github.com/zju3dv/SADL) & [`INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA)（`1.31 ms/步`，`PandaLift-3D 11.9%`，零模板 `CLIP` 切空间 `5-way R@1 80.0%`）。
- [x] **`[ROBO-P0-2]` `DINO-WM`（冻结 `facebook/dinov2-small`）** — [`gaoyuezhou/dino_wm`](https://github.com/gaoyuezhou/dino_wm)（`Overall 36.6`，刷新 `PandaWipe-3D 40.5%`、`PandaStack-3D 2.4%`、`PandaPickPlace-3D 9.5%`）。
- [x] **`[ROBO-P0-3]` `V-JEPA 2-AC`（冻结 `facebook/vjepa2-vitg-fpc64-384`）** — [`latentlab/models/robo_community.py`](../latentlab/models/robo_community.py) · 致谢 [`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2) & [`facebookresearch/jepa-wms`](https://github.com/facebookresearch/jepa-wms)（OOD 3D 接地 `R² 17.2%`，`PandaLift-3D 7.1%`）。
- [x] **`[ROBO-P0-4]` `LeWorldModel (LeWM · SIGReg)`** — [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm)（无 EMA 双项端到端像素 JEPA 离线基线）。
- [x] **`[ROBO-P0-5]` `TD-MPC2`（`SimNorm` + Symlog Reward/Twin-Q + MPPI）** — [`latentlab/models/robo_community.py`](../latentlab/models/robo_community.py) · 致谢 [`nicklashansen/tdmpc2`](https://github.com/nicklashansen/tdmpc2)。

### 开放社区认领（`[ ]`）：`Robo P1`、`CUA P0/P1` 与 `Gaming P0/P1` 方案接入 TODO

| TODO 编号 | 子榜 | 优先级 | 待接入开源社区方案 | 官方 GitHub 仓库 | 核心评测看点 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`SOLVER-ROBO-P1-1`** | `Robo` | `P1` | **`VLA-JEPA` / `WorldVLA`** | `ginwind/VLA-JEPA` · `Alibaba-DAMO-Academy/WorldVLA` | VLA + 无泄漏潜空间世界模型 vs `Qwen3.5 + JEV` |
| **`SOLVER-ROBO-P1-2`** | `Robo` | `P1` | **`LeRobot (ACT/DP)` & `OpenPI (π0-FAST)`** | `huggingface/lerobot` · `Physical-Intelligence/openpi` | 工业界主流非 JEPA 具身强守门线 |
| **`SOLVER-ROBO-P1-3`** | `Robo` | `P1` | **`DreamZero` / `NWM`** | `dreamzero0/dreamzero` · `facebookresearch/nwm` | 视频扩散世界动作模型（WAM）延迟与泛化权衡 |
| **`SOLVER-CUA-P0-1`** | `CUA` | **`P0`** | **`GUI-JEPA`** | `bcwang-sjtu/GUI-JEPA` | 无解码器候选区域条件 JEPA 快速 GUI 动作打分 |
| **`SOLVER-CUA-P0-2`** | `CUA` | **`P0`** | **`WebDreamer`** | `OSU-NLP-Group/WebDreamer` | LLM 网页状态转移世界模型前瞻规划（避删库陷阱） |
| **`SOLVER-CUA-P0-3`** | `CUA` | **`P0`** | **`UI-TARS` / `OS-Atlas`** | `bytedance/UI-TARS` · `OS-Copilot/OS-Atlas` | 原生 GUI 接地 VLM 强通过线 |
| **`SOLVER-CUA-P1-1`** | `CUA` | `P1` | **`WMA-Agents` / `MobileDreamer`** | `kyle8581/WMA-Agents` · `UITron-hub/MobileDreamer` | 文本抽象状态 / 草图世界模型 vs 连续潜空间 JEPA |
| **`SOLVER-GAME-P0-1`** | `Gaming` | **`P0`** | **`DreamerV3`** | `danijar/dreamerv3` | RSSM 离散潜状态世界模型在 3D POMDP 地牢与死锁表现 |
| **`SOLVER-GAME-P0-2`** | `Gaming` | **`P0`** | **`STORM`** | `weipu-zhang/STORM` | 随机 Transformer 世界模型高样本效率对比 |
| **`SOLVER-GAME-P0-3`** | `Gaming` | **`P0`** | **`DIAMOND`** | `eloialonso/diamond` | 像素扩散世界模型 vs 潜空间 JEPA 前瞻速度与精度 |
| **`SOLVER-GAME-P1-1`** | `Gaming` | `P1` | **`IRIS` / `iVideoGPT` / `JEPA-Anything`** | `eloialonso/iris` · `thuml/iVideoGPT` · `Gen-Verse/JEPA-Anything` | 离散 AR Token 世界模型与跨领域正交分解 JEPA |

---

## 三、召集社区贡献：12 项 `Tier 3 · Sim-Hard` 场景扩充（调用 `register_benchmark_task(..., tier="tier3_sim_hard")`）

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

## 三、召集社区攻关：面向大规模化的 JEPA 预训练基建、潜空间 RL 基建、MoE 初步探索与 `1.1B–3.8B` 扩展 TODO

> 参考实现与一行自检：[`latentlab/infra/`](../latentlab/infra/) · [`examples/07_jepa_pretrain_rl_moe_infra_todo.py`](../examples/07_jepa_pretrain_rl_moe_infra_todo.py) · [`examples/05_scale_1b_jepa_3stage_todo.py`](../examples/05_scale_1b_jepa_3stage_todo.py) · 初步机制微探针账本：[`benchmarks/v17_infra_and_moe_preliminary_probe.json`](../benchmarks/v17_infra_and_moe_preliminary_probe.json)

我们目前已完成了上述核心基建模块的**可运行参考代码与轻量机制微探针（不需要也不包含完整大规模训练，旨在抛砖引玉）**，并将大规模分布式落地拆解为清晰的社区开放 TODO：

| TODO 编号 | 基建方向 | 已开源参考模块（可直接 `--dry-run` 验证） | 初步微探针线索 & 开放大规模化目标 |
| :--- | :---: | :--- | :--- |
| **`TODO-PRE-1`** | `Pretrain Infra` | [`pretrain_infra.py`](../latentlab/infra/pretrain_infra.py) (`SpatioTemporalBlockMasker`, `AsyncEMATargetUpdater`, `DistributedIsotropyReducer`) | 在 `1,024`-token 视频 Tubelet 规模下仅编码可见上下文可提速 **`3.39×`**；跨卡带梯度 `AllGather` 解决小微批 `SIGReg` 秩饥饿。**TODO**：接入 PyTorch `FlexAttention` 变长打包与多机异步 CUDA 流 EMA。 |
| **`TODO-PRE-2`** | `Pretrain Infra` | [`pretrain_infra.py`](../latentlab/infra/pretrain_infra.py) (`LatentActionBridge` FSQ 逆动作瓶颈) | 用零参数 `FSQ` 离散潜动作瓶颈把 **`95%` 无标注视频与 `5%` 动作轨迹**统一进同一预测器批次，避免无动作视频浪费预测器算力。**TODO**：在 Ego4D/SSv2 + OXE/网页轨迹混合流上做大规模配比相变实验。 |
| **`TODO-RL-1`** | `Latent RL Infra` | [`rl_infra.py`](../latentlab/infra/rl_infra.py) (`VectorizedLatentImaginationEnv`, `LatentGRPOTrainer`, `PessimisticEnsemblePredictor`) | `2,048` 并发 GPU 驻留想象世界吞吐达 **`87.2 万步/秒`**；无 Critic 组内相对策略优化 + `<3%` 参数正交残差集成认知不确定性惩罚，在误差陷阱探针上将刷分利用从 `97.7%` 压至 `0.0%` 并净提真实回报 `+31.8%`。**TODO**：在三维双物块堆叠与弹簧门锁上大规模替代标量价值头。 |
| **`TODO-RL-2`** | `Latent RL Infra` | [`rl_infra.py`](../latentlab/infra/rl_infra.py) (`HallucinationCalibrationBuffer`) | 按真实状态与想象状态预测残差 `\|\|z_real - z_imag\|\|` 优先回放高惊奇接触帧。**TODO**：打通异步 Dyna 真实仿真采样进程与世界模型在线校准闭环。 |
| **`TODO-MOE-1`** | `MoE-JEPA (初步)` | [`moe_jepa.py`](../latentlab/infra/moe_jepa.py) (`MoEActionJEPA`: `1` 共享惯性专家 + `E` 路由工况专家, `AuxFreeTopKRouter`) | **无辅助损失动态偏置均衡**避免负载均衡梯度破坏 JEPA 潜空间几何，在多工况微探针上自发按平滑运动/刚体碰撞/UI 跳变分化路由（`JS/KL = 0.167`）；同时诚实测得小规模未融合 Python 分发存在 `2.1×` 延迟开销。**TODO**：接入 `torch._grouped_mm` / MegaBlocks 融合算子与专家并行（`EP=8/16`），扩展至 **`3.82B` 总参 / `1.14B` 激活**。 |
| **`TODO-SCALE-1`** | `Large-Scale 3-Stage` | [`scale_todo.py`](../latentlab/infra/scale_todo.py) · [`05_scale_1b_jepa_3stage_todo.py`](../examples/05_scale_1b_jepa_3stage_todo.py) | 已给出 **`Action-JEPA-1.1B-Dense`（`1.11B`，FSDP2）** 与 **`MoE-Action-JEPA-3.8B-A1.1B`（`3.82B` 总参 / `1.14B` 激活，FSDP2 + EP）** 完整规格蓝图。**TODO**：在多机集群执行 `Pretrain → HA-CALI LoRA → Pessimistic Latent-GRPO` 三阶段大规模训练，检验 `Sim-Hard` 长程堆叠（当前 `2.4%`）与三阶段网页流（`8.3%`）的规模化涌现边界。 |

此外，围绕控制算法与实时系统的更多开放课题亦欢迎认领：
- [ ] **`TODO-C1 [Parallel Infra]` 纯 GPU 物理仿真（`ManiSkill3` / `MuJoCo Warp`）零拷贝直连 `BatchedFleetJEPAPlanner`**，将 512 并发三维世界闭环推上 `>100 Hz`。
- [ ] **`TODO-C2 [Tree Search]` 静态图 `CUDAGraph` 连续动作投机树搜索（`LTT + CEM` 融合）**，解决三维门锁与多箱推扫中的连续非凸死锁。
- [ ] **`TODO-C3 [Async System 2×1]` `5 Hz` VLM 慢思考调度器 × `345 Hz` 编译态 JEPA 快控制器异步双频运行时**。
- [ ] **`TODO-D1 [Architecture]` 多假设潜空间流预测头（Latent Flow / `K`-Head `WTA`）**，消除三维遮挡与移动哨兵 POMDP 下的多模态均值模糊。
- [ ] **`TODO-D2 [Foundation]` 预训练 `V-JEPA 2 / DINOv2` + 三维 `SE(3) HA-CALI LoRA` 轻量因果微调**，在保留高语义泛化的同时提升 `Tier 3 Sim-Hard` 精细接触成功率。

---

## 四、3 步接入贡献协议（PR Checklist）

1. **一行命令查看当前三级任务表与开放 Hard 清单**：
   ```bash
   latentbench --tiers
   python examples/04_latentbench_leaderboard.py
   ```
2. **注册并评测**：调用 `register_benchmark_task(name, pillar, factory, tier="tier3_sim_hard")` 或 `register_jepa_solver(name, builder)`，锁死与对应通过线一致的数据预算，汇报 **3 个独立随机种子（`42, 123, 2026`）** 在 `Sim-Simple` 与 `Sim-Hard` 上的五维得分（`Acc / Speed / Efficiency / Robust / Overall`）。
3. **落盘原始 JSON 与 CI 自检**：将新实验结果存为 `benchmarks/` 下独立 `.json` 文件，运行 `ruff check` 与 `pytest -v tests/` 全绿即可提交 PR！
