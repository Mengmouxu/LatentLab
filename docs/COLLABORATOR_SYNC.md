# LatentDive — Collaborator Context Sync, Two-Pillar Research Agenda & Defect Tracker

> **Last Synced:** `2026-12-19` · **Version:** `v0.3.0` (`ruff 0` · `pytest 7/7` · CI template in `docs/ci-template.yml`) · **唯一主定位：** *可复现、诚实评测的 JEPA-for-Control 科学实验台与极速潜空间搜索底座*  
> **Interactive Board:** Open [`demo/collaborator_board.html`](../demo/collaborator_board.html) in any browser to filter by the **Two Research Pillars**, track **Parameter Sweeps**, claim **TODOs**, and **interactively submit new defects / critiques / sweep ideas** with one-click Markdown & GitHub Issue export.  
> **Scope Boundary:** `Minecraft / 2048 / Goal-Conditioned ARC-Ops / Snake / Breakout / CUA` 均作为验证两大命题的**标准探针环境**；`实机 OS Skydive` 与 `真实 MineRL-VPT` 明确定位为**下游插件 / 社区认领 Track**（当前为协议/dry-run 接口，不提前透支信誉）。

---

## 0. 研究总纲：两大核心方向（回答「为什么做 JEPA」与「未来 JEPA 怎么做」）

`LatentDive` 不只是堆 Demo 或刷榜，整个团队的所有实验、参数搜索与系统研发都收敛到**两个互补的大方向**：

| 研究大方向 | 核心回答的问题 | 我们已经证明了什么（v0.1 → v0.3） | 接下来重点攻克什么（v0.4 + 参数搜索） |
| :--- | :--- | :--- | :--- |
| **方向一：探索 JEPA 的定位**<br>`Track 1 · Positioning` | **为什么做 JEPA？**<br>*(Why JEPA?)* | 1. **毫秒级并行搜索护城河**：`B=128` 仅 `3.25 ms` (Micro) / `40.4 ms` (384px Macro)，比 8/50-step 同分辨率 Diffusion 快 `3.8×–23.9×`；ARC `beam 1→24` 精度 `45.0%→96.2%` 几乎**零延迟代价**。<br>2. **与 VLM 强互补（System 2 × System 1.5）**：`Qwen3.5-2B` 擅长开放英文语义（Mind2Web `85.0%`）但物理控制崩盘（ARC `2.5%`、Sokoban `0%`）；耦合 `MicroJEPA` 能量校验后英文+网格 ARC 从 **`32.5% → 92.5%`**。<br>3. **跨具身统一底座**：一套反坍塌 JEPA 框架横跨机器人 (`LIBERO`)、3D FPS (`ViZDoom`)、桌面 CUA (`Mind2Web`)、棋盘/益智游戏与第一人称 3D `MiniCraft`。 | 1. **补齐 LoRA-SFT `Qwen3.5-2B` 公平 Pareto 线**：彻底回答「SFT 后的 VLM vs JEPA 谁在哪个延迟区间赢」。<br>2. **ARC Few-Shot 3-Pair Hybrid**：把「给 `z_goal` 搜算子」升级为「System 2 归纳规则 + System 1.5 验证一致性」。<br>3. **自然语言 `z_goal` 投影 + 真实 Minecraft (VPT/MineRL) & OS Skydive 闭环**：把定位落地到真实开放世界。 |
| **方向二：分析 JEPA 现有的问题**<br>`Track 2 · Diagnosis & Evolution` | **未来 JEPA 怎么做？**<br>*(How Next-Gen JEPA?)* | 1. **坍塌机制与 L1 欺骗性实锤**：6-Variant 留一消融定位了尺度收缩（`-20 pts`）、低秩塌缩（`eRank 14.5→4.1`）、隐写水印作弊（`GT-IDM -52.5 pts`）和空间失明（`-26.3 pts`），且坍塌时 L1 反而低 `2×–3×`。<br>2. **稠密 vs 稀疏表征二象性**：纯解耦 JEPA 赢稠密全盘 `2048` (`3,772 > 1,846`)，但任务梯度 `JEPA-V` 在稀疏小物体游戏暴涨 `5.6×–23×`（Breakout/Snake/MiniCraft）。<br>3. **失败归因拆解**：ARC `H=2..5` 失败里 **`80%` 是搜索剪枝漏解**（`LTT-A*` 零重训提 `+12.5 pts`），仅 `20%` 是模型漂移；但 `2048 d=4` 暴露了随机刷块瓶颈，`Sokoban` 停滞 `45%`，`MiniCraft` 暴露单帧 POMDP 盲区。 | 1. **系统参数搜索（`S-01`~`S-06`）**：扫清 `α_task` 梯度比例、空间分辨率 `8×8→16×16`、反坍塌相变边界（`λ_vicreg`/`λ_cf`/`ema_tau`）与搜索超参（`dedup_cos`/`c_puct`）。<br>2. **随机潜空间动力学**：用 Stochastic Residual `z_eps` / Ensemble 打穿 `2048 d=4` 随机分支退化。<br>3. **时序记忆与分层规划**：`4-frame` 时序栈破 3D POMDP，`H-JEPA + Latent MCTS` 破 10+ 步多箱死锁。<br>4. **`CollapseGuard` 自动化**：把人工盯盘变成自适应正则熔断。 |

### 一句话架构共识（三层分工）
- **System 2 (`Qwen3.5` VLM)**：开放世界语言、语义意图与高层假设生成。
- **System 1.5 (`LatentDive` Anti-Collapse JEPA / `JEPA-V` / `H-JEPA` + `LTT-A*` / MCTS)**：毫秒级潜空间物理推演、状态去重搜索与候选方案能量校验。
- **Optional Renderer (`FlowDiff` / `H3-World`)**：仅在需要给人眼看高清视频时按需渲染，不放入毫秒控制环。

### 代码仓核心模块速查

| 模块 | 文件路径 | 职责 |
| :--- | :--- | :--- |
| Macro 321M Causal Predictor & MPPI | [`latentdive/models/predictor.py`](../latentdive/models/predictor.py) · [`latentdive/planner/mppi.py`](../latentdive/planner/mppi.py) | 冻结 `facebook/vjepa2-vitg-fpc64-384` + 321M 动作条件因果 Transformer + KV-Cache MPPI |
| Micro 13.9M Pixel JEPA / `JEPA-V` / `LTT-A*` | [`latentdive/models/micro_jepa.py`](../latentdive/models/micro_jepa.py) | 端到端 64×64 像素 JEPA、反坍塌正则、`task_grounded=True` (`JEPA-V` + `symlog`)、向量化 `LatentAStar-LTT` |
| 控制对照基线 (`FlowDiff` / `VQ-AR`) | [`latentdive/models/baselines.py`](../latentdive/models/baselines.py) | 同预算受控像素流扩散 (`FlowDiff-WM`) 与 KV-Cache 离散自回归 (`VQ-AR-WM`) |
| Universal Game SDK & Minecraft 接口 | [`latentdive/adapters/game_sdk.py`](../latentdive/adapters/game_sdk.py) · [`latentdive/adapters/minecraft.py`](../latentdive/adapters/minecraft.py) | `BaseGameEnv`, `GymnasiumGameBridge`, `MinecraftActionCodec`, `MineRLBridge`, `LiveMinecraftOSBridge`, `parse_vpt_jsonl` |
| 内置验证环境 | [`latentdive/envs/`](../latentdive/envs/) | `arc_agi.py`, `game2048.py`, `sokoban.py`, `minicraft3d.py`, `snake.py`, `breakout.py` |
| 顶会评估报告与 SDK 文档 | [`docs/BESTPAPER_EVALUATION.md`](BESTPAPER_EVALUATION.md) · [`docs/MINECRAFT_AND_GAMES_SDK.md`](MINECRAFT_AND_GAMES_SDK.md) | 95% CI 统计报告、6-Variant 留一消融、失败归因、噪声压测与多游戏接入文档 |

---

## 1. 严禁误述：训练来源边界矩阵（From-Scratch vs Frozen vs Zero-Shot）

> [!IMPORTANT]
> **全仓库目前 0 处做过全量 SFT（0% Full SFT）。** 合作者在写论文、汇报或对外交流时，请严格按此表区分口径。

| 模型 / 实验线 | 权重初始化与训练范式 | 监督信号来源 | 归属口径 |
| :--- | :--- | :--- | :--- |
| **`MicroJEPA` (13.9M) — Goal-Conditioned ARC-Ops** | **100% From Scratch**（随机初始化） | 基于官方 `fchollet/ARC-AGI` 网格的 12 算子目标搜索：纯自监督潜在动力学 `(img_t, a_t) → z_{t+1}` + 推理期 `L1(z, z_goal)` 树搜索（**无策略头，非官方 Few-Shot 规则归纳**） | `From Scratch · Self-Sup Dynamics` |
| **`MicroJEPA` / `JEPA-V` (13.9M) — 2048 / Sokoban / Snake / Breakout / MiniCraft3D** | **100% From Scratch**（随机初始化） | 自监督动力学 + 离线专家/随机混合轨迹上的 Policy(BC) / Value(MC-Return) / Reward 监督头（无在线 RL） | `From Scratch · Offline BC/Value` |
| **`FlowDiff-WM` (16.7M) / `VQ-AR` (15.3M) / `64.3M` 384px UNet** | **100% From Scratch**（随机初始化） | 同数据集、同像素分辨率、同优化器预算下从头训练的受控公平基线 | `From Scratch · Controlled Baseline` |
| **Macro `321M` 三域模型 (`LIBERO` / `ViZDoom` / `Mind2Web+AC`)** | **冻结预训练视觉主干 + 从头训练 Predictor** | Meta `facebook/vjepa2-vitg-fpc64-384` **100% 冻结（0 参数微调）**；321M 预测器/IDM/Policy 在 5,883 条真实轨迹上从头训 | `Frozen Backbone + Scratch Predictor` |
| **`Qwen3.5-0.8B` & `Qwen3.5-2B` VLM** | **预训练权重纯 Zero-Shot（未做任何 SFT/LoRA）** | 仅使用干净 System Prompt 直接推理；在 `Hybrid` 实验中作为零样本候选提议器接入 `MicroJEPA`（**补 LoRA-SFT 见 `D-01` / `S-06`**） | `Pretrained Zero-Shot (No SFT)` |

---

## 2. 已验证实验总进度（按两大研究方向归类）

所有数字均来自 4× NVIDIA H200 (BF16) 实测，原始 JSON 全部落在 [`benchmarks/`](../benchmarks/)。

### 方向一成果：JEPA 的生态定位与互补边界（Why JEPA?）

#### 2.1 Real 384px 三域主实验（`321M` Causal Predictor + 冻结 `V-JEPA 2`）

| 领域（Strict Held-Out Test, 1,454 eps） | 1-Step vs Copy | 3-Step Rollout Gain | IDM Acc / MAE | Policy Acc / MAE | Reactive FPS | KV-MPPI (`K=128`) | MPPI Gain | Raw JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Robotics (`LIBERO`)** | `+10.9%` | `+13.5%` | `0.183` MAE | `0.162` MAE | `2,085 FPS` | `606.5 ms` | `+17.1%` | [`results_4xh200.json`](../benchmarks/results_4xh200.json) |
| **3D FPS (`ViZDoom`)** | `+19.9%` | `+24.1%` | `50.4%` (`0.197`) | `41.5%` (`0.211`) | `2,098 FPS` | `199.2 ms` | `+2.8%` | [`results_4xh200.json`](../benchmarks/results_4xh200.json) |
| **Desktop CUA (`Mind2Web+AC`)** | `+11.1%` | `+18.1%` | **`80.3%`** (`0.151`) | **`78.0%`** (`0.152`) | **`2,097 FPS`** (`0.48 ms`) | `398.3 ms` | `+17.5%` | [`results_4xh200.json`](../benchmarks/results_4xh200.json) |

#### 2.2 四世界 × 四范式受控擂台（4× H200, BF16）

| Benchmark | **JEPA (`LatentDive`)** | **Flow-Diffusion (16.7M)** | **VQ-AR GPT (15.3M)** | **`Qwen3.5-2B` (Zero-Shot)** | **`Qwen3.5 × JEPA` Hybrid** | Raw JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ARC-AGI** (80 unseen) | **`96.2%` @ `30.7 ms`** (`B=128`: `3.25 ms`) | `91.2%` @ `336 ms` (`11×` 慢, `32.9 dB`) | `67.5%` @ `996 ms` (`34×` 慢) | `2.5%` vis / `32.5%` +Eng (`496 ms`) | **`92.5%`** (`53.8%` 0-fallback, `99.4%` cell) | [`showdown_jepa_scaling.json`](../benchmarks/showdown_jepa_scaling.json), [`showdown_qwen35_2b_hybrid.json`](../benchmarks/showdown_qwen35_2b_hybrid.json) |
| **2048** (15 unseen seeds `10000..10014`) | `3,548–3,772` d=3 (`14.2–15.1 ms`, 30局均值 `3,672`, 峰值 `10,172`/`1024`块) | **`5,178` d=2** (`31.8 ms`) → **d=3 掉到 `4,436`** (`65.9 ms`, `4.4×` 慢) | `2,981` d=2 (`267 ms`) | `1,090` (`191 ms`) | — | [`showdown_2048_all.json`](../benchmarks/showdown_2048_all.json), [`results_tiny_2048.json`](../benchmarks/results_tiny_2048.json) |
| **Sokoban** (40–60 unseen 7×7) | **`42.5%–48.3%`** (`3.7–19.7 ms`) | `37.5%` (`36.0 ms`) | `0.0%` (`154 ms`) | `0.0%` (`197 ms`) | — | [`showdown_sokoban_all.json`](../benchmarks/showdown_sokoban_all.json), [`results_tiny_sokoban.json`](../benchmarks/results_tiny_sokoban.json) |
| **Real 384px CUA (`Mind2Web`)** | `80.3%` IDM / `78.0%` Pol @ **`0.48 ms`** (`B=128`: `40.4 ms`) | `B=128` 384px Diff: `154–964 ms` (`3.8–23.9×` 慢) | `~111 ms` / step | **`85.0%`** (+Eng) @ `205 ms` (`430×` 慢) | 430× 提速 Sys-1 + 语义 Sys-2 | [`showdown_scaling_and_384px.json`](../benchmarks/showdown_scaling_and_384px.json), [`showdown_qwen35_multidomain.json`](../benchmarks/showdown_qwen35_multidomain.json) |

### 方向二成果：JEPA 现有问题解剖与初步破局（How Next-Gen JEPA?）

| 诊断与破局研究 | 核心实测发现 | Raw JSON |
| :--- | :--- | :--- |
| **6-Variant 留一反坍塌消融** | `full_jepa`: **`90.0% ±6.6`** Beam-24, `90.0%` GT-IDM, `eRank=14.5`, `min_std=0.0895`, `CF=4.36`。<br>• 去 `VICReg+SIGReg` → **`70.0%`** (`-20.0` pts), `min_std -3.5×`, L1 欺骗性降到 `0.0677`<br>• 去 `EMA Target` → **`80.0%`** (`-10.0` pts), **`eRank=4.1` (`-3.5×`)**, L1 欺骗性降到 `0.0430`<br>• 去 `Decoupled GT-IDM` → **`Val GT-IDM 37.5%` (`-52.5` pts)**（隐写水印作弊实锤）<br>• 去 `Spatial 2D ConvPool` → `Val GT-IDM 63.7%` (`-26.3` pts) | [`ablations_group_A.json`](../benchmarks/ablations_group_A.json), [`ablations_group_B.json`](../benchmarks/ablations_group_B.json) |
| **多步交叉点 (`H=1..5`) + 失败归因** | `H=3`: JEPA **`90.0%`** > FlowDiff `85.0%` > VQ-AR `70.0%`；`H=4`: JEPA **`87.5%`** (`49.7 ms`) > FlowDiff `75.0%` (`371 ms`) > VQ-AR `55.0%` (`972 ms`)。<br>160 题 (`H=2..5`) 的 25 个失败样本中：**`80%` (`20/25`) 是 `beam_pruning_miss`**，仅 **`20%` (`5/25`) 是 `model_rollout_drift`**。 | [`stress_horizon_and_taxonomy.json`](../benchmarks/stress_horizon_and_taxonomy.json) |
| **噪声压测 (`σ=0.00→0.60`)** | 离散 `VQ-AR` 崩盘 (`67.5% → 1.7%–8.3%`)；**诚实发现**：连续 `FlowDiff-WM` 凭 L2 条件均值去噪竟与 `JEPA` 打平（`81.7–83.3%` vs `81.7–83.3%`；`σ=0.60` 时 `55.0%` vs `56.7%`），只是慢 `11×`。 | [`stress_visual_entropy.json`](../benchmarks/stress_visual_entropy.json) |
| **v0.3 `LatentAStar-LTT`** | 零重训向量化 GPU 潜空间置换表：**ARC `H=5` 从 `62.5% → 75.0%` (`+12.5` pts)**，剪枝 `14.6%` 重复态，`H=1` 提速 `5.4×` (`48.2→8.9 ms`)。 | [`v03_search_innovations.json`](../benchmarks/v03_search_innovations.json) |
| **v0.3 `JEPA-V` 与稠密/稀疏二象性** | 稀疏小物体游戏暴涨：**Breakout `0.59 → 13.69` (`23×`)**、**Snake `6.52 → 36.26` (`5.6×`, `75×` Random)**、**3D MiniCraft `-0.40 → 2.61` (`+65%` vs Random, 无小地图 `2.55`)**；但在稠密全盘 **2048** 上 `JEPA-V` 反降为 `1,846`（不如 Detached `3,772`），`d=4` 降为 `3,461`。 | [`v03_game_breakout.json`](../benchmarks/v03_game_breakout.json), [`v03_game_snake.json`](../benchmarks/v03_game_snake.json), [`v03_game_minicraft.json`](../benchmarks/v03_game_minicraft.json), [`v03_jepa_v_2048.json`](../benchmarks/v03_jepa_v_2048.json) |

---

## 3. 参数搜索与系统扫描矩阵（Parameter Search & Sweep Matrix）

为了科学回答「为什么做 JEPA」与「未来 JEPA 怎么做」，我们将**已完成扫描**和**v0.4 必须补齐的 6 组核心参数搜索（`S-01`~`S-06`）**集中管理（也可在 [`demo/collaborator_board.html`](../demo/collaborator_board.html) 的 **「参数搜索矩阵」** 标签页里直接更新状态、记录最优参数或新增扫描）。

### 3.1 已完成的参数扫描（Baseline Sweeps · Done）

| 扫描项 | 所属方向 | 扫描空间 | 核心结论与最优设置 | Raw JSON |
| :--- | :---: | :--- | :--- | :--- |
| **推理搜索宽度 `beam_width` 扫描** | 方向一 | `beam ∈ {1, 2, 4, 8, 16, 24}` (ARC) | `45.0% → 96.2%`，单题延迟稳定 `~29 ms` 几乎零代价 | [`showdown_jepa_scaling.json`](../benchmarks/showdown_jepa_scaling.json) |
| **并行批量 `B` 与分辨率延迟扫描** | 方向一 | `B ∈ {1, 8, 32, 64, 128}` @ `64px` & `384px` | `64px B=128: 3.25 ms`；`384px B=128: 40.4 ms` vs Diff `154–964 ms` | [`showdown_batch_scaling.json`](../benchmarks/showdown_batch_scaling.json), [`showdown_scaling_and_384px.json`](../benchmarks/showdown_scaling_and_384px.json) |
| **规划深度 `d` & 步长 `H` 扫描** | 方向一/二 | 2048 `d ∈ {1, 2, 3, 4}`; Sokoban `d ∈ {3, 4}`; ARC `H ∈ {1..5}` | 2048 在 `d=3` 达峰 (`3,772`)、`d=4` 退化 (`3,461`)；ARC `H≥3` JEPA 反超 Diffusion | [`v03_search_innovations.json`](../benchmarks/v03_search_innovations.json), [`stress_horizon_and_taxonomy.json`](../benchmarks/stress_horizon_and_taxonomy.json) |
| **表征解耦开关 `task_grounded` & `noop_cos`** | 方向二 | `task_grounded ∈ {False, True}`; `noop_cos ∈ {0.995, 1.01}` | 暴露稠密 (`False` 胜) vs 稀疏 (`True` 胜 `5.6×–23×`) 二象性；动作反射游戏需禁用 `noop_cos` | [`v02_detached_breakout.json`](../benchmarks/v02_detached_breakout.json), [`v03_game_breakout.json`](../benchmarks/v03_game_breakout.json) |

### 3.2 v0.4 核心待跑参数搜索队列（Planned Parameter Sweeps · `S-01`~`S-06`）

| ID | 所属方向 | 搜索旋钮与网格（Search Grid） | 回答的核心科学问题 | 验收指标 & 算力 | 状态 / Owner |
| :---: | :---: | :--- | :--- | :--- | :---: |
| **`S-01`** | **方向二**<br>剖析问题 | **任务梯度缩放 `α_task` × 空间网格分辨率**<br>`α_task ∈ {0.0, 0.05, 0.1, 0.25, 0.5, 1.0}`<br>`grid ∈ {8×8, 12×12, 16×16}`, `d_latent ∈ {256, 512, 768}` | 能否找到单一连续甜点区，同时打破 **2048 vs Breakout 稠密/稀疏二象性** 并追平 `FlowDiff d=2 (5,178)`？ | 2048 ≥ `4,800` 且 Breakout ≥ `13.5` · `2× H200 (6h)` | `Planned` · *Unassigned* |
| **`S-02`** | **方向二**<br>剖析问题 | **反坍塌正则相变边界扫描**<br>`λ_vicreg ∈ {0.1, 0.5, 1.0, 2.5, 5.0}`<br>`λ_cf ∈ {0.0, 0.2, 0.5, 1.5}` · `ema_tau ∈ {0.95, 0.99, 0.996, 0.999}` | 画出 `eRank` / `min_std` / `Val GT-IDM` 的精确相变热力图，为 `CollapseGuard` 自适应调度提供理论安全区间。 | 跨 ARC / 2048 / CUA 零坍塌默认参数集 · `4× H200 (4h)` | `Planned` · *Unassigned* |
| **`S-03`** | **方向二**<br>剖析问题 | **随机动力学 `z_eps` 采样数 & 集成规模**<br>`K_samples ∈ {1, 2, 4, 8}`, `stoch_dim ∈ {0, 16, 32, 64}`, `beta_kl ∈ {1e-3, 1e-2, 5e-2}` | 解决 `2048 d=4` 规划退化（`3,772 → 3,461`），验证随机分支 Expectimax 能否让 `d=4` 严格超越 `d=3` 冲击 `5,000+`。 | 2048 `d=4 > d=3` 且延迟 `< 35 ms` · `1× H200 (5h)` | `Planned` · *Unassigned* |
| **`S-04`** | **方向二**<br>剖析问题 | **长程搜索与置换表超参扫描**<br>`dedup_cos ∈ {0.980, 0.988, 0.992, 0.996, 0.999}`<br>`beam ∈ {24, 48, 96}` · MCTS `c_puct ∈ {0.5, 1.0, 2.0}`, `n_sim ∈ {64, 128, 256}` | 压榨 `LTT-A*` 与 `H-JEPA + MCTS` 在 ARC `H=5..8` 和 Sokoban 10+ 步死锁上的最优计算效率边界。 | ARC `H=5 ≥ 85%`, Sokoban `≥ 70%` · `2× H200 (4h)` | `Planned` · *Unassigned* |
| **`S-05`** | **方向二**<br>剖析问题 | **POMDP 时序上下文长度扫描**<br>`n_frames ∈ {1, 2, 4, 8}` · `temporal_arch ∈ {FrameStack, CausalAttn, GRU}` | 量化时序记忆对第一人称 3D `MiniCraft`（无小地图）与 `ViZDoom` 的净收益与延迟开销。 | `MiniCraft nomap` 净分 `2.55 → 6.0+` @ `>50 FPS` · `1× H200 (4h)` | `Planned` · *Unassigned* |
| **`S-06`** | **方向一**<br>探索定位 | **`Qwen3.5-2B` LoRA-SFT × Hybrid 路由前沿扫描**<br>`lora_r ∈ {0(ZS), 8, 16, 32}`, `top_k_proposals ∈ {1, 3, 5, 10}`, `τ_verify ∈ {0.05..0.30}` | 画出公平的 `SFT VLM` vs `JEPA` vs `Hybrid` 精度-延迟 Pareto 曲线，硬核回答「什么时候该调 VLM、什么时候全交给 JEPA」。 | 完整 4 域 Pareto 图表（可直接进论文 Fig 2） · `4× H200 (8h)` | `Planned` · *Unassigned* |

---

## 4. 已知缺陷、短板与开放质疑登记簿（`D-01` ~ `D-12`）

> **协作提示：** 欢迎直接打开 **[交互式缺陷与参数看板 `demo/collaborator_board.html`](../demo/collaborator_board.html)** 按方向筛选、添加新缺陷/评论/投票，然后一键复制 Markdown 或提交 [GitHub Issue](../.github/ISSUE_TEMPLATE/defect_or_gap.md)。

| ID | 方向 | 严重度 | 类别 | 缺陷 / 质疑摘要 | 现象与实测证据 | 关联参数搜索 | 状态 | Owner |
| :---: | :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| **`D-01`** | **方向一**<br>定位 | `P0` | 评测公平性 | **缺少 LoRA-SFT 后的 `Qwen3.5-2B` 公平对比基线** | 当前 `Qwen3.5-2B` 仅纯 Zero-Shot（ARC `32.5%`, 2048 `1,090`, Sokoban `0%`），审稿人必问「同数据 SFT 后 VLM vs JEPA 的 Pareto 边界在哪？」(`showdown_qwen35_multidomain.json`) | `S-06` | `Open` | *Unassigned* |
| **`D-02`** | **方向一**<br>定位 | `P0` | 范式定位 | **ARC-Ops 评测暂非官方 ARC Prize Few-Shot 3-Pair 规则归纳** | 当前 `Goal-Conditioned ARC-Ops` 给定 `z_goal` 测 12 算子组合搜索（`96.2%` / `H=5: 75.0%`），对外必须诚实标注，并升级为「Sys-2 `Qwen3.5` 从 3 pair 猜规则 + Sys-1.5 `MicroJEPA` 验证潜空间一致性」(`run_tiny_benchmarks.py`) | `S-06` | `Open` | *Unassigned* |
| **`D-03`** | **方向二**<br>问题 | `P0` | 算法/表征 | **2048 清晰数字精度落后 `FlowDiff d=2`，且 `JEPA-V` 反退化** | `FlowDiff d=2` 拿到 `5,178`，Detached JEPA d=3 为 `3,772`，而 `JEPA-V` 跌到 `1,846`（与 Breakout `23×` / Snake `5.6×` 形成尖锐二象性）(`showdown_2048_all.json`, `v03_jepa_v_2048.json`) | `S-01` | `Open` | *Unassigned* |
| **`D-04`** | **方向二**<br>问题 | `P1` | 搜索/随机性 | **2048 `d=4` 规划退化：确定性 Rollout 无法建模随机刷块** | 树深 `d=3 → d=4` 时 15 局均分从 `3,772 → 3,461` (`v03_search_innovations.json`)；单点确定性预测在随机出块处产生均值偏移 | `S-03` | `Open` | *Unassigned* |
| **`D-05`** | **方向二**<br>问题 | `P1` | 3D/POMDP | **MiniCraft3D 单帧编码器缺乏时序记忆（POMDP 盲区）** | 无小地图 3D 视角净分仅 `2.55` (`v03_minicraft_nomap_pomdp.json`)，转身即忘身后矿石与路线，必须引入多帧时序上下文 | `S-05` | `Open` | *Unassigned* |
| **`D-06`** | **方向二**<br>问题 | `P1` | 长程规划 | **Sokoban 卡在 `45%`：10+ 步多箱死锁搜不穿** | `d=3` 与 `d=4` 均为 `45.0%` (`v03_search_innovations.json`)；贪心 L1 启发式易推箱入角死锁，需 `H-JEPA` + Latent MCTS | `S-04` | `Open` | *Unassigned* |
| **`D-07`** | **方向一**<br>定位 | `P1` | 真实系统/MC | **真实 OS Skydive 驱动 & 真实 MineRL/VPT 尚未端到端闭环** | `MinecraftActionCodec` / `MineRLBridge` / `LiveMinecraftOSBridge` 协议已完成 (`adapters/minecraft.py`)，但尚未在真实 Java MC 或桌面 OS 跑通实机录屏闭环 | — | `Open` | *Unassigned* |
| **`D-08`** | **方向一**<br>定位 | `P2` | 统计显著性 | **消融与多步评测仍为单随机种子，部分 95% CI 偏宽** | 6-Variant 消融（40 题/组）与 `H=1..5` 目前单训练种子，95% CI 宽 `±6.6% ~ ±15.1%` (`ablations_group_A/B.json`)，需补 3-seed | — | `Open` | *Unassigned* |
| **`D-09`** | **方向二**<br>问题 | `P2` | 训练稳定性 | **反坍塌超参需人工盯盘，缺少自动坍塌熔断/自适应权重** | 不同领域对 `VICReg`/`CF-Margin`/`noop_cos` 敏感，缺乏相变安全区间与内置 `CollapseGuard` 自动调节 | `S-02` | `Open` | *Unassigned* |
| **`D-10`** | **方向一**<br>定位 | `P1` | 交互模态 | **缺少自然语言/语音指令到 `z_goal` 的通用投影适配器** | 当前 `Qwen3.5 × JEPA` 仅在 ARC 离散算子验证；桌面 CUA 与 MC 需轻量 `SigLIP / Qwen → V-JEPA 2 z_goal` 桥接支持语言驱动 MPPI | `S-06` | `Open` | *Unassigned* |
| **`D-11`** | **方向二**<br>问题 | `P1` | 参数搜索 | **缺少 `α_task` 连续插值与空间分辨率 (`8×8→16×16`) 参数搜索** | 目前只测了 `α_task ∈ {0.0, 1.0}` 两个极端点和单一 `8×8` 空间图，尚未定位精细数字识别瓶颈究竟来自梯度耦合还是空间压缩率 | `S-01` | `Open` | *Unassigned* |
| **`D-12`** | **方向二**<br>问题 | `P2` | 参数搜索 | **缺少反坍塌正则相变图谱 (`λ_vicreg` × `λ_cf` × `ema_tau`)** | 留一消融只验证了开关（on/off），未扫出跨游戏通用的默认超参甜点区，新合作者换新环境容易踩坑 | `S-02` | `Open` | *Unassigned* |

---

## 5. 优先级化 Collaborator TODO 路线图（按两大方向 + 参数搜索组织）

### 方向一 · 探索 JEPA 的定位（回答「为什么做 JEPA？」）
- [ ] **`T-01`** `[P0 · S-06]` 跑 `Qwen3.5-2B` LoRA-SFT 参数搜索（`r ∈ {0,8,16,32}`）与 Hybrid 路由阈值扫描，绘制 4 域 `SFT VLM` vs `JEPA` vs `Hybrid` 精度-延迟 Pareto 曲线 · *Est: 1.5d · 4× H200 · Owner: —*
- [ ] **`T-02`** `[P0]` 实现 **ARC Few-Shot 3-Pair Hybrid**：`Qwen3.5` 从 3 pair 归纳规则程序，`MicroJEPA` 用潜空间一致性打分校验 · *Est: 2d · 1× H200 · Owner: —*
- [ ] **`T-03`** `[P0]` 补跑 3-seed 核心留一消融 + `H=1..5` Paired Bootstrap 检验，更新 [`docs/BESTPAPER_EVALUATION.md`](BESTPAPER_EVALUATION.md) · *Est: 0.5d · 4× H200 · Owner: —*
- [ ] **`T-04`** `[P1]` 训练 `SigLIP / Qwen → V-JEPA 2 z_goal` 语言目标投影层，跑通自然语言目标驱动的 384px Mind2Web MPPI · *Est: 2d · 2× H200 · Owner: —*
- [ ] **`T-05`** `[P2]` 下载 OpenAI VPT / `MineRL` 真实 Minecraft 轨迹微调 `321M` Macro JEPA，并接入 `PipeWire`/`ScreenCaptureKit`/`DXGI` 跑通实机 Skydive 演示 · *Est: 3d · 4× H200 · Owner: —*
- [ ] **`T-06`** `[P2]` 整理公开开源发布包（HuggingFace Checkpoints + 一键复现 Docker/Colab + 更新版 Blog/Paper） · *Est: 1d · Local · Owner: —*

### 方向二 · 分析 JEPA 现有的问题（回答「未来 JEPA 怎么做？」）
- [ ] **`T-07`** `[P0 · S-01]` 执行 **`α_task × 空间分辨率 (8×8→16×16)` 系统参数搜索**：打通 2048 稠密数字精度与 Breakout/Snake 稀疏小物体的二象性权衡 · *Est: 1.5d · 2× H200 · Owner: —*
- [ ] **`T-08`** `[P1 · S-03]` 实现 **Stochastic Latent Predictor**（`z_eps` Residual / Latent Ensemble）并扫采样数 `K ∈ {1,2,4,8}`，修复 `2048 d=4` 规划退化冲 `5,000+` · *Est: 2d · 1× H200 · Owner: —*
- [ ] **`T-09`** `[P1 · S-05]` 实现 **Multi-Frame Temporal MicroJEPA** 并扫 `n_frames ∈ {1,2,4,8}`（FrameStack vs GRU vs CausalAttn），打穿 `MiniCraft3D` 无小地图 POMDP · *Est: 1.5d · 1× H200 · Owner: —*
- [ ] **`T-10`** `[P1 · S-04]` 实现 **`H-JEPA` + Latent MCTS (PUCT)** 并扫 `dedup_cos` / `c_puct` / `n_sim`，打穿 Sokoban 10+ 步死锁（目标 `45% → 75%+`）与 ARC `H=6..8` · *Est: 3d · 2× H200 · Owner: —*
- [ ] **`T-11`** `[P1 · S-02]` 执行 **反坍塌正则相变网格搜索**（`λ_vicreg × λ_cf × ema_tau`），画出跨环境零坍塌安全相图 · *Est: 1d · 4× H200 · Owner: —*
- [ ] **`T-12`** `[P2]` 基于 `S-02` 相图实现 `CollapseGuard` 自动诊断回调与自适应正则调度器（写入 `latentdive/models/micro_jepa.py` & `scripts/train_ddp.py`） · *Est: 1d · 1× GPU · Owner: —*

---

## 6. 最小复现命令 & 交互式协作指南

```bash
# 1. 安装与单元测试（7/7 PASSED）
cd LatentDive && pip install -e ".[dev,bench]" && pytest -v tests/test_latentdive.py

# 2. 核心评测一键复现（微模型仅需 <4 GB VRAM）
python scripts/run_tiny_benchmarks.py --task arc
python scripts/run_paradigm_showdown.py --mode flow
python scripts/run_vlm_jepa_hybrid.py --vlm Qwen/Qwen3.5-2B --n-tasks 80
python scripts/run_bestpaper_ablations.py --group A
python scripts/run_bestpaper_ablations.py --group B
python scripts/run_entropy_and_horizon.py --mode horizon
python scripts/run_v03_innovations.py --mode all
```

### 合作者如何交互式补充缺陷 / 参数搜索建议
1. **交互式网页看板（最推荐）**：打开 [`demo/collaborator_board.html`](../demo/collaborator_board.html)
   - 选择 **方向一（Why JEPA）** 或 **方向二（How Next-Gen JEPA）** 直接提交新缺陷、评论、投票，或在 **「参数搜索矩阵」** 里新增/认领超参扫描实验并记录最优超参。
   - 点顶部 **「复制同步 Markdown」** 即可一键生成含最新缺陷、参数搜索进度和 TODO 的 Markdown 贴入本文档；点 **「发 GitHub Issue ↗」** 自动预填 Issue；点 **「导出/合并 JSON」** 可团队无损合并快照。
2. **GitHub Issue 模板**：在仓库 Issues 页选择 [`Defect / Experimental Gap / Critique`](../.github/ISSUE_TEMPLATE/defect_or_gap.md) 提交。
3. **直接提 PR**：在 §3 / §4 / §5 对应表格中认领 `Owner` 或顺延追加条目即可。
