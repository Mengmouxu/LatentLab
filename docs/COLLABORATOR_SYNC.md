# LatentDive — Collaborator Context Sync, Experiment Ledger & Defect Tracker

> **Last Synced:** `2026-12-18` · **Commit:** `2cb2d61` (`v0.2.0-beta` + `v0.3` innovations) · **Tests:** `7/7 pytest passing`  
> **Interactive Defect & TODO Board:** Open [`demo/collaborator_board.html`](../demo/collaborator_board.html) in any browser to filter progress, claim TODOs, **interactively log new defects/critiques**, and export Markdown or pre-filled GitHub Issues in one click.

---

## 0. 3-Minute Context Alignment (项目北极星与架构共识)

**我们在做什么：**  
`LatentDive` 不只是做一个"炫酷的 JEPA Demo"，而是要在受控、公平的多域实验里**替 JEPA 找到真正的生态位与出路**——验证它在速度、并行潜空间搜索上的真实优势，同时毫不回避它当前的短板。

**当前已验证的核心论点（Core Thesis）：**
1. **JEPA 是目前最快、潜空间并行搜索吞吐最强的物理推演引擎（System 1.5）**：在 4× H200 (BF16) 上，`MicroJEPA (13.9M)` 单次并行展开 `B=128` 分支仅 `3.25 ms`（`39,357 rollouts/s`），`321M` 384px `V-JEPA 2` Predictor 展开 `B=128` 仅 `40.4 ms`（比 8/50-step 同分辨率 Diffusion 快 `3.8×–23.9×`）。
2. **原生 JEPA 极易坍塌，必须配完整反坍塌套件**：我们用 6 组严格留一消融证明了 `VICReg+SIGReg`、`EMA Target`、`Decoupled GT-IDM` 和 `Spatial 2D ConvPool` 缺一不可——且原始 Step-1 L1 loss 会在坍塌时*下降 2×–3×*，单独看 L1 会被严重误导。
3. **JEPA 的终局不是取代 VLM 或 Diffusion，而是三层互补架构**：
   - **System 2 (`Qwen3.5` VLM)**：开放世界语言、语义意图理解（如 Mind2Web 英文指令 `85.0%`）。
   - **System 1.5 (`LatentDive` Anti-Collapse JEPA / `JEPA-V` / `LTT-A*`)**：毫秒级物理推演、状态去重搜索与候选方案能量校验（如 `Qwen3.5-2B × MicroJEPA` 让英文+网格 ARC 从 `32.5% → 53.8% → 92.5%`）。
   - **Optional Renderer (`FlowDiff` / `H3-World`)**：仅在需要给人类看高清视频时按需解码，不塞进控制闭环。

### 代码仓核心模块速查

| 模块 | 文件路径 | 职责 |
| :--- | :--- | :--- |
| Macro 321M Causal Predictor & MPPI | [`latentdive/models/predictor.py`](../latentdive/models/predictor.py) · [`latentdive/planner/mppi.py`](../latentdive/planner/mppi.py) | 冻结 `facebook/vjepa2-vitg-fpc64-384` + 321M 动作条件因果 Transformer + KV-Cache MPPI |
| Micro 13.9M Pixel JEPA / `JEPA-V` / `LTT-A*` | [`latentdive/models/micro_jepa.py`](../latentdive/models/micro_jepa.py) | 端到端 64×64 像素 JEPA、反坍塌正则、`task_grounded=True` (`JEPA-V` + `symlog`)、向量化 `LatentAStar-LTT` |
| Universal Game SDK | [`latentdive/adapters/game_sdk.py`](../latentdive/adapters/game_sdk.py) | `BaseGameEnv`, `GymnasiumGameBridge`, `UniversalJEPAGameAgent`（任意游戏几行接入） |
| Minecraft (MC) 接口 | [`latentdive/adapters/minecraft.py`](../latentdive/adapters/minecraft.py) | `MinecraftAction`, `MinecraftActionCodec`, `MineRLBridge`, `LiveMinecraftOSBridge`, `parse_vpt_jsonl` |
| 内置验证环境 | [`latentdive/envs/`](../latentdive/envs/) | `minicraft3d.py` (第一人称 DDA 3D 体素光线投射), `snake.py`, `breakout.py` |
| 核心评测文档 | [`docs/BESTPAPER_EVALUATION.md`](BESTPAPER_EVALUATION.md) / [`docs/MINECRAFT_AND_GAMES_SDK.md`](MINECRAFT_AND_GAMES_SDK.md) | 顶会标准统计报告（95% CI、留一消融、失败归因、噪声压测）+ SDK 文档 |

---

## 1. 严禁误述：训练来源边界矩阵（From-Scratch vs Frozen vs Zero-Shot）

> [!IMPORTANT]
> **全仓库目前没有任何一组实验做了全量 SFT（0% Full SFT）。** 合作者在写论文、做 Slides 或对外交流时，请严格按此表区分口径，避免审稿人或读者误解公平性。

| 模型 / 实验线 | 权重初始化与训练范式 | 监督信号来源 | 状态分类 |
| :--- | :--- | :--- | :--- |
| **`MicroJEPA` (13.9M) — ARC-AGI 搜索** | **100% From Scratch**（随机初始化） | 纯自监督潜在动力学（`(img_t, a_t) → z_{t+1}`）+ 推理期 `L1(z, z_goal)` 树搜索（**无策略头**） | `From Scratch · Self-Sup Dynamics` |
| **`MicroJEPA` / `JEPA-V` (13.9M) — 2048 / Sokoban / Snake / Breakout / MiniCraft3D** | **100% From Scratch**（随机初始化） | 自监督动力学 + 离线专家/随机混合轨迹上的 Policy(BC) / Value(MC-Return) / Reward 监督头（无在线 RL） | `From Scratch · Offline BC/Value` |
| **`FlowDiff-WM` (16.7M) & `VQ-AR` (15.3M) & `64.3M` 384px UNet** | **100% From Scratch**（随机初始化） | 同数据集、同像素分辨率、同优化器预算下从头训练的公平对照基线 | `From Scratch · Controlled Baseline` |
| **Macro `321M` 三域模型 (`LIBERO` / `ViZDoom` / `Mind2Web+AC`)** | **冻结预训练视觉主干 + 从头训练 Predictor** | Meta `facebook/vjepa2-vitg-fpc64-384` **100% 冻结（0 参数微调）**；321M 动作预测器/IDM/Policy 在 5,883 条真实轨迹上从头训练 | `Frozen Backbone + Scratch Predictor` |
| **`Qwen3.5-0.8B` & `Qwen3.5-2B` VLM** | **预训练权重纯 Zero-Shot（未做任何 SFT/LoRA）** | 仅使用干净 System Prompt 直接推理；在 `Hybrid` 实验中作为零样本候选提议器接入 `MicroJEPA` | `Pretrained Zero-Shot (No SFT)` |

---

## 2. 已验证实验总进度账本（v0.1 → v0.2 → v0.3）

所有数字均来自 4× NVIDIA H200 (BF16) 实测，原始日志全部落在 [`benchmarks/`](../benchmarks/)。

### 2.1 Real 384px 三域主实验（`321M` Causal Predictor + 冻结 `V-JEPA 2`）

| 领域（Strict Held-Out Test, 1,454 eps） | 1-Step vs Copy | 3-Step Rollout Gain | IDM Acc / MAE | Policy Acc / MAE | Reactive FPS | KV-MPPI (`K=128`) | MPPI Gain | Raw JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Robotics (`LIBERO`)** | `+10.9%` | `+13.5%` | `0.183` MAE | `0.162` MAE | `2,085 FPS` | `606.5 ms` | `+17.1%` | [`results_4xh200.json`](../benchmarks/results_4xh200.json) |
| **3D FPS (`ViZDoom`)** | `+19.9%` | `+24.1%` | `50.4%` (`0.197`) | `41.5%` (`0.211`) | `2,098 FPS` | `199.2 ms` | `+2.8%` | [`results_4xh200.json`](../benchmarks/results_4xh200.json) |
| **Desktop CUA (`Mind2Web+AC`)** | `+11.1%` | `+18.1%` | **`80.3%`** (`0.151`) | **`78.0%`** (`0.152`) | **`2,097 FPS`** | `398.3 ms` | `+17.5%` | [`results_4xh200.json`](../benchmarks/results_4xh200.json) |

### 2.2 四世界 × 四范式公平擂台（4× H200, BF16）

| Benchmark | **JEPA (`LatentDive`)** | **Flow-Diffusion (16.7M)** | **VQ-AR GPT (15.3M)** | **`Qwen3.5-2B` (Zero-Shot)** | **`Qwen3.5 × JEPA` Hybrid** | Raw JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ARC-AGI** (80 unseen) | **`96.2%` @ `30.7 ms`** (`B=128`: `3.25 ms`) | `91.2%` @ `336 ms` (`11×` 慢, `32.9 dB`) | `67.5%` @ `996 ms` (`34×` 慢) | `2.5%` vis / `32.5%` +Eng (`496 ms`) | **`92.5%`** (`53.8%` 0-fallback, `99.4%` cell) | [`showdown_jepa_scaling.json`](../benchmarks/showdown_jepa_scaling.json), [`showdown_qwen35_2b_hybrid.json`](../benchmarks/showdown_qwen35_2b_hybrid.json) |
| **2048** (15 unseen seeds `10000..10014`) | `3,548–3,772` d=3 (`14.2–15.1 ms`, 30局均值 `3,672`, 峰值 `10,172`/`1024`块) | **`5,178` d=2** (`31.8 ms`) → **d=3 掉到 `4,436`** (`65.9 ms`, `4.4×` 慢) | `2,981` d=2 (`267 ms`) | `1,090` (`191 ms`) | — | [`showdown_2048_all.json`](../benchmarks/showdown_2048_all.json), [`results_tiny_2048.json`](../benchmarks/results_tiny_2048.json) |
| **Sokoban** (40–60 unseen 7×7) | **`42.5%–48.3%`** (`3.7–19.7 ms`) | `37.5%` (`36.0 ms`) | `0.0%` (`154 ms`) | `0.0%` (`197 ms`) | — | [`showdown_sokoban_all.json`](../benchmarks/showdown_sokoban_all.json), [`results_tiny_sokoban.json`](../benchmarks/results_tiny_sokoban.json) |
| **Real 384px CUA (`Mind2Web`)** | `80.3%` IDM / `78.0%` Pol @ **`0.48 ms`** (`B=128`: `40.4 ms`) | `B=128` 384px Diff: `154–964 ms` (`3.8–23.9×` 慢) | `~111 ms` / step | **`85.0%`** (+Eng) @ `205 ms` (`430×` 慢) | 430× 提速 Sys-1 + 语义 Sys-2 | [`showdown_scaling_and_384px.json`](../benchmarks/showdown_scaling_and_384px.json), [`showdown_qwen35_multidomain.json`](../benchmarks/showdown_qwen35_multidomain.json) |

### 2.3 Best-Paper 诊断实验（留一消融 · 多步交叉点 · 失败归因 · 噪声压测）

| 诊断研究 | 核心发现（实测数据） | Raw JSON |
| :--- | :--- | :--- |
| **6-Variant 留一反坍塌消融** | `full_jepa`: **`90.0% ±6.6`** Beam-24, `90.0%` GT-IDM, `eRank=14.5`, `min_std=0.0895`, `CF=4.36`。<br>• 去 `VICReg+SIGReg` → **`70.0%`** (`-20.0` pts), `min_std -3.5×`, L1 欺骗性降到 `0.0677`<br>• 去 `EMA Target` → **`80.0%`** (`-10.0` pts), **`eRank=4.1` (`-3.5×`)**, L1 欺骗性降到 `0.0430`<br>• 去 `Decoupled GT-IDM` → **`Val GT-IDM 37.5%` (`-52.5` pts)**（隐写水印作弊实锤）<br>• 去 `Spatial 2D ConvPool` → `Val GT-IDM 63.7%` (`-26.3` pts) | [`ablations_group_A.json`](../benchmarks/ablations_group_A.json), [`ablations_group_B.json`](../benchmarks/ablations_group_B.json) |
| **多步步长交叉点 (`H=1..5`, 200题) + 失败归因** | `H=3`: JEPA **`90.0%`** > FlowDiff `85.0%` > VQ-AR `70.0%`；`H=4`: JEPA **`87.5%`** (`49.7 ms`) > FlowDiff `75.0%` (`371 ms`) > VQ-AR `55.0%` (`972 ms`)。<br>160 题 (`H=2..5`) 的 25 个失败样本中：**`80%` (`20/25`) 是 `beam_pruning_miss`**（模型推演没错，宽搜剪掉了），仅 **`20%` (`5/25`) 是 `model_rollout_drift`**。 | [`stress_horizon_and_taxonomy.json`](../benchmarks/stress_horizon_and_taxonomy.json) |
| **随机背景噪声压测 (`σ=0.00→0.60`)** | 离散 `VQ-AR` 直接崩盘 (`67.5% → 1.7%–8.3%`)；**意外的诚实发现**：连续 `FlowDiff-WM` 凭 L2 条件均值去噪竟与 `JEPA` 打平（`81.7–83.3%` vs `81.7–83.3%`；`σ=0.60` 时 `55.0%` vs `56.7%`），只是延迟仍慢 `11×`。 | [`stress_visual_entropy.json`](../benchmarks/stress_visual_entropy.json) |

### 2.4 v0.3 算法创新 & 多游戏 / Minecraft SDK

| 创新点 / 环境 | v0.2 基线 | **v0.3 结果** | 关键结论 | Raw JSON |
| :--- | :---: | :---: | :--- | :--- |
| **`LatentAStar-LTT`** (`ARC H=5`) | `62.5%` (`64.5 ms`) | **`75.0%` (`+12.5` pts, `80.5 ms`, 剪枝 `14.6%`)** | 零重训、零 GPU-CPU 同步向量化潜空间置换表；`H=1` 提速 `5.4×` (`48.2→8.9 ms`) | [`v03_search_innovations.json`](../benchmarks/v03_search_innovations.json) |
| **`JEPA-V` on Breakout** (40 unseen) | `0.59` (Detached) | **`13.69` (`23×`, `8.93` 砖, 峰值 `28/32`, `67–184 FPS`)** | 稀疏小物体游戏（2px 球）必须开启 `task_grounded=True` (`JEPA-V` + `symlog`) | [`v02_detached_breakout.json`](../benchmarks/v02_detached_breakout.json), [`v03_game_breakout.json`](../benchmarks/v03_game_breakout.json) |
| **`JEPA-V` on Snake** (40 unseen) | `6.52` (Detached) | **`36.26` (`5.6×`, `11.30` 苹果, 峰值 `18`, `75×` Random, `143 FPS`)** | 同上，任务梯度把编码器注意力拉回蛇头与苹果像素 | [`v02_detached_snake.json`](../benchmarks/v02_detached_snake.json), [`v03_game_snake.json`](../benchmarks/v03_game_snake.json) |
| **`JEPA-V` on 3D MiniCraft** (30 unseen) | `-0.40` (d=3 Detached) / `1.58` Random | **`2.61` (`+65%` vs Random, 峰值 `11` 矿/木, `61–166 FPS`)** | 第一人称 3D DDA 光线投射 + `MinecraftActionCodec`；无小地图 POMDP 为 `2.55` | [`v02_detached_minicraft.json`](../benchmarks/v02_detached_minicraft.json), [`v03_game_minicraft.json`](../benchmarks/v03_game_minicraft.json), [`v03_minicraft_nomap_pomdp.json`](../benchmarks/v03_minicraft_nomap_pomdp.json) |
| **稠密状态二象性 (`2048` 对比)** | **`3,772`** (v0.2 Detached d=3) | `1,846` (`JEPA-V` d=3) / `3,461` (`v0.2 d=4`, 峰值 `7,592`) | **重要科学发现**：稠密全盘状态（2048）需解耦纯自监督 `z`；稀疏小物体（Breakout/Snake/MC）需 `JEPA-V` | [`v03_jepa_v_2048.json`](../benchmarks/v03_jepa_v_2048.json), [`v03_search_innovations.json`](../benchmarks/v03_search_innovations.json) |

---

## 3. 已知缺陷、诚实短板与开放质疑登记簿（Defect & Gap Registry）

> **如何协作补充缺陷？**  
> 强烈建议直接打开 **[交互式缺陷与任务看板 `demo/collaborator_board.html`](../demo/collaborator_board.html)** 添加/评论/投票，然后点「一键复制 Markdown」贴回本表，或使用 [`.github/ISSUE_TEMPLATE/defect_or_gap.md`](../.github/ISSUE_TEMPLATE/defect_or_gap.md) 提交 Issue。

| ID | 严重度 | 类别 | 缺陷 / 质疑摘要 | 现象与实测证据 | 状态 | 建议解决方向 | Owner |
| :---: | :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| **`D-01`** | `P0` | 评测公平性 | **缺少 LoRA-SFT 后的 `Qwen3.5-2B` 对比基线** | 当前 `Qwen3.5-2B` 是纯 Zero-Shot（ARC `32.5%`, 2048 `1,090`, Sokoban `0%`）。审稿人一定会问："如果把 `Qwen3.5-2B` 在同一批轨迹上做 LoRA-SFT，它的精度和延迟 Pareto 曲线与 JEPA 相比如何？" (`showdown_qwen35_multidomain.json`) | `Open` | 在 4× H200 上跑 `Qwen3.5-2B` (r=16 LoRA) 同轨迹 SFT，对比最终精度、单步 ms 和搜索缩放能力 | *Unassigned* |
| **`D-02`** | `P0` | 算法/泛化 | **ARC-AGI 评测暂非官方 Few-Shot 隐含规则归纳** | 当前 ARC 实验提供 `z_goal` 评测 12 算子的潜空间组合搜索（`96.2%` / `H=5: 75.0%`），并非官方 ARC Prize 给定 3 个 demo pair 盲猜隐藏规则的设置 (`run_tiny_benchmarks.py`) | `Open` | 让 `Qwen3.5` (Sys-2) 从 3 个 demo pair 归纳假设/候选规则，交由 `MicroJEPA` (Sys-1.5) 在所有 demo pair 上验证潜空间一致性得分 | *Unassigned* |
| **`D-03`** | `P0` | 算法/表征 | **2048 清晰数字精度落后 `FlowDiff d=2`，且 `JEPA-V` 反退化** | 在 `64×64` 2048 上 `FlowDiff d=2` 拿到 `5,178`，而 Detached JEPA d=3 为 `3,772`，`JEPA-V` 更降到 `1,846` (`showdown_2048_all.json`, `v03_jepa_v_2048.json`) | `Open` | 探索「解耦自监督主干 + 轻量辅助解码器 / 分层多尺度 Patch 编码器」打破稠密/稀疏二象性权衡 | *Unassigned* |
| **`D-04`** | `P1` | 搜索/随机性 | **2048 `d=4` 规划退化：确定性 Rollout 无法建模随机刷块** | 2048 树深度从 `d=3` 加到 `d=4` 时均分从 `3,772 → 3,461` (`v03_search_innovations.json`)；单样本确定性潜空间展开在随机出新块处产生均值偏移 | `Open` | 给 Predictor 增加随机隐变量 `z_eps` (Stochastic Residual / Latent Ensemble)，在 `d=3/4` 采样 K 条分支做真 Expectimax | *Unassigned* |
| **`D-05`** | `P1` | 3D/POMDP | **MiniCraft3D 单帧编码器缺乏时序记忆（POMDP 盲区）** | 无小地图 3D 视角下 `JEPA-V` 仅 `2.55` 净分 (`v03_minicraft_nomap_pomdp.json`)，转身看不到身后矿石或已挖路径，单帧无法建模局部可观测环境 | `Open` | 在 `MicroJEPA` 前端接入 4-frame Causal Temporal Stack 或 GRU/KV-Cache Recurrent Latent State | *Unassigned* |
| **`D-06`** | `P1` | 长程规划 | **Sokoban 卡在 `45%`：10+ 步多箱死锁搜不穿** | `d=3` (`45.0%`) 与 `d=4` (`45.0%`) 完全持平 (`v03_search_innovations.json`)；贪心 L1 启发式容易把箱子推进角落死锁且无回溯 | `Open` | 实现 `H-JEPA`（宏动作/子目标预测）+ MCTS (PUCT + Deadlock Value Pruning) | *Unassigned* |
| **`D-07`** | `P1` | 真实系统落地 | **真实 OS Skydive 驱动 & 真实 MineRL/VPT 数据尚未端到端闭环** | 目前 `LiveMinecraftOSBridge` 与 `MineRLBridge` 已完成协议与编解码器 (`adapters/minecraft.py`)，但尚未在真实 Java Minecraft 或 macOS/Linux 桌面上跑通端到端实机录屏闭环 | `Open` | 在 OpenAI VPT / MineRL 真实轨迹集上微调 `321M` Macro JEPA，并接入 `PipeWire` / `ScreenCaptureKit` 实机回环 | *Unassigned* |
| **`D-08`** | `P2` | 统计显著性 | **消融与多步评测仍为单随机种子，部分 95% CI 偏宽** | 6-Variant 消融（40 题/组）与 `H=1..5`（40 题/步长）为单训练种子，95% CI 在 `±6.6% ~ ±15.1%` 之间 (`ablations_group_A/B.json`) | `Open` | 对核心 6 组消融与 `LTT-A*` 补跑 3 个独立训练种子，汇报 `mean ± std` + paired bootstrap p-value | *Unassigned* |
| **`D-09`** | `P2` | 训练稳定性 | **反坍塌超参需人工盯盘，缺乏自动坍塌熔断/自适应权重** | 不同游戏（高静态背景 CUA vs 高频动作 Breakout）对 `CF-Margin` 和 `VICReg` 权重敏感，目前靠手动检查 `eRank`/`min_std`/`GT-IDM` 调参 | `Open` | 在训练循环内置 `CollapseGuard` 回调：实时追踪 `eRank`、`min_std`、线上 `GT-IDM`，低于阈值自动调节正则系数 | *Unassigned* |
| **`D-10`** | `P2` | 交互模态 | **缺少开放语言/语音到 `z_goal` 的通用投影桥接** | 当前 `Qwen3.5 × JEPA` 混合仅在 ARC 离散 12 算子空间验证，桌面 CUA 与 Minecraft 尚未把自然语言指令直接投影成潜空间目标 `z_goal` | `Open` | 训一个轻量 `SigLIP / Qwen-Hidden → V-JEPA 2 z_goal` 对齐适配器，支持真实自然语言驱动 MPPI 规划 | *Unassigned* |

---

## 4. 优先级化 Collaborator TODO 路线图（`v0.4` 冲刺）

### P0 — 论文硬伤封口 & 公平性闭环（优先做，堵死审稿人质疑）
- [ ] **`T-01`** 跑 `Qwen3.5-2B` LoRA-SFT（同轨迹集：ARC + 2048 + Sokoban + Mind2Web），绘制 `SFT VLM` vs `JEPA` vs `Hybrid` 精度-延迟 Pareto 曲线 · *Est: 1d · 4× H200 · Owner: —*
- [ ] **`T-02`** 设计并实现 **ARC Few-Shot 3-Pair Hybrid**：`Qwen3.5` 提议候选规则程序/序列，`MicroJEPA` 用潜空间一致性打分验证 · *Est: 2d · 1× H200 · Owner: —*
- [ ] **`T-03`** 补跑 3-seed 核心留一消融 + `H=1..5` Paired Bootstrap 显著性检验，更新 `docs/BESTPAPER_EVALUATION.md` 表格 · *Est: 0.5d · 4× H200 · Owner: —*

### P1 — 核心算法突破（把 JEPA 的真正短板打穿）
- [ ] **`T-04`** **Stochastic Latent Predictor**（Latent Residual / Ensemble）：修复 `2048 d=4` 规划退化，验证 `d=4` 能否反超 `d=3` 冲击 `5,000+` · *Est: 2d · 1× H200 · Owner: —*
- [ ] **`T-05`** **打破稠密/稀疏二象性**：对比 `Detached`、`JEPA-V`、`Grad-Scaled JEPA-V (0.1× backbone lr)` 与「多尺度高分辨率 Patch Encoder」，力争一套配置同时赢 2048 和 Breakout/Snake · *Est: 2d · 2× H200 · Owner: —*
- [ ] **`T-06`** **Multi-Frame Temporal MicroJEPA (4-frame stack / GRU)**：解决 `MiniCraft3D` 无小地图 POMDP 盲区，验证净分显著拉升 · *Est: 1.5d · 1× H200 · Owner: —*
- [ ] **`T-07`** **`H-JEPA` + Latent MCTS (PUCT)**：打穿 Sokoban 10+ 步多箱死锁（目标从 `45% → 75%+`）与 ARC `H=6..8` · *Est: 3d · 2× H200 · Owner: —*
- [ ] **`T-08`** 内置 `CollapseGuard` 自动诊断与自适应正则调度器，写入 `latentdive/models/micro_jepa.py` & `scripts/train_ddp.py` · *Est: 1d · 1× GPU · Owner: —*

### P2 — 真实 Minecraft / OS Skydive 生态与开源增长
- [ ] **`T-09`** 下载并预处理 OpenAI VPT / `MineRL` 真实 Minecraft 轨迹子集，微调 `321M` Macro JEPA，对比真实 MC `IDM/Policy` 与潜空间规划 · *Est: 3d · 4× H200 · Owner: —*
- [ ] **`T-10`** 接入 `SigLIP / Qwen` 语言到 `z_goal` 投影层，跑通真实 Mind2Web 自然语言目标 → 384px JEPA MPPI 闭环 · *Est: 2d · 2× H200 · Owner: —*
- [ ] **`T-11`** 实现跨平台实时屏幕捕获与输入驱动（`PipeWire` / `ScreenCaptureKit` / `DXGI`）接入 `LiveMinecraftOSBridge` 与桌面 Skydive CLI · *Est: 3d · Local · Owner: —*
- [ ] **`T-12`** 发布 `v0.3 / v0.4` 公开版仓库 + HuggingFace Checkpoints + 一键复现 Colab/Docker 镜像 · *Est: 1d · Local · Owner: —*

---

## 5. 最小复现命令速查（新人上手 5 分钟）

```bash
# 1. 安装与单元测试（确保 7/7 PASSED）
cd LatentDive && pip install -e ".[dev,bench]" && pytest -v tests/test_latentdive.py

# 2. 4× H200 全量复现微模型 + 4-Way Showdown + Best-Paper 消融 + v0.3 创新
python scripts/run_tiny_benchmarks.py --task arc
python scripts/run_paradigm_showdown.py --mode flow
python scripts/run_vlm_jepa_hybrid.py --vlm Qwen/Qwen3.5-2B --n-tasks 80
python scripts/run_bestpaper_ablations.py --group A
python scripts/run_bestpaper_ablations.py --group B
python scripts/run_entropy_and_horizon.py --mode horizon
python scripts/run_v03_innovations.py --mode all

# 3. 重绘全部出版级图表（Hanken Grotesk 浅色极简风）
python scripts/render_bestpaper_figures.py
python scripts/render_v03_editorial.py
```

---

## 6. 合作者如何交互式反馈缺陷 & 同步进度

1. **交互式网页看板（最推荐，零后端依赖）**：直接浏览器打开 [`demo/collaborator_board.html`](../demo/collaborator_board.html)（本地 `file://` 或静态托管均可）。
   - 右上角填入你的代号（如 `@alice`），浏览器自动记住。
   - 在 **「缺陷与质疑看板」** 点击 **「+ 提交新缺陷 / 质疑」**，填写严重度、分类、证据与建议；也可对已有条目点赞、改状态、认领或追加评论。
   - 点击顶部 **「复制 Markdown」** 即可一键生成标准表格贴入本文档；点击 **「提交 GitHub Issue ↗」** 可直接带着预填内容发 Issue；团队线下同步可直接 **「导出/合并 JSON」**。
2. **GitHub Issue 模板**：在仓库 Issues 页面选择 [`Defect / Experimental Gap / Critique`](../.github/ISSUE_TEMPLATE/defect_or_gap.md) 提交结构化记录。
3. **直接提 PR 更新本文件**：认领任务请在 §4 对应行把 `Owner: —` 改为你的 GitHub ID；新发现的缺陷请按 `D-11` 顺延追加到 §3 表格。
