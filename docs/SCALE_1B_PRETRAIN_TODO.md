# 1B / 7B 规模 JEPA & Latent RL 本地 TODO 规划（当前优先复用 `LeT` 预训练底座）

> **当前路线调整（2026-12-23）**：**暂缓从零预训练 `1.1B` 视频/图像 JEPA**，当前阶段直接**复用已开源的 [`LeT`（Large Embedding Transformer, `SihanXU/let`）](https://github.com/SihanXU/let) 的 `1.4B` 与 `7B` 预训练权重**作为连续潜空间底座，优先打通 **Latent RL（`soft_latent_grpo` / `vmf_latent_grpo`）与多模态后训练**；下文保留的从零 `1.1B Dense / MoE` 视频+图像+动作预训练配比与算力账本作为后续社区/多机扩展参考（Deferred Track）。
>
> 对应可执行配置脚本：[`latentlab/infra/scale_todo.py`](../latentlab/infra/scale_todo.py) · 外部 `LeT` 仓库与实验代码：`<LET_REPO>/latent_rl/`

---

## 零、当前主线：直接复用 `LeT-1.4B / LeT-7B` 底座做 Latent RL（Active Track）

### 为什么先复用 `LeT` 而不是从零预训练？

1. **底座天然对齐「下一嵌入预测」**：`LeT` 本身就是统一的连续 embedding 预测 Transformer，内置冻结的 RAEv2 `DINOv3 ViT-L/16` 图像编码器、`32,000` 码本的 von Mises-Fisher `MixtureHead`（直接提供可微 `log q(k | h)`），以及外部 `text_readout` / `-t2i` 解码器，省去了上千卡时的从零预训练成本。
2. **本地已有完整权重与环境**：`LeT-1.4B`（`<HF_CACHE>/lemodel-1.4b`，`1.67B` 总参，BF16 仅 `3.9 GB`）与 `LeT-7B`（`lemodel-7b`，`7.06B` 总参，BF16 仅 `14.3 GB`）均在本地盘就绪，配合 `torch 2.8.0+cu128` / `transformers 5.3.0` 环境单张 H200 即可快速迭代。
3. **`LeT-1.4B` 闭环已验证完毕**：已完成三模式公平对比（`token_grpo` vs `vmf_latent_grpo` vs `soft_latent_grpo`），锁定了 LeT 特有的稳定配方（`T=1.35 + top_k=32` 适配 `std≈3.9` 的 logit 尺度、纯二值 `0/1` 奖励 + 跳过零方差组、模态对齐冷启动 SFT 合并作零显存 `SFT-KL` 锚点）。同 `K=4` 步预算下，`soft_latent_grpo` 将 `val Pass@1` 从 `10.0%` 提升至 **`16.7%`**（`token_grpo` 最终 `10.0%`，`vmf_latent_grpo` `11.7%`）。

### 当前活跃里程碑（复用 `LeT` 路线）

- [x] **`LET-M0`** 本地克隆 `SihanXU/let`，验证 `LeT-1.4B` & `LeT-7B` 文本/图生文/连续潜空间 rollout 与 `Latent-GRPO` 单步反向（[smoke_and_latent_rl_probe.py](../../let/scripts/smoke_and_latent_rl_probe.py)）。
- [x] **`LET-M1`** 在 `LeT-1.4B` 上打通数据构造（[data_builder.py](../../let/latent_rl/data_builder.py)）与三模式 `Latent-GRPO` 对照（[trainer.py](../../let/latent_rl/trainer.py)），验证 `soft_latent_grpo` 优势并锁定防坍缩超参。
- [ ] **`LET-M2`** **扩展任务与数据多样化（先 1.4B 验证，再同步上 7B）**：
  - 文本推理：接入真实 `GSM8K` / `Countdown` / 多步符号逻辑；
  - 多模态视觉推理：复用 `LeT` 内置 `DINOv3` 编码器，在 `[<bos>, <boi>, noisy, clean, <eoi>, K 步连续潜思考, \nAnswer:]` 上做图文 Latent-GRPO。
- [ ] **`LET-M3`** **迁移定型配方至 `LeT-7B`**（单卡 H200 `LoRA r=16/32`，峰值显存 `~22 GB`，150–200 步），系统对比 `7B` 上 `Token-GRPO` vs `vMF-Latent-GRPO` vs `Soft-Latent-GRPO` 的 ID / OOD 涌现差距。
- [ ] **`LET-M4`** **桥接回 `LatentLab / LatentBench`**：将 `LeT-1.4B / 7B` 的连续潜空间接口接入 `HA-CALI` 动作适配头与 `Pessimistic Latent-GRPO`，评估其作为通用多模态世界模型/规划底座在 `Sim-Simple / Sim-Hard` 上的表现。

---

## 以下为远期参考（Deferred Track）：从零预训练 1.1B Dense / 3.8B MoE 设计归档

> 当后续需要从零训纯视频+具身控制专用 JEPA（不依赖 `LeT` 权重）时，可直接恢复以下归档规格与数据配比。

这份归档保留了从零做 **1B 激活参数量级** 预训练的架构选型、视频/图像/交互数据配比、MoE 路由设计、防坍缩监控与算力账本。

---

## 一、两条对齐算力的 1B 目标架构

为了在公平的激活算力（约 `1.1B` 激活参数/token）下对比稠密模型与稀疏 MoE 在多工况动力学上的差异，设计两条并行对照规格：

| 规格代号 | 视觉编码器（Context / EMA Teacher） | 动力学预测器（Predictor） | 总参数量 | 单 Token 激活参数 | 分布式并行方案 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`Action-JEPA-1.1B-Dense`** | `ViT-g/16`（`1408d × 40L`，3D-RoPE，SwiGLU，`~0.95B`） | `12L × 1024d` 稠密 AdaLN Transformer（`~0.18B`） | **`1.17B`** | **`1.17B`** | `FSDP2`（Full-Shard）+ 副 CUDA 流异步 EMA |
| **`MoE-Action-JEPA-3.8B-A1.1B`**（细粒度对照） | `ViT-g/16`（前 `28L` 稠密 + 后 `12L` 细粒度 MoE-FFN） | `16L × 1024d` 稀疏 MoE 预测器（`1` 共享惯性专家 + `16` 路由工况专家，`Top-2`） | **`2.74B`**（16 专家）<br>`3.8B`（24 专家） | **`1.22B`** | `FSDP2`（Encoder DP）+ `EP=8/16`（`torch._grouped_mm`）+ 无辅助损失偏置均衡 |

### 为什么 MoE 重点放在 Predictor（以及 Encoder 深层）？

1. **物理与数字世界的动力学天然是分段平滑的**：平滑相机移动/自由空间运动、刚体碰撞/铰接门锁（`MuJoCo`）、离散界面跳变（`Chromium / OS`）的局部规律差异很大。单一大稠密 Predictor 容易把不同工况互相平均模糊；`1` 个常驻共享专家负责平滑惯性，配合 `16` 个 `Top-2` 路由专家分化工况，可以在不拉高 512 并发 MPC 推理延迟的前提下扩容。
2. **必须用无辅助损失的动态偏置均衡（`AuxFreeTopKRouter`）**：传统 MoE 的 `aux_loss` 梯度会和 JEPA 的特征几何目标打架，容易把还没成形的潜空间拉坍缩。参考 DeepSeek-V3，用脱离计算图的负载偏置 `expert_bias` 做路由均衡，同时在训练前 `5%` 步数允许路由器自由热身。
3. **仅编码可见上下文（Context-Only Pruning）**：沿用 I-JEPA / V-JEPA 2 做法，Context Encoder 只编码 `25%` 未遮挡时空块（`Tubelet` 掩码跨帧对齐，防止模型直接复制相邻帧偷懒），Encoder 侧直接省下约 `3×–4×` 计算量与激活显存。

---

## 二、参考视频、图像与 MoE 训练的数据配比设计

### 1. 借鉴来源与核心痛点

- **参考 `V-JEPA 2`（`VideoMix22M` + `DROID`）**：单靠无标注互联网视频（Kinetics / HowTo100M / YT-Temporal / SSv2）配合静态图（ImageNet-22K）能学出极强的通用视觉与时空表征，但在精细控制上需要动作轨迹（DROID）来做条件预测器对齐。
- **参考 `DINOv2` / `I-JEPA`**：如果全量都是视频，运动模糊和低画质会拉低细粒度物体定位和空间接地（Grounding）能力，因此必须混入 `15%–20%` 高清静态图（以 2 帧微平移/缩放伪视频形式输入）来稳住空间分辨率。
- **参考 `DeepSeek-V3` / `V-MoE` 的 MoE 数据教训**：**不能在 Phase 1 全喂纯平滑自然视频，等到 Phase 2 再突然引入机器人接触或网页 GUI 数据。** 如果前期数据模态单一，16 个路由专家会全部退化成自然视频专家，后期微调时路由已经固化。因此在 Phase 1 就必须通过 `LatentActionBridge`（FSQ 潜动作瓶颈）混入 `10%` 的具身动作与 GUI 交互种子数据，让不同工况专家从早期就自然分化。

### 2. 三阶段渐进课程（Progressive Curriculum）配比表

所有阶段数据权重均严格归一到 `100%`，并按「分辨率 × 帧数 × 动作占比」渐进推进：

| 数据大类 | 代表开源数据集 | 是否有真实动作 | Phase 1 基础预训练<br>`256px × 16f` (`70%` 算力) | Phase 2 高清长程退火<br>`384px × 32–64f` (`20%` 算力) | Phase 3 动作 SFT + 想象 RL<br>`256–384px` (`10%` 算力) | 核心作用 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 通用开放世界视频** | `Panda-70M`（运动过滤子集）、`Kinetics-700`、`InternVid` / `HowTo100M` | 否（FSQ 潜动作） | **`35%`** | `10%` | `0%` | 广覆盖物体外观、相机运动与宏观物理常识 |
| **2. 第一视角与人手交互视频** | `Ego4D`、`Ego-Exo4D`、`Something-Something v2`、`EPIC-KITCHENS` | 否（FSQ 潜动作） | **`25%`** | **`35%`** | `10%`（防遗忘回放） | 补足手-物接触、遮挡因果与精细操作先验 |
| **3. 高清静态图像（伪视频）** | `ImageNet-22K`、`DataComp-1B` / `SA-1B` 精选子集（微平移/缩放） | 否（零动作/相机位移） | **`20%`** | `10%` | `0%` | 防止视频运动模糊导致空间特征退化，拉升 3D Pose / Grounding |
| **4. 仿真 3D 与游戏长程视频** | `Kubric / IntPhys`、`MineRL / VPT`、`MuJoCo / ManiSkill3` 合成轨迹 | 部分有动作 | **`10%`** | `10%` | `15%` | 提供无噪声物理因果、POMDP 局部观测记忆与死锁样本 |
| **5. 真实具身机器人轨迹** | `Open X-Embodiment (OXE)`、`DROID`、`BridgeData V2`、`LIBERO` | **是（真实动作）** | **`5%`** | **`20%`** | **`45%`** | 早期锚定 `LatentActionBridge` 码本，后期主导三维控制与 `HA-CALI` |
| **6. 数字桌面与网页 GUI 轨迹** | `AndroidControl`、`GUI-Odyssey`、`Mind2Web`、`OSWorld / Chromium` | **是（点击/滚动）** | **`5%`** | **`15%`** | **`30%`** | 早期激活 MoE 离散跳变专家，后期主导 `CUA` 多阶段网页流 |
| **合计** | — | — | **`100%`** | **`100%`** | **`100%`** | — |

### 3. 数据清洗与防作弊过滤规则（落地前必做）

在把数据打成 WebDataset / Parquet 分片前，必须过一遍四道清洗规则（对应我们在 LatentLab 实测中发现的退化原因）：

1. **运动幅度双边过滤（光流 / 帧差阈值）**：丢弃几乎静止的 PPT/口播片段（防止 Predictor 靠恒等映射偷懒），也丢弃高频率镜头硬切/闪烁片段（防止背景噪声吃掉表征方差、拉爆预测 loss）。
2. **动态背景去偏采样**：在 `Panda-70M` / `Ego4D` 中优先保留主体交互占比高的片段，避免大量水流、树叶晃动或纯文字滚动占满 batch。
3. **长宽比与帧率分桶（`FlexAttention` 变长打包）**：按 `1:1`、`4:3`、`16:9` 分桶，统一采样到 `4–8 FPS`（机器人/GUI 保留 `5–10 FPS`），绝不用大面积黑边 padding 浪费 token。
4. **动作空间统一归一化**：具身动作统一映射到 7-DoF 相对末端位姿增量 `Δ(x, y, z, rx, ry, rz, gripper)`，GUI 动作统一映射到归一化 `(x, y, action_type)`，并与无动作视频共享 `LatentActionBridge` 的 8 维 FSQ 瓶颈。

---

## 三、Token 预算与 H100 算力账本（估算基准）

以 **`256px × 16f`、`patch=16×16`、`tubelet=2`** 为 Phase 1 标准输入（每段视频 `8 × 16 × 16 = 2,048` 个时空 token，上下文可见比例 `25%` = `512` 个可见 token/片段）：

- **Phase 1（基础预训练）**：全局 Batch `2,048` 片段（`1.05M` 可见 token / 步，`4.19M` 总时空 token / 步），训练 `60,000` 步 → 累计 **`~63B` 可见 token（`~251B` 总时空 token）**。
- **Phase 2（`384px × 32f` 高清长程退火）**：每段 `16 × 24 × 24 = 9,216` token，可见 `25%` = `2,304` token，全局 Batch `512` 片段（`1.18M` 可见 token / 步），训练 `15,000` 步 → 累计 **`~17.7B` 可见 token**，同时把预测器多步展开 `H` 从 `1` 渐进拉长到 `4 → 8`（Teacher-Forcing 退火）。
- **Phase 3（`HA-CALI` LoRA SFT + 悲观 `Latent-GRPO`）**：冻结或 `0.1×` 低学习率微调视觉主干，主要训练动作条件预测器、`HA-CALI` 可控子空间头与 `PessimisticEnsemblePredictor` + `SFT KL`（`β = 0.35`）。

> 粗略算力换算（BF16，MFU 按 `42%` 计，单卡 H100 有效吞吐 `~415 TFLOPS`，由 `python -m latentlab.infra.scale_todo` 精确计算）：
> - **`Action-JEPA-1.1B-Dense`（Phase 1–3 全程）**：约 `1.49 × 10²¹` FLOPs ≈ **`~992` H100 卡时**（`64 × H100` 约 `0.65` 天，`8 × H100` 约 `5.2` 天）。
> - **`MoE-Action-JEPA`（16 细粒度专家，激活 `1.22B`）**：计入 `EP=8` All-to-All 通信与分组 GEMM 开销，全程约 `2.01 × 10²¹` FLOPs ≈ **`~1,349` H100 卡时**（`64 × H100` 约 `0.88` 天，`8 × H100` 约 `7.0` 天）。
> - 如果将 Phase 1 拉长到 `2×–3×` 步数（`~180B` 可见 token）以进一步逼近 V-JEPA 2 的数据规模，算力线性扩展至 `~2,500 – 4,000` H100 卡时即可。

---

## 四、训练期防坍缩与诊断红线

把我们在小规模实验中验证有效的护栏直接写成大规模预训练的硬性检查项：

1. **禁止只看 `eRank`**：小规模实验已证明 `eRank` 与真实控制成功率呈负相关（`r = -0.37`），必须每 `2,000` 步自动跑一次在线 `Toy Training Probe`（`run_toy_training_probe`，耗时 `< 5s`），监控 **`Ctrl-Var`（动作可控方差占比）** 与特征 `Std`（红线 `Std < 0.05` 立刻报警）。
2. **跨卡全局 `SIGReg`（`DistributedIsotropyReducer`）**：`ViT-g` 单卡微批通常只有 `8–16`，只在单卡算协方差/特征函数会触发秩饥饿；必须先跨 DP 卡做带梯度 `AllGather` 并按空间位置去中心化后再算 `SIGReg`。
3. **MoE 路由健康度监控**：记录每层 16 个专家的负载熵（`router_balance > 0.85`）以及跨工况路由分化度（自然视频 vs. 刚体接触 vs. GUI 跳变的 `JS` 散度），防止专家塌缩成单一路由或完全随机路由。
4. **优化器与稳定补丁**：`AdamW (β1=0.9, β2=0.95, wd=0.04)` + **WSD（Warmup-Stable-Decay）学习率调度**（方便在 Phase 1 任意检查点接续 Phase 2 退火）+ `EMA τ: 0.996 → 0.9995` 余弦递增 + `QK-Norm` 防止 1B ViT 深层注意力 logit 爆炸。

---

## 五、本地分阶段执行 TODO 清单（按里程碑推进）

### M0：数据管线与分片规范（单机 CPU / 1 卡可完成）
- [ ] **`M0-1`** 搭建统一 WebDataset 流式读取器（支持视频解码 `decord/torchcodec` + 静态图伪视频增强 + 动作张量对齐），落地 `LatentLab` 本地数据 manifest（YAML/JSON）。
- [ ] **`M0-2`** 实现四道清洗过滤脚本：光流/帧差双边过滤、镜头硬切切分、分辨率分桶、动作空间 7-DoF / GUI 归一化，先在 100GB 小样本子集上跑通吞吐压测（目标单机 8 卡数据供给 `> 2,000 clips/s`）。
- [ ] **`M0-3`** 把 `SpatioTemporalBlockMasker` 接入 PyTorch `FlexAttention` 变长打包（对应 `TODO-PRE-1`），消除不同长宽比与帧数的 padding 浪费。

### M1：100M 代理模型（Proxy）数据配比与 MoE 消融（单机 4–8 卡，1–2 天）
- [ ] **`M1-1`** 用 `~100M` 参数代理模型（`ViT-B/16` + `6L` Predictor）在 `1B` 可见 token 预算下做 **数据配比消融**：对比 `纯视频` vs `视频+20%图像` vs `视频+图像+10%动作/GUI种子`，以 `LatentBench Sim-Simple` + `Ctrl-Var` 作为选型指标。
- [ ] **`M1-2`** 同预算对比 `100M Dense` vs `320M-A100M MoE`（`1` 共享 + `8/16` 路由），验证 `AuxFreeTopKRouter` 在多工况混合流下的路由分化（`JS` 散度）与 `torch._grouped_mm` 实际推理延迟。
- [ ] **`M1-3`** 确定 `LatentActionBridge` FSQ 瓶颈维度（`dim=8, bins=5` vs `dim=12, bins=5`）以及 `SIGReg` 权重（`0.05 / 0.10 / 0.15`）的最佳甜点，锁死 1B 正式训练超参。

### M2：`Action-JEPA-1.1B-Dense` Phase 1 + Phase 2 正式预训练（多机 FSDP2）
- [ ] **`M2-1`** 将 `examples/05_scale_1b_jepa_3stage_todo.py` 升级为正式 FSDP2 训练入口（`MixedPrecisionPolicy(bf16)` + `Activation Checkpointing` + `AsyncEMATargetUpdater` + `DistributedIsotropyReducer` + `QK-Norm`）。
- [ ] **`M2-2`** 跑通 Phase 1（`256px × 16f`，`60k` 步，WSD 稳定期），每 `2k` 步自动跑 `Toy Training Probe` 并落盘 `Ctrl-Var / Std / Pred-Loss` 曲线。
- [ ] **`M2-3`** 接续 Phase 2（`384px × 32–64f`，`15k` 步退火，多步展开 `H = 1 → 4 → 8`），保存基础视觉 + 通用动力学 Checkpoint。

### M3：`MoE-Action-JEPA-3.8B-A1.1B` 稀疏扩展（FSDP2 + EP）
- [ ] **`M3-1`** 将 `latentlab/infra/moe_jepa.py` 中的 Python 循环分发替换为 `torch._grouped_mm` / MegaBlocks 融合算子，并接入 `EP=8/16` 专家并行（对应 `TODO-MOE-1`）。
- [ ] **`M3-2`** 在与 `M2` 完全一致的数据流和激活 token 预算下完成 Phase 1–2 训练，重点对比两者在刚体接触（`PandaDoor / PandaStack`）与离散 UI 跳变（`ChromiumIncidentConsole`）上的单步预测误差与 512 并发规划延迟。

### M4：Stage 2/3 下游对齐与 `LatentBench Sim-Hard` 验收
- [ ] **`M4-1`** 在 `M2 / M3` Checkpoint 上执行 Stage 2（`HA-CALI` Rank-16 LoRA + `DROID / OXE / OSWorld / LatentBench` 轨迹微调）与 Stage 3（悲观集成 `Latent-GRPO` + `SFT KL` 锚定 + `HallucinationCalibrationBuffer` 在线回流）。
- [ ] **`M4-2`** 在 `LatentBench` 全量 `Sim-Simple` 与 `Sim-Hard`（3 个随机种子 `42, 123, 2026`）上做盲测验收，重点检验此前小规模基线尚未攻克的硬骨头：`PandaStack-3D`（当前 `2.4%`）、`ChromiumIncidentConsole-Hard`（当前 `8.3%`）和 `DungeonKeyLava3D-Hard` 是否在 1B 规模下出现明显涌现。
