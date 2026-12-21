<div align="center">
  <img src="assets/logo_latentlab.png" alt="LatentLab" width="480" />

  <p><b>围绕「Why JEPA」与「What JEPA」两个核心命题的潜空间世界模型开源实验台</b></p>

  <p>
    <a href="index.html"><b>Blog 版主页 &amp; 10s 高动视 Demo</b></a> ·
    <a href="examples/07_jepa_pretrain_rl_moe_infra_todo.py"><b>预训练 / RL / MoE 基建与大规模 TODO</b></a> ·
    <a href="examples/README.md"><b>8 个单文件示例</b></a> ·
    <a href="docs/ROADMAP.md"><b>开放问题与共建路线图</b></a> ·
    <a href="README.md"><b>English</b></a>
  </p>
</div>

<p align="center">
  <img src="assets/latentlab_10s_hero.gif" alt="LatentLab 10s Motion Demo: Single Case -> 64x64 Parallel Worlds -> LatentLab Logo" width="100%" />
</p>

---

## 我们的生态位：`Why JEPA` 与 `What JEPA`

`LatentLab` 不追求在单一任务上刷封闭榜单，也不包装成大而全的产品外壳，而是专注于用**公平预算、干净代码与诚实基线**回答开源社区最关心的两个基础问题：

- **`Part I · Why JEPA?`（为什么做 JEPA？它的真实生态位在哪？）**：在扩散策略（`1B DiT` 及少步蒸馏）、自回归多模态大模型（`Qwen3.5-2B`）与传统控制/RL 已经十分成熟的今天，潜空间多步反事实推演不可替代的价值究竟是什么？它与慢思考大模型（VLM/LLM）应当如何分工互补？
- **`Part II · What JEPA?`（什么样的 JEPA 才能真正跑通控制？）**：为什么直接套用无动作视觉预训练 JEPA 在控制上容易退化？面对常数坍缩与背景方差劫持（假高秩坍缩）、类 LLM 三阶段训练（`Pretrain → SFT → RL`）以及大规模并行搜索，哪些机制真正有效、哪些仍是未解瓶颈？

> **关于实验边界的诚实说明（尚未大规模化 · 仅作抛砖引玉）**：本仓库目前的实验**尚未进行大规模化预训练**，所有结果均在**同等硬件与有限中小预算**（统一更新步数、`3` 个独立随机种子 `42, 123, 2026`）下测得，旨在**抛砖引玉**——为开源社区提供干净的机制探针与初步基线（Preliminary Findings），而非大规模基础模型下的终局定论。我们将实验环境按**训练期探针 → 标准闭环测试 → 社区边界探索**三层职能严格分工，并配套开源了面向后续扩展的 **JEPA 预训练基建、潜空间 RL 基建、稀疏 MoE-JEPA 初步探索及 `1.1B–3.8B` 大规模训练 TODO**。

<p align="center">
  <img src="assets/fig_4_3tier_progression.png" alt="LatentLab 3-Tier Roles: Toy (Train Probe) -> Simple (Test) -> Hard (Frontier)" width="88%" />
</p>

| 环境层级 | 核心职能定位 | 具体用途与代表性场景（仅作设计参考） |
| :--- | :---: | :--- |
| **Toy** | **训练探针**<br>*(Training Probe)* | **用于训练期实时在线监控**（[`run_toy_training_probe`](latentbench/scoreboard.py)，不计入测试分）：在训练循环中秒级监测常数坍缩、假高秩（Fake-`eRank`）、背景干扰物方差劫持（`Ctrl-Var`）与动作因果响应，快速筛除坏超参与坏正则。 |
| **Simple** | **标准测试**<br>*(Standard Test)* | **用于公平闭环基准测试**：在单阶段标准仿真任务（3D 刚体抓取/擦拭、无头浏览器单页操作、三维石柱导航、少样本规则归纳）上标准化检验各基线与训练配方的闭环有效性与通过线。 |
| **Hard** | **联合社区探索边界**<br>*(Open Frontier)* | **用于联合开源社区探索能力上限**：聚焦多阶段三维接触与堆叠、跨标签弹窗网页、三维 POMDP 迷宫与深层组合搜索；我们提供首批种子难题与诚实的未饱和摸底结果，与社区共同扩充任务与规模化攻关。 |

---

## Part I · `Why JEPA?` — 跨范式生态位、少步 DiT 边界与 `VLM + JEV` 互补

> 完整任务细项、超参数配置与失败案例分析见 **[Blog 版主页 (`index.html`)](index.html)**（兼容 **[`demo/index.html`](demo/index.html)**）与 **[`docs/RESULTS.md`](docs/RESULTS.md)**。

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="Part I: Why JEPA - Cross-Paradigm Baselines, Few-Step DiT, and Qwen + JEV" width="100%" />
</p>

| 方法 | Simple | Hard | Acc | Speed | Eff | Robust | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pixel RL | 10.5 | 5.3 | 7.6 | 85.5 | 4.2 | 25.2 | 26.9 |
| Classical MPC | 14.3 | 15.0 | 14.7 | 83.9 | 36.0 | 45.9 | 40.6 |
| Qwen3.5-2B | 28.2 | 18.0 | 22.6 | 34.6 | 64.6 | 62.4 | 43.4 |
| 1.03B DiT (10-Step) | 41.2 | 17.8 | 28.4 | 47.0 | 74.7 | 61.1 | 49.6 |
| 1.03B DiT (2-Step) | 37.5 | 13.5 | 24.3 | 69.3 | 63.9 | 65.3 | 51.5 |
| Qwen3.5-2B (+MLP) | 32.7 | 18.1 | 24.6 | 61.4 | 70.3 | 72.8 | 53.2 |
| **Qwen3.5-2B (+JEV)** | 46.5 | **30.6** | 37.8 | 56.6 | **100.0** | 77.3 | **63.9** |
| JEPA (Untuned) | 28.5 | 7.2 | 16.8 | 80.2 | 44.2 | 79.8 | 50.7 |
| JEPA (Pretrain) | 14.8 | 9.4 | 11.8 | 73.6 | 33.7 | 54.6 | 39.2 |
| JEPA (SFT) | 46.7 | 30.5 | 37.8 | 80.2 | **100.0** | 86.7 | 70.9 |
| JEPA (RL, No KL) | 22.3 | 8.1 | 14.5 | 80.2 | 41.4 | 77.9 | 48.9 |
| JEPA (RL, +KL) | 38.2 | 26.3 | 31.7 | 80.2 | 90.6 | **88.2** | 67.3 |
| **JEPA (512× Parallel)** | **51.5** | 27.3 | **38.2** | **99.0** | **100.0** | 87.6 | **75.1** |

<p align="center">
  <img src="assets/fig_3_is_world_model_thinking.png" alt="Part I: Why JEPA - Where Multi-Step Latent Search Gains and Where It Stalls" width="100%" />
</p>

### 关于 `Why JEPA?` 的初步观察
1. **极速多步反事实规划生态位（对比 `1.03B DiT` 及少步蒸馏）**：`2-Step Reflow` 一致性蒸馏能将直出扩散策略提速 `7.9×`（总分 `49.6 → 51.5`，明显优于均值坍塌的朴素 `1-Step` `41.8`）；但一旦需要做**多步世界模型推演（MPC）**，扩散架构每推进一步想象仍需跑一遍 `1B` 主干（`512` 世界单步即便降到 `1-Step` 仍需 `2.39 s`），而仅编码一次观测、在轻量潜空间推演的编译并行 JEPA 单步仅 **`53.8 ms`**（快 `44×–441×`），并在死锁剪枝、三维局部观测迷宫与三维弹簧门锁上带来显著增益（单步双峰随机点击则仍是扩散采样占优）。
2. **与 VLM 慢思考天然互补，而非零和替代（`Qwen3.5-2B + JEV Head`）**：把 `Qwen3.5-2B` 的高层语义接到与空间动力学目标 `z_{t+1}` 解耦的 **`JEV` 潜空间世界规划头**上（消除 VLM 帧间高频语义抖动对多步展开的干扰），推理快自回归动作生成 **`9.8×`**（`512` 世界 `446 ms` vs `4.35 s`），在当前预算下把 `Qwen3.5-2B` 综合分从 `43.4`（直出 MLP 头 `53.2`）推升至 **`63.9`**（`Sim-Hard` 达 **`30.6%`**），初步展现出 `System 2 VLM × System 1.5 JEPA` 的协同潜力。

---

## Part II · `What JEPA?` — 防坍缩消融（15 组方案与致谢）、三阶段训练与开放边界

### 1. 防坍缩与抗方差劫持消融表（15 组方法 · 3 Seeds · 24 个开源仓库致谢）

在控制型世界模型中，不仅要防止**常数坍缩**（`Std → 0`，此时尺度不变的谱有效秩 `eRank` 在浮点底噪上仍可能高达 `48.8`），更要防止**背景干扰物方差劫持（假高秩坍缩）**——即编码器把 `90%+` 方差分配给高熵动态背景噪声，导致微小可控光标与三维夹爪接触丢失。我们在统一骨干与预算下对比了 **4 大类共 15 组方案**（实现见 [`latentlab/models/anti_collapse_zoo.py`](latentlab/models/anti_collapse_zoo.py)，原始数据见 [`benchmarks/v16_anti_collapse_zoo_ablation.json`](benchmarks/v16_anti_collapse_zoo_ablation.json)），并向全部原始开源仓库致谢：

<p align="center">
  <img src="assets/fig_5_anti_collapse_ablation.png" alt="Part II: What JEPA - 15-Method Anti-Collapse Ablation and Controllable Variance" width="100%" />
</p>

| 防坍缩方案 | 类别 | Std | eRank | Ctrl-Var | Clean (%) | Dist/OOD (%) | 3D Grasp (%) | 官方开源仓库致谢 (Credits) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Unregularized | 对照组 | 0.0002 | 48.8 *(假高秩)* | 0.0% | 3.1 ± 2.6 | 4.2 | 0.0 | — *(无 EMA / 无正则坍缩对照)* |
| SimSiam | 非对称/动量 | 0.7945 | 3.7 | 48.7% | 30.2 ± 17.0 | 15.6 | 0.0 | [facebookresearch/simsiam](https://github.com/facebookresearch/simsiam) |
| EMA + Target LN | 非对称/动量 | 0.1333 | 24.8 | 54.5% | 17.7 ± 2.9 | 14.6 | 0.0 | [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa) · [vjepa2](https://github.com/facebookresearch/vjepa2) · [mila-iqia/spr](https://github.com/mila-iqia/spr) |
| DINO Centering | 非对称/动量 | 0.2036 | 22.5 | 50.8% | 25.0 ± 9.2 | 14.6 | 0.0 | [facebookresearch/dino](https://github.com/facebookresearch/dino) · [dinov2](https://github.com/facebookresearch/dinov2) |
| Barlow Twins | 协方差/白化 | 0.0392 | **147.8** | 32.7% | 12.5 ± 2.6 | 14.6 | 8.3 | [facebookresearch/barlowtwins](https://github.com/facebookresearch/barlowtwins) |
| VICReg | 协方差/白化 | 0.9278 | 59.1 | 9.3% | 20.8 ± 2.9 | 17.7 | 8.3 | [facebookresearch/vicreg](https://github.com/facebookresearch/vicreg) · [eb_jepa](https://github.com/facebookresearch/eb_jepa) · [vicregl](https://github.com/facebookresearch/vicregl) |
| W-MSE Whitening | 协方差/白化 | 0.2757 | 5.3 | 14.3% | 5.2 ± 3.9 | 4.2 | 4.2 | [htdt/self-supervised](https://github.com/htdt/self-supervised) · [vturrisi/solo-learn](https://github.com/vturrisi/solo-learn) |
| MMCR Capacity | 协方差/白化 | 0.1958 | 28.7 | 10.6% | 3.1 ± 4.4 | 4.2 | 0.0 | [ThomasYerxa/mmcr](https://github.com/ThomasYerxa/mmcr) |
| Align &amp; Uniform | 分布/单纯形 | 0.2367 | 80.1 | 2.8% | 6.2 ± 8.8 | 11.5 | 0.0 | [ssnl/align_uniform](https://github.com/ssnl/align_uniform) |
| SimNorm | 分布/单纯形 | 0.1764 | 32.1 | 52.0% | 18.8 ± 11.7 | 10.4 | 4.2 *(门锁 29.2)* | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) · [lavoiems/simplicial-embeddings](https://github.com/lavoiems/simplicial-embeddings) |
| **SIGReg** | 分布/单纯形 | 0.9134 | 19.5 | 16.8% | 29.2 ± 6.4 | 19.8 | 4.2 *(门锁 20.8)* | [galilai-group/lejepa](https://github.com/galilai-group/lejepa) · [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) |
| SADL | 分布/单纯形 | 0.6133 | 35.3 | 19.8% | 20.8 ± 6.4 | 5.2 | 4.2 | [zju3dv/SADL](https://github.com/zju3dv/SADL) |
| DISReg + C-SWM | 动态/控制感知 | 0.7456 | 30.8 | 21.8% | 21.9 ± 0.0 | 9.4 | 0.0 *(导航 83.3)* | [mkarmann/motion-jepa](https://github.com/mkarmann/motion-jepa) · [tkipf/c-swm](https://github.com/tkipf/c-swm) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) |
| **DINO-WM (Frozen)** | 动态/控制感知 | 0.4130 | 18.9 | 23.1% | **59.4 ± 8.8** | **36.5** | 0.0 *(导航 100)* | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) · [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |
| **EMA + SIGReg + HA-CALI** | 动态/控制感知 | **0.9495** | 10.2 | **71.0%** | **52.1 ± 1.5** | **32.3** | **45.8** | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) · [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) · [danijar/dreamerv3](https://github.com/danijar/dreamerv3) |

### 2. 类 LLM 三阶段训练（`Pretrain → SFT → RL`）与并行推理基建

<p align="center">
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="Part II: What JEPA - Three-Stage Training Dynamics and 512-World Planning Latency" width="100%" />
</p>

### 关于 `What JEPA?` 的初步观察与未解问题
1. **无 EMA 纯自监督中 `SIGReg` 更稳，而预训练特征与可控子空间呈现清晰互补**：在当前小样本预算下，`SIGReg`（`29.2%`）在无 EMA 正则中表现最均衡（优于 `90.7%` 方差被动态背景劫持的 `VICReg` 与扭曲局部 CEM 距离的 `W-MSE`）；**冻结 `DINO-WM`（`59.4%`）** 在宏观导航与布局任务上优势明显，却在毫米级三维夹爪抓取上掉到 `0%`，而从头训练的 **`EMA + SIGReg + HA-CALI`** 将可控方差比拉到 **`71.0%`** 并把三维抓取提至 **`45.8%`**（`±1.5%`）——提示未来值得重点探索“预训练视觉主干 + 控制可控子空间轻量微调”。
2. **三阶段想象强化学习需要策略先验约束**：纯无动作预训练（`39.2`）缺乏动作干预因果性；无锚定的潜空间想象 RL（`48.9`）在 3 步展开内即会钻世界模型误差漏洞刷高想象回报；加入 SFT 策略 KL 锚定（`67.3`，鲁棒分 `88.2`）是当前初步可行的稳定手段，但精细接触阶段的 `Latent-GRPO / DPO` 仍有很大改进空间。
3. **长程 `Sim-Hard` 仍远未饱和，诚邀社区共建扩展**：当前未大规模化的中小预算训练在双物块三维堆叠（`2.4%`）与三阶段网页流（`8.3%`）上远未解决；我们在下方整理了可直接运行的 **JEPA 预训练 / 潜空间 RL / 稀疏 MoE 基建初步探索与大规模训练 TODO**。

---

## 面向大规模化的基建初步探索与开放 TODO（Pretrain · Latent-GRPO · Sparse MoE）

虽然当前实验尚未大规模化，但要让 JEPA 真正走向基础世界模型，工程上亟需解决**无动作视频与动作数据混训、潜空间想象 RL 防刷分、多物理工况容量扩展**等专属基建问题。我们在 [`latentlab/infra/`](latentlab/infra/) 中设计并开源了可运行的参考基建与轻量微探针（**无需完整大规模训练即可在几秒内跑通验证**，探针数据见 [`benchmarks/v17_infra_and_moe_preliminary_probe.json`](benchmarks/v17_infra_and_moe_preliminary_probe.json)），作为开放 TODO 供社区接力扩展：

| 开放方向 | 参考实现模块 | 初步机制探索设计（已可运行自检） | 初步微探针线索 &amp; 社区大规模化 TODO |
| :--- | :--- | :--- | :--- |
| **Pretrain Infra**<br>*(掩码剪枝 + 跨卡各向同性)* | [`pretrain_infra.py`](latentlab/infra/pretrain_infra.py) | `SpatioTemporalBlockMasker` 编码前剪除被掩码块 + 副 CUDA 流异步 `EMA` + 跨卡带梯度 `DistributedIsotropyReducer` | `1,024`-token 视频 Tubelet 下在线编码提速 **`3.39×`**，并消除小微批 `SIGReg` 秩饥饿；**`TODO-PRE-1`**：接入 `FlexAttention` 变长打包。 |
| **Pretrain Data Mix**<br>*(95% 无标视频桥接)* | [`pretrain_infra.py`](latentlab/infra/pretrain_infra.py) | `LatentActionBridge` 零参数 `FSQ` 逆潜动作瓶颈，将无动作视频与带动作轨迹对齐进同一预测器批次 | 仅 `5%` 动作标注即可在同一 Batch 联合训练预测器；**`TODO-PRE-2`**：大规模开放视频 + 具身/GUI 轨迹流式混训与配比相变。 |
| **Latent RL Infra**<br>*(悲观 `Latent-GRPO`)* | [`rl_infra.py`](latentlab/infra/rl_infra.py) | `VectorizedLatentImaginationEnv` + 无 Critic `LatentGRPOTrainer` + `<3%` 参数正交残差集成认知悲观惩罚 + `HallucinationCalibrationBuffer` | `2,048` 并发 GPU 想象世界达 **`87.2 万步/秒`**，将误差陷阱刷分率从 `97.7%` 压至 **`0.0%`** 并净提真实回报 `+31.8%`；**`TODO-RL-1..2`**：在线回流校准闭环。 |
| **Sparse MoE-JEPA**<br>*(多工况初步探索)* | [`moe_jepa.py`](latentlab/infra/moe_jepa.py) | `1` 个共享平滑惯性专家 + `E` 个路由工况专家，配合**无辅助损失动态偏置均衡**（`AuxFreeTopKRouter`，不干扰潜空间几何） | 无需完整训练的 3-Seed 微探针显示路由自发按平滑/刚体碰撞/UI 跳变分化（`JS/KL=0.167`），但未融合算子有 `2.1×` 延迟开销；**`TODO-MOE-1`**：`Grouped-GEMM` + 专家并行 `EP`。 |
| **Large-Scale Training**<br>*(1.1B–3.8B 分布式蓝图)* | [`scale_todo.py`](latentlab/infra/scale_todo.py) · [`examples/05`](examples/05_scale_1b_jepa_3stage_todo.py) | `Action-JEPA-1.1B-Dense`（`ViT-g/14` + `12L` 预测器，FSDP2）与 `MoE-Action-JEPA-3.8B-A1.1B`（`16` 专家 Top-2，`1.14B` 激活，FSDP2 + `EP=8/16`） | **`TODO-SCALE-1`**：多机执行 `Pretrain → HA-CALI LoRA → Pessimistic Latent-GRPO` 三阶段大规模训练，检验 `Sim-Hard` 长程堆叠与网页流涌现边界（详见 [`docs/ROADMAP.md`](docs/ROADMAP.md)）。 |

---

## 快速上手

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"   # 可选安装 3D MuJoCo 与浏览器仿真依赖：pip install -e ".[sim]"

# 1. 查看三级评测看板与插件注册接口
latentbench --tiers --leaderboard
python examples/04_latentbench_leaderboard.py

# 2. 体验 512 世界并行规划、15 组防坍缩沙盒、预训练/RL/MoE 基建初步探索 & 1B–3.8B 扩展蓝图 (TODO)
python examples/00_fleet512_parallel_anchor.py --quick
python examples/06_anti_collapse_zoo_playground.py
python examples/07_jepa_pretrain_rl_moe_infra_todo.py --dry-run
python examples/05_scale_1b_jepa_3stage_todo.py --dry-run
```

## License

Apache-2.0.
