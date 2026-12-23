# `LatentLab` 初步实验结果与消融手册：围绕 `Why JEPA` 与 `What JEPA` 的固定预算实测

> 返回 **[中文首页](../README_ZH.md)** · **[8 个百行单文件示例](../examples/README.md)** · **[开放问题与共建路线图](ROADMAP.md)** · **[78 份原始 JSON 账本](deep_dives/EXPERIMENT_LEDGER.md)**

本手册汇总了 `LatentLab` 在同等硬件与固定中小预算（统一更新步数、`3` 个独立随机种子 `42, 123, 2026`）下的**初步受控实验结果（Preliminary Findings，目前尚未大规模化，仅作抛砖引玉）**。三层环境按研发职能清晰解耦：**`Toy` 专门用作训练期在线健康探针（Training Probe，不计入测试分）**，**`Simple` 用作训练完成后的标准闭环测试集（Standard Test Suite）**，**`Hard` 用作联合开源社区共同探索能力上限的开放边界（Community Frontier）**。评测覆盖真实 3D MuJoCo `7-DoF Franka Panda`（硬件 EGL + 腕部双摄）、无头 Chromium 浏览器 DOM、三维透视迷宫与 `Depth-5` 随机调色板规则搜索（原始数据归档于 [`benchmarks/v14_latentbench_3tier_sim_and_hard.json`](../benchmarks/v14_latentbench_3tier_sim_and_hard.json)、[`v15_fewstep_dit_and_qwen_jev_head.json`](../benchmarks/v15_fewstep_dit_and_qwen_jev_head.json)、[`v16_anti_collapse_zoo_ablation.json`](../benchmarks/v16_anti_collapse_zoo_ablation.json) 与 [`v17_infra_and_moe_preliminary_probe.json`](../benchmarks/v17_infra_and_moe_preliminary_probe.json)）。

---

## 一、`Part I · Why JEPA?` — 去 Toy 主榜对比与三级难度衰减

![LatentBench v1.4 Overall Score & 3-Tier Dropoff](../assets/fig_1_when_to_use_jepa.png)

- **左图（去 Toy 主榜总分，`Acc = 45% × Sim-Simple + 55% × Sim-Hard`）**：
  - 四条非 JEPA 参考通过线中，`1.03B DiT / 流扩散策略` 取得最高综合分 **`49.6 / 100`**（设为官方守门线），`Qwen3.5-2B` 为 `43.4`（语义网页 `CUA` 最强达 `37.0%`，但 20Hz 三维连续力控仅 `4.0%`），传统视觉伺服 `40.6`，像素 RL `26.9`。
  - `LatentBench` 调优基线（`70.9`）与 `512×` 编译并行全模块 JEPA（**`74.8–75.1`**）大幅跨过守门线 `+25.5` 分。
- **右图（三级阶梯衰减：`Tier 1 Toy → Tier 2 Sim-Simple → Tier 3 Sim-Hard`）**：
  - 在 `Tier 1 (Toy)` 上各方法普遍虚高（`47%–62%`）；进入真实物理与真实浏览器 `Tier 2 (Sim-Simple)` 后，像素 RL 跌至 `10.5%`、传统视觉伺服跌至 `14.3%`，而并行模块化 JEPA 保持 **`51.5%`**；
  - 进入多阶段三维接触与局部观测 `Tier 3 (Sim-Hard)` 后，四条通过线全部跌至 **`5.3%–18.0%`**，即使当前最强的 JEPA 基线也诚实回落至 **`27.3%–30.5%`**，证明基准**绝不刷满、留有巨大开放科研纵深**。

---

## 二、`Part II · What JEPA?` — 类 LLM 三阶段训练（`Pretrain → SFT → RL`）与 `512` 世界并行提速

![3-Stage JEPA Pipeline & 512-World Parallel Speed](../assets/fig_2_why_naive_jepa_fails.png)

- **结论 2（三维仿真与浏览器下的三阶段现象）**：
  1. `Stage 1 Pretrain`（纯无标签动作动力学 + `CEM-L2`）：主榜总分仅 **`39.2`**（在 `PandaDoor-3D` 弹簧门锁与 `Chromium` 多标签网页上均为 `0%`），过不了 `49.6` 守门线；
  2. `Stage 2 + SFT`：总分跃升至 **`70.9`**（`PandaLift-3D 59.5%`、`PandaDoor-3D 73.8%`、`DungeonKeyLava3D 55.6%`）；
  3. `Stage 3a + Unanchored RL (β=0)`：不加策略先验约束在潜空间最大化想象奖励，在 3D `PandaDoor` 上从 `73.8%` **直接崩盘至 `0.0%`**，总分跌回 `48.9`（未过守门线）；
  4. `Stage 3b + KL-Anchored RL (β=0.40)`：稳住 3D `PandaDoor`（`73.8% ± 6.7%`）并将 Chromium `CUA` 从 `9.3%` 提升至 `15.2%`（`Robust = 88.2` 全场最高），但同时暴露出 3D `PandaLift` 精细夹爪闭合驻留阶段标量奖励头过早诱导抬升的问题——直接引出社区 **`TODO-B2: Latent-GRPO / DPO`**。
- **结论 3（`512` 世界并行吞吐）**：`BatchedFleetJEPAPlanner` 在同等硬件环境下单步推进 `512` 并发世界仅 **`53.8 ms`**（比 `1.03B DiT MPC` 的 `21.6 s` 快 **`401×`**，比 `Qwen3.5-2B` 的 `4.35 s` 快 **`81×`**）。

---

## 三、`Why JEPA?` 细项拆解：潜空间多步规划赢在哪里、又在哪里尚未饱和？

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

## 四、`Why JEPA?` 进阶对照：Few-Step DiT 蒸馏 & `Qwen3.5-2B + JEV Head`（3 Seeds: `42, 123, 2026`）

为进一步检验“**如果给 DiT 做少步蒸馏加速、给 Qwen 接上 JEV 潜空间世界/规划头会怎样？**”，我们在同等硬件与预算下补充了完整 3-Seed 实验（原始数据：[`benchmarks/v15_fewstep_dit_and_qwen_jev_head.json`](../benchmarks/v15_fewstep_dit_and_qwen_jev_head.json)）：

1. **Few-Step DiT（朴素少步 vs `2-Rectified Flow + 一致性蒸馏`）**：
   - **朴素 `1-Step` 欧拉截断崩塌**：不经蒸馏直接把 10 步流模型截断为 1 步，在双峰与接触任务上发生均值模糊（`Overall` 从 `49.6` 跌至 `41.8`，`ChromiumDeploy` 从 `52.8% → 25.0%`）。
   - **`2-Step Reflow` 蒸馏将非 JEPA 通过线推高至 `51.5`**：`512` 世界直出策略耗时降低 **`7.9×`**（`529.6 ms → 67.3 ms`，1 步仅 `33.8 ms`），同时保住 `VoxelArena-3D (88.9%)` 与 `ChromiumDeploy (52.8%)`，使 DiT 综合总分升至 **`51.5`**。
   - **但做多步反事实规划（MPC）时，1 步 1B DiT 仍慢 `44.4×`**：即便降到 **`1-Step`**，用 `1.033B DiT` 在 512 世界展开 `N=16 × H=4` 规划单步仍需 **`2,388.6 ms`（`2.39 s`）**，比仅编码一次、在轻量潜空间推演的编译并行 JEPA（**`53.8 ms`**）慢 **`44.4×`**；而无搜索的纯反应式 2 步 DiT 在三维钥匙迷宫 POMDP 上仍为 `0.0%`。
2. **`Qwen3.5-2B + JEV Head`（把 `Qwen` 综合分从 `43.4 → 53.2 → 63.9`，`Sim-Hard` 达 `30.6%`）**：
   - **机制发现（VLM 目标解耦律）**：若把 24 层 `Qwen3.5-2B` 的原始隐状态直接塞进 JEPA 预测目标 $z_{t+1}^{\text{tgt}}$，相邻帧高层语义高频抖动会严重干扰多步推演（`ChromiumDeploy` 从 `38.9%` 掉到 `19.4%`）；将 **空间动力学流形 $z_t \to z_{t+1}$ 与 Qwen 语义子目标/策略/护栏条件化解耦**后，训练与多步测试展开完全零偏移。
    - **直出 `MLP Head`（`53.2`）vs `+ JEV Head`（`63.9`）**：相比自回归吐动作 token（`206 ms/步`，总分 `43.4`），单次前向直出连续 `MLP`（`17.4 ms/步`）打通了三维连续控制（`PandaDoor-3D` 达 `52.8%`，总分 `53.2`），但缺乏前瞻与安全剪枝（`ChromiumFilter 0%`、迷宫安全率 `36.1%`）；接上 **`JEV Head` 多步潜空间规划与 `OpenJev` 护栏**后（`27.2 ms/步`，512 世界 `445.7 ms`，快自回归 Qwen `9.8×`），准确率 `Acc` 从 `22.6` 跃升至 **`37.8`**（**`Sim-Hard` 达全场最高 `30.6% ± 1.3%`**，`ChromiumFilter` `0% → 25.0%`，`PandaDoor-3D` 光照/机位 OOD 保持率从 `34.8%` 提至 `75.0%`），强力印证了 **VLM 慢语义 × JEPA 快潜空间世界模型** 的天然互补性！

---

## 五、`What JEPA?` 核心机制：15 组开源防坍缩与潜空间稳定化消融及致谢（3 Seeds: `42, 123, 2026`）

![15-Method Anti-Collapse Zoo Ablation](../assets/fig_5_anti_collapse_ablation.png)

为彻底厘清开源社区主流非对比/世界模型防坍缩技巧在控制任务中的真实表现，我们在同等硬件与预算下以相同骨干（`ConvSpatialEncoder` + `AdaLNSpatialBlock`）与公平两阶段协议（`460` 步表征/动力学训练 + `220` 步固定表征空间读出 + `CEM` 规划）评测了 **15 组方案 × 3 随机种子 × 4 项三维/浏览器任务**（代码：[`latentlab/models/anti_collapse_zoo.py`](../latentlab/models/anti_collapse_zoo.py)，单文件沙盒：[`examples/06_anti_collapse_zoo_playground.py`](../examples/06_anti_collapse_zoo_playground.py)，原始账本：[`benchmarks/v16_anti_collapse_zoo_ablation.json`](../benchmarks/v16_anti_collapse_zoo_ablation.json)）：

| 方案 | 族系 | Readout Grad → Enc | `Voxel3D` | `ChromUI` | `Lift3D` | `Door3D` | **Clean 均分** | **Dist/OOD** | `Std` | `eRank` | `Ctrl-Var` | `IDM R²` | 致谢开源 GitHub 仓库 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Unregularized` | 对照组 | Detached | 12.5% | 0.0% | 0.0% | 0.0% | `3.1 ± 2.6%` | `4.2%` | 0.0002 | 48.8 | 0.0% | 0.0% | — |
| `SimSiam` | I. 非对称/动量 | Detached | 66.7% | 50.0% | 0.0% | 4.2% | `30.2 ± 17.0%` | `15.6%` | 0.7945 | 3.7 | 48.7% | 34.9% | [facebookresearch/simsiam](https://github.com/facebookresearch/simsiam) |
| `EMA + Target LN` | I. 非对称/动量 | Detached | 50.0% | 12.5% | 0.0% | 8.3% | `17.7 ± 2.9%` | `14.6%` | 0.1333 | 24.8 | 54.5% | 37.9% | [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa) · [vjepa2](https://github.com/facebookresearch/vjepa2) · [mila-iqia/spr](https://github.com/mila-iqia/spr) |
| `DINO Centering` | I. 非对称/动量 | Detached | 75.0% | 20.8% | 0.0% | 4.2% | `25.0 ± 9.2%` | `14.6%` | 0.2036 | 22.5 | 50.8% | 38.3% | [facebookresearch/dino](https://github.com/facebookresearch/dino) · [dinov2](https://github.com/facebookresearch/dinov2) |
| `Barlow Twins` | II. 协方差/白化 | Detached | 41.7% | 0.0% | 8.3% | 0.0% | `12.5 ± 2.6%` | `14.6%` | 0.0392 | **147.8** | 32.7% | 38.4% | [facebookresearch/barlowtwins](https://github.com/facebookresearch/barlowtwins) |
| `VICReg (EB-JEPA)` | II. 协方差/白化 | Detached | 70.8% | 0.0% | 8.3% | 4.2% | `20.8 ± 2.9%` | `17.7%` | 0.9278 | 59.1 | 9.3% | 33.0% | [facebookresearch/vicreg](https://github.com/facebookresearch/vicreg) · [eb_jepa](https://github.com/facebookresearch/eb_jepa) · [vicregl](https://github.com/facebookresearch/vicregl) |
| `W-MSE Whitening` | II. 协方差/白化 | Detached | 16.7% | 0.0% | 4.2% | 0.0% | `5.2 ± 3.9%` | `4.2%` | 0.2757 | 5.3 | 14.3% | 17.6% | [htdt/self-supervised](https://github.com/htdt/self-supervised) · [vturrisi/solo-learn](https://github.com/vturrisi/solo-learn) |
| `MMCR Capacity` | II. 协方差/白化 | Detached | 0.0% | 12.5% | 0.0% | 0.0% | `3.1 ± 4.4%` | `4.2%` | 0.1958 | 28.7 | 10.6% | 37.6% | [ThomasYerxa/mmcr](https://github.com/ThomasYerxa/mmcr) |
| `Align & Uniform` | III. 分布/单纯形 | Detached | 0.0% | 25.0% | 0.0% | 0.0% | `6.2 ± 8.8%` | `11.5%` | 0.2367 | 80.1 | 2.8% | 38.0% | [ssnl/align_uniform](https://github.com/ssnl/align_uniform) |
| `SimNorm (TD-MPC2)` | III. 分布/单纯形 | Task-Grounded | 41.7% | 0.0% | 4.2% | 29.2% | `18.8 ± 11.7%` | `10.4%` | 0.1764 | 32.1 | 52.0% | **41.7%** | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) · [lavoiems/simplicial-embeddings](https://github.com/lavoiems/simplicial-embeddings) |
| **`SIGReg (LeWM)`** | III. 分布/单纯形 | Detached | 75.0% | 16.7% | 4.2% | 20.8% | **`29.2 ± 6.4%`** | **`19.8%`** | 0.9134 | 19.5 | 16.8% | 38.6% | [galilai-group/lejepa](https://github.com/galilai-group/lejepa) · [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) |
| `SADL` | III. 分布/单纯形 | Detached | 54.2% | 12.5% | 4.2% | 12.5% | `20.8 ± 6.4%` | `5.2%` | 0.6133 | 35.3 | 19.8% | 39.5% | [zju3dv/SADL](https://github.com/zju3dv/SADL) |
| `DISReg + C-SWM` | IV. 动态/控制感知 | Detached | 83.3% | 0.0% | 0.0% | 4.2% | `21.9 ± 0.0%` | `9.4%` | 0.7456 | 30.8 | 21.8% | 25.8% | [mkarmann/motion-jepa](https://github.com/mkarmann/motion-jepa) · [tkipf/c-swm](https://github.com/tkipf/c-swm) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) |
| **`DINO-WM (Frozen)`** | IV. 动态/控制感知 | Frozen Enc | **100.0%** | **87.5%** | 0.0% | **50.0%** | **`59.4 ± 8.8%`** | **`36.5%`** | 0.4130 | 18.9 | 23.1% | 22.2% | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) · [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |
| **`EMA+SIGReg+HA-CALI`** | IV. 动态/控制感知 | Task-Grounded | 95.8% | 37.5% | **45.8%** | 29.2% | **`52.1 ± 1.5%`** | **`32.3%`** | **0.9495** | 10.2 | **71.0%** | 33.3% | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) · [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) · [danijar/dreamerv3](https://github.com/danijar/dreamerv3) |

### 4 条防坍缩初步实验观察与工程建议（Preliminary Observations）
1. **警惕空间 Token 展平带来的“位置编码假方差”**：在 ViT / Conv-ViT 空间 JEPA 中，若直接将 `(B, S, D)` 展平为 `(B*S, D)` 再计算 `VICReg / SIGReg / BatchNorm`，固定空间位置编码 `pos[1, S, D]` 会在编码器完全忽略输入图像时伪造满秩方差；**必须先沿 Batch 维 `dim=0` 逐位置中心化 `z - z.mean(dim=0, keepdim=True)`**。
2. **仅看 `eRank` 会漏判 100% 坍缩**：无正则基线 `Std = 0.0002`（100% 死通道），但因奇异值归一化尺度不变，浮点底噪的 `eRank` 仍高达 `48.8`；必须联合监控 **`Std` + `Ctrl-Var %`（动作可控能量占比）**。
3. **无 EMA 纯自监督首选 `SIGReg`，切忌直接用硬白化 `W-MSE` 做欧氏 CEM**：硬 Cholesky 白化与超球均匀排斥（`Align-Uniform`）虽能拉高谱秩，却扭曲了局部平滑动作距离度量（均分跌至 `5.2%–6.2%`）；`SIGReg`（`29.2%`）保住了局部高斯几何，在无 EMA 组全面领先。
4. **冻结预训练 `DINO-WM` 与从头控制接地 `HA-CALI` 呈现精准互补**：冻结 `DINOv2` 在宏观三维导航（`100%`）与网页布局（`87.5%`）上极强，但对毫米级夹爪闭合接触完全失明（`Lift3D = 0.0%`）；`EMA + SIGReg + HA-CALI` 将可控方差比提升至 **`71.0%`**，攻克 `Lift3D`（**`45.8%`**）并取得全场最稳跨种子方差（**`±1.5%`**），直接指向 **`Stage-1 预训练 ViT + Stage-2 HA-CALI LoRA`** 的大规模融合路线。

### 5.1 2×2 归因消融：拆分 `EMA`、`HA-CALI` 与 `Readout Grad → Enc`（3 Seeds，`v16b`）

回应 [GitHub Issue #1](https://github.com/WayneJin0918/LatentLab/issues/1) 关于 15 方法表中 `Detached` 与 `Task-Grounded` 读出梯度归因透明度的建议，我们在完全相同的 4 个环境与 3 随机种子上补跑了 6 组受控因子消融（[`benchmarks/v16b_hacali_readout_grad_attribution_ablation.json`](../benchmarks/v16b_hacali_readout_grad_attribution_ablation.json)）：

| 归因组 | EMA | HA-CALI | Readout Grad → Enc | `Voxel3D` | `ChromUI` | `Lift3D` | `Door3D` | **Clean 均分** | **Dist/OOD** | `Ctrl-Var` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SIGReg` (No EMA) | ✗ | ✗ | Detached | 54.2% | 4.2% | 12.5% | 12.5% | `20.8 ± 5.3%` | `10.4%` | `27.8%` |
| `SIGReg` (No EMA) | ✗ | ✗ | Task-Grounded | 58.3% | 29.2% | 0.0% | 33.3% | `30.2 ± 21.7%` | **`29.2%`** | `39.2%` |
| `EMA + SIGReg` | ✓ | ✗ | Detached | 91.7% | 16.7% | 0.0% | 16.7% | `31.3 ± 5.1%` | `25.0%` | `67.6%` |
| `EMA + SIGReg` | ✓ | ✗ | Task-Grounded | 83.3% | 29.2% | **33.3%** | 16.7% | `40.6 ± 2.6%` | `25.0%` | **`72.5%`** |
| `EMA + SIGReg + HA-CALI` | ✓ | ✓ | Detached | 91.7% | 25.0% | 4.2% | 16.7% | `34.4 ± 9.2%` | `24.0%` | `70.3%` |
| **`EMA + SIGReg + HA-CALI`** | ✓ | ✓ | **Task-Grounded** | **91.7%** | **41.7%** | 29.2% | 16.7% | **`44.8 ± 7.8%`** | `27.1%` | `66.0%` |

- **三项增益严格可加**：在相同 `Detached` 读出下，加入 `EMA` 将均分由 `20.8% → 31.3%`（`+10.5 pts`，`Ctrl-Var +39.8 pts`）；允许 `Task-Grounded` 读出梯度反传带来最大单项增幅（`+9.3–10.4 pts`，并打通 `PandaLift-3D` 抓取）；在严格对齐读出梯度模式后，`HA-CALI` 辅助子空间仍稳定提供 **`+3.1 pts`**（Detached）与 **`+4.2 pts`**（Task-Grounded）净增益，使完整组合达到最高 `44.8%`。

---

## 六、`Latent-GRPO` 潜空间 RL 探针消融：精确对角高斯 KL + `tanh`-Squashed Normal（3 Seeds，`v17b`）

同步采纳 Issue #1 对 [`latentlab/infra/rl_infra.py`](../latentlab/infra/rl_infra.py) 的两项数学修正（闭式对角高斯 KL 覆盖方差漂移 + `tanh`-squashed Normal Jacobian `log_prob`）后，我们重跑了 3-Seed（`42, 123, 2026`）`2,048` 并发世界 RL 探针并拆出 `KL-Only` vs `Pessimism-Only` vs `KL + Pessimism`（[`benchmarks/v17b_rl_infra_fixed_kl_and_ablation.json`](../benchmarks/v17b_rl_infra_fixed_kl_and_ablation.json)，吞吐 **`429.2k` 想象步/秒**）：

| 配置（`2,048` 并发世界 × 3 Seeds） | 真实物理回报 | 奖励陷阱触发率 | 终态对角高斯 `KL` | 机制解读 |
| :--- | :---: | :---: | :---: | :--- |
| `SFT Init`（参考锚点策略） | `-11.01 ± 0.18` | `0.00%` | `0.00` | 保守安全基线 |
| `Unanchored RL`（`β=0, α=0`） | `-82.16 ± 13.30` | `36.49 ± 3.49%` | `310.88 ± 34.75` | 策略剧烈发散并崩盘 |
| `KL-Only RL`（`β=0.22, α=0`） | `-107.35 ± 4.41` | **`99.87 ± 0.18%`** | `11.33 ± 0.29` | 仅靠 KL 无法压制 `+5.5` 幻觉奖励洞，反而更稳地钻入陷阱 |
| `Pessimism-Only RL`（`β=0, α=3.2`） | **`-7.21 ± 0.28`** | `0.50 ± 0.26%` | `69.27 ± 7.47` | **悲观集成主导陷阱阻断**，但策略仍大幅偏离 SFT 先验 |
| **`KL + Pessimism`（`β=0.22, α=3.2`）** | **`-7.79 ± 0.08`** | **`0.00 ± 0.00%`** | **`6.21 ± 0.25`** | 较 SFT 真实回报 **`+29.3%`**、全种子零陷阱、KL 漂移压缩 **`11.2×`** |

> **共享主干共模偏差提示**：`PessimisticEnsemblePredictor` 在共享 `base_predict_fn` 上附加轻量 adapter 估算分歧度，若共享预测主干本身在 OOD 区域存在共模偏差，仍可能出现 `disagreement ≈ 0`，因此在真实扩展任务中需配合独立主干集成或 `HallucinationCalibrationBuffer` 在线回流校准（`TODO-RL-2`）。

---

## 七、`LatentBench-Robo` P0 分赛道实测（`v1.8`，3 Seeds · `4× H200`）

> 完整分赛道子榜手册见独立目录：**[`latentbench-robo/README_ZH.md`](../latentbench-robo/README_ZH.md)**（[English](../latentbench-robo/README.md)）

![LatentBench-Robo Track-Separated Success Rate & Latency](../assets/fig_6_latentbench_robo_p0.png)

为验证垂直子榜拆分并公平评估社区主流具身世界模型，我们在与 `v1.4` 完全一致的 **5 项真实 3D MuJoCo 7-DoF Franka Panda 任务**、相同离线数据量（`2,600` 步转移/任务）与相同 3 随机种子（`42, 123, 2026`）下，实测了 **6 组 Robo P0 社区方案**（复现脚本：[`run_v18_robo_p0_community_suite.py`](../scripts/repro/run_v18_robo_p0_community_suite.py)，原始账本：[`benchmarks/v18_robo_p0_community_suite.json`](../benchmarks/v18_robo_p0_community_suite.json)）。下表严格按 **权重作用域（Specialist / Zero-Train / Generalist）× 训练范式（Zero-Shot / Frozen+SFT / Scratch+SFT / Offline RL / No-SFT）** 分赛道并以 **纯闭环成功率 `SR Acc (%)`** 为主排序指标（*Comp.* 为含速度/安全/OOD `R²` 的副综合分）：

| 赛道 | 方案（`LatentBench-Robo`） | 作用域 | 训练范式 | `Lift%` | `Wipe%` | `Door%` *(H)* | `Stack%` *(H)* | `Pick%` *(H)* | **`SR Acc%`** | 延迟 | OOD `R²` | *Comp.* | 开源仓库致谢 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Track A`** | PassLine · Classical Visual Servo | `Zero-Train` | `Zero-Shot` | 0.0 | **9.5** | 0.0 | 0.0 | 0.0 | **`2.2%`** | `2.20 ms` | 18.0 | *30.8* | 零训练视觉伺服 (`v1.4`) |
| **`Track B`** | **DINO-WM (冻结 `DINOv2-S/14`)** | `Specialist` | `Frozen+SFT` | 0.0 | **40.5** | **57.1** | **2.4** | **9.5** | **`21.7%`** | `42.5 ms` | 14.5 | *36.6* | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) |
| **`Track B`** | **V-JEPA 2-AC (冻结 `ViT-g`)** | `Specialist` | `Frozen+SFT` | **7.1** | 4.8 | 0.0 | 0.0 | 0.0 | **`2.7%`** | `127.0 ms` | **17.2** | *21.2* | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) · [jepa-wms](https://github.com/facebookresearch/jepa-wms) |
| **`Track C1`** | **LatentLab · HA-CALI H-JEPA (SFT)** | `Specialist` | `Scratch+SFT` | **59.5** | **16.7** | 73.8 | 0.0 | 0.0 | **`30.7%`** | `14.5 ms` | 12.0 | *45.1* | LatentLab (`v1.4`) |
| **`Track C1`** | **LatentLab · Full Modular + OpenJev** | `Specialist` | `Scratch+SFT` | 50.0 | 14.3 | **78.6** | 0.0 | **2.4** | **`29.3%`** | `2.90 ms` | 12.0 | ***48.4*** | LatentLab (`v1.4`) |
| **`Track C1`** | **INTACT-Zero (社区开源版 · Direct)** | `Specialist` | `Scratch+SFT` | 11.9 | 0.0 | 0.0 | 0.0 | 0.0 | **`2.7%`** | **`1.31 ms`** | 5.7 | *30.4* | [vanwayplus/open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) |
| **`Track C1`** | INTACT-Zero (+Local CEM & OpenJev) | `Specialist` | `Scratch+SFT` | 0.0 | 2.4 | 0.0 | 0.0 | 0.0 | `0.5%` | `4.17 ms` | 5.7 | *25.5* | 社区版 INTACT-Zero + 局部 CEM |
| **`Track C2`** | **PassLine · Flow-Diffusion (DiT)** | `Specialist` | `Scratch+SFT` | **28.6** | **26.2** | **54.8** | 0.0 | 0.0 | **`22.4%`** | `66.2 ms` | **46.0** | ***40.0*** | LatentLab (`v1.4`) |
| **`Track C2`** | PassLine · Pixel RL (Offline IQL) | `Specialist` | `Offline RL` | 0.0 | 4.8 | 7.1 | 0.0 | 0.0 | `2.4%` | **`1.90 ms`** | 24.0 | *29.3* | LatentLab (`v1.4`) |
| **`Track C2`** | TD-MPC2 (`SimNorm` + Q/Pi MPPI) | `Specialist` | `Offline RL` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `0.0%` | `9.09 ms` | 4.4 | *23.4* | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) |
| **`Track D`** | LeWorldModel (`LeWM · SIGReg`) | `Specialist` | `No-SFT` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **`0.0%`** | `27.0 ms` | 6.3 | *21.3* | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) |
| **`Track G`** | *（开放认领 · 单权重多任务通才）* | `Generalist` | `Zero-Shot / SFT` | — | — | — | — | — | — | — | — | — | `OpenPI / π0`、`VLA-JEPA`、`WorldVLA` |

### 4 条关键实证发现
1. **社区开源版 `INTACT-Zero` 的速度红利与无记忆边界**：4-Slot `IntentActionActor` 免搜索单步仅 **`1.31 ms`（`763 Hz`）**，比 `CUDAGraph CEM` 快 `2.2×`、比 `1B DiT` 快 `50×`、比 `V-JEPA 2-AC` 快 `97×`，在 `PandaLift-3D` 取得 `11.9%`（单种子峰值 `28.6%`）；同时在真实 `openai/clip-vit-base-patch32` 零模板语言切空间探针上，语料居中将任务间原始余弦相似度从 `0.7145` 拉开至 `-0.2483`，未见改写指令达到 **`val_cos = 0.7507`、`val_cka = 0.8596`、`5-way R@1 = 80.0%`**。但在无本体感知与无任务记忆的 64×64 纯像素低数据下，多阶段门锁与堆叠任务（`Door / Stack / PickPlace`）仍为 `0.0%`，与 `open_solved_jepa` 原仓库审计结论完全一致。
2. **冻结 `DINO-WM` 率先攻破双物块堆叠与杂物分拣前沿**：凭借预训练 `DINOv2` 物体与几何表征，`DINO-WM` 在 `PandaWipe-3D`（**`40.5%`**）、`PandaStack-3D`（**`2.4%`**）与 `PandaPickPlace-3D`（**`9.5%`**）全部刷新当前最高分，并拿下 `PandaDoor-3D` `57.1%`，却在毫米级夹爪闭合 `PandaLift-3D` 保持 `0.0%`。
3. **冻结 `V-JEPA 2-AC` 破冰 3D 抓取并拿下最高 OOD 物理接地 `R²`（`17.2%`）**：视频预训练动态特征使其突破 `DINO-WM` 在 `Lift3D` 的零分墙（`7.1%`），且在相机/光照 OOD 下 3D 状态解码 `R²` 达 `17.2%`（`Wipe OOD R² = 66.7%`）；但 `ViT-g` `127.0 ms/步` 推理开销与 `6×6` 粗空间池化限制了其门锁精细接触。
4. **纯离线无先验的 `LeWM`（纯 L2-CEM）与 `TD-MPC2`（离线池化 SimNorm）在 2.6k 帧 7-DoF 三维操作上失灵**：尽管 `LeWM` 在 `PandaDoor` 保留了高达 `80.5%` 的 ID 物理状态 `R²`，缺乏动作可控瓶颈（`HA-CALI`）或在线交互回放使其闭环规划落回 `0.0%`。

---

## 八、`LatentBench-Robo v2.0` 进阶子榜：10 项 JEPA 定制任务全员 SFT 对比（含 `LeWAM` & `LeWM`，3 Seeds · `4× H200`）

> 完整 10 任务协议与快速测试指南见 **[`latentbench-robo/README_ZH.md`](../latentbench-robo/README_ZH.md)**（[English](../latentbench-robo/README.md)），原始 3-Seed 全员 SFT 账本：[`benchmarks/v20_robo_v2_with_lewam_sft.json`](../benchmarks/v20_robo_v2_with_lewam_sft.json)（基础 6 模型归档：[`v19`](../benchmarks/v19_robo_v2_jepa_suite.json)）。

![LatentBench-Robo v2.0 Unified SFT Leaderboard incl. LeWAM & LeWM](../assets/fig_7_latentbench_robo_v2.png)

针对 `v1.8` 纯像素 `64×64` 存在多阶段零分死区且部分社区方案无 SFT 的问题，**`LatentBench-Robo v2.0`** 将接口升级为统一零下载 **`Robo-Std`（`128×128` 独立双摄 + `8D` 本体 + `4D/7D/8D` 动作 + 语言）**，扩展为 **10 项 JEPA 定制任务（5 Simple + 5 Hard，含 `7-DoF SE(3)` 扰动与 `14-DoF` 双臂同步抬锅）**，并在严格相同的 `2,400` 步数据与 `540` 步 **SFT** 预算下评测全部社区方案（含最新 **`LeWAM`** [`MinghaoFu/lewam`, `arXiv:2610.12818`] 与 **`LeWM + SFT`** [`lucas-maes/le-wm`]）。下表采用**统一单表并清晰标注 `Baseline` / `社区 Specialist` / `Generalist *` 三类角色**：

| 角色标注 | 方法（`*` = 跨领域通才 Generalist） | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** | `OOD / 未见%` | 延迟 | *Comp.* | 关键胜区与机制结论 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`社区 Specialist`** | **LeWAM（`+Noise-Steer MPC` · SFT）** | 58.3% | 34.4% | **`45.2%`** | **`37.9%`** | `6.32 ms` | ***61.0*** | **全场总榜与 OOD 双第一**：`CausalLock Door 83.3%`、`CamShift 52.8%`，噪声空间转向 MPC 提分 `Hard +6.1% / OOD +5.8%` |
| **`Baseline`** | **Baseline · Flow-Diffusion（SFT）** | 52.8% | **36.7%** | **`43.9%`** | 33.3% | `2.92 ms` | *60.9* | 领跑 `7D-SE3 69.4%` 与 `14D双臂 27.8%`；未见反义改写跌至 `25%` |
| **`社区 Specialist`** | **LeWAM（`Flow-JEPA` 直出 · SFT）** | 60.6% | 28.3% | **`42.8%`** | 32.1% | `4.25 ms` | *59.6* | 夺得 `HazardZone 83.3%` 第一、`14D双臂 22.2%` |
| **`社区 Specialist`** | **DINO-WM（冻结 `DINOv2` · SFT）** | **67.2%** | 18.3% | **`40.3%`** | 33.3% | `6.91 ms` | *57.4* | 统治 `Simple-5T`（`Distractor 69.4%`、`Bifurc 100%`、`Occlusion 66.7%`） |
| **`社区 Specialist`** | **LeWM（`SIGReg` 无 EMA · SFT）** | 42.8% | 28.3% | **`34.8%`** | 32.5% *(93%)* | **`2.00 ms`** | *57.9* | 补齐 SFT 后从 `0% → 34.8%` 且全场最快，拿下 `Stack 27.8%` 与 `Clutter 66.7%` 双第一 |
| **`Generalist *`** | **LatentLab · HA-CALI + GRU `*`（SFT）** | 39.4% | 13.9% | **`25.4%`** | 24.6% *(97%)* | `2.53 ms` | *52.3* | 跨领域通才 `97%` OOD 留存，`HazardZone 72.2% / Occlusion 41.7% / Door 44.4%` 均胜 Baseline |
| **`社区 Specialist`** | **TD-MPC2（`SimNorm` MPPI · SFT）** | 31.1% | 0.6% | **`14.3%`** | 10.4% | `3.87 ms` | *42.0* | 接入 `8D` 本体后升至 `WipeHaz 63.9%`、`Bifurc 91.7%` |
| **`社区 Specialist`** | **INTACT-Zero（社区版 · 语言 · SFT）** | 11.7% | 0.0% | **`5.2%`** | 5.8% *(>100%)* | `2.84 ms` | *40.0* | 未见反义改写 **`50.0% → 50.0%`** 零掉点 |
| `社区 Specialist` | INTACT-Zero（社区版 · 视觉 · SFT） | 8.3% | 0.6% | `4.1%` | 3.3% | `2.28 ms` | *36.0* | `439 Hz` 高频直出，`7D-SE3` 破零（`2.8%`） |
