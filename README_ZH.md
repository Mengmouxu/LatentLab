<div align="center">
  <img src="assets/logo_latentbench.png" alt="LatentBench" width="470" />

  <p><b>面向 JEPA 世界模型的三级分层（Toy 隔离 / Sim-Simple / Sim-Hard）× 四领域 × 五维指标开源评测基准与社区实验台</b></p>

  <p>
    <a href="examples/04_latentbench_leaderboard.py"><b>三级排行榜 &amp; 插件 API</b></a> ·
    <a href="demo/index.html"><b>交互排行榜 &amp; 沙盒</b></a> ·
    <a href="docs/ROADMAP.md"><b>12 项 Hard-Track 社区召集令</b></a> ·
    <a href="docs/RESULTS.md"><b>v1.4 实测实验手册</b></a> ·
    <a href="README.md"><b>English</b></a>
  </p>
</div>

<p align="center">
  <img src="assets/latentbench_8x8_showcase.gif" alt="LatentBench v1.4 8x8 3D MuJoCo, Chromium & 3D Dungeon Rollouts" width="100%" />
</p>

---

## 为什么做 `LatentBench v1.4`？（拒绝用 2D Toy 冒充真实仿真能力）

现有世界模型评测要么停留在 **2D 几何小球 / 几十局少样本 Toy**，要么只汇报单步潜空间误差/`eRank`（极易被假高秩坍塌欺骗）。`LatentBench v1.4` 将四大领域（**`CUA` · `Robo` · `Gaming` · `Grounding`**）严格拆分为**三级真实度与难度阶梯（3-Tier Taxonomy）**，并在主榜评分中**彻底剥离 `Tier 1 (Toy)`**（主榜 `Acc = 45% × Sim-Simple + 55% × Sim-Hard`）：

<p align="center">
  <img src="assets/fig_4_3tier_progression.png" alt="LatentBench v1.4 3-Tier Realism & Difficulty Ladder" width="92%" />
</p>

| 分层阶梯 | 定位与计分权重 | 四大领域（`Robo` / `CUA` / `Gaming` / `Grounding`）实际运行引擎与任务 |
| :--- | :---: | :--- |
| **`Tier 1 · Toy`** *(单独隔离)* | **仅作 `<5s` 机制诊断**<br>*(不计入主榜总分)* | `2D Push-T`、`TwoRoomWall`、`2D Latch`、`2D Canvas GUI`、`7×7 单箱`、`2048` —— 用于秒级复现假高秩坍塌与同色干扰物方差劫持。 |
| **`Tier 2 · Sim-Simple`** *(已全量上线)* | **标准仿真单任务**<br>*(主榜权重 `45%`)* | **3D MuJoCo `7-DoF Franka Panda`**（`PandaLift-3D` 三维抓取抬升、`PandaWipe-3D` 接触力擦拭）· **真实无头 Chromium DOM**（Cookie 滚动部署、高危按钮过滤）· **3D 透视神殿 & `8×8` 双箱死锁** · **三维末端 `SE(3)` 姿态 `R²` & 3-Pair ARC**。 |
| **`Tier 3 · Sim-Hard`** *(首批已造 + 社区召集)* | **多阶段接触 / 暗黑网页 / POMDP**<br>*(主榜权重 `55%`)* | **已造首批核心集**：`PandaDoor-3D`（弹簧把手旋转 `≥1.05 rad` 解锁拉门）、`PandaStack-3D`（双方块堆叠 + 腕部相机画中画 + 光照 OOD）、`PandaPickPlace-3D`（跨隔板多格分拣）、`ChromiumIncidentConsole-Hard`（钓鱼弹窗→跨标签全 DOM 跳变→删库陷阱规避）、`DungeonKeyLava3D-Hard`（寻钥匙→躲移动哨兵与岩浆→开铁门 POMDP）、`3-Box 9×9` 死锁、`Depth-5` 随机调色板 ARC + `384px LIBERO/ViZDoom/Mind2Web`。<br>**社区开放召集**：双臂 `RoboTwin 2.0`、`RoboCasa` 厨房移动操作、`OSWorld`、`Crafter` 千步科技树等 **12 项 Hard 扩展任务**（见 [`docs/ROADMAP.md`](docs/ROADMAP.md)）。 |

---

## 官方三级 × 四域 × 五维排行榜（3 Seeds: `42, 123, 2026`）

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="LatentBench v1.4 Anti-Toy Overall Score & 3-Tier Realism Dropoff" width="100%" />
</p>

| 类别 / 基线（主榜 `Acc` 仅计 `Sim-Simple + Sim-Hard`，不含 Toy） | `Toy` *(诊断)* | `Sim-Simple` | `Sim-Hard` | `CUA` | `Robo` | `Game` | `Grnd` | `Acc` | `Spd` | `Eff` | `Rob` | **`OVERALL` (±SD)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **通过线 1 · `Pixel RL`** *(PPO / SAC / Offline IQL)* | `24.3` | `10.5` | `5.3` | `0.0` | `2.4` | `16.9` | `11.3` | `7.6` | `85.5` | `4.2` | `25.2` | **`26.9`** *(±1.7)* |
| **通过线 2 · `Classical CV + MPC`** *(视觉伺服 / A\*)* | `41.5` | `14.3` | `15.0` | `0.0` | `2.1` | `36.0` | `20.6` | `14.7` | `83.9` | `36.0` | `45.9` | **`40.6`** *(±1.2)* |
| **通过线 3 · `Qwen3.5-2B`** *(2.21B VLM + LoRA)* | `25.1` | `28.2` | `18.0` | **`37.0`** | `4.0` | `13.0` | `36.4` | `22.6` | `34.6` | `64.6` | `62.4` | **`43.4`** *(±2.1)* |
| **通过线 4 · `1.03B DiT Diffusion`** *(流扩散策略 / MPC)* | `46.6` | `41.2` | `17.8` | `20.8` | `22.4` | `27.5` | `42.7` | `28.4` | `47.0` | `74.7` | `61.1` | **`49.6`** *(±9.0, **最高通过线**)* |
| **结论 1 · 基础搜参**：未调优 (`50.7`) → **调优 Base JEPA (`8e-4 + SIGReg`)** | `62.1` | `46.7` | **`30.5`** | `9.3` | **`30.7`** | **`70.6`** | `40.5` | `37.8` | `80.2` | **`100.0`** | `86.7` | **`50.7 → 70.9`** *(±5.4)* |
| **结论 2 · 类 LLM 三阶段**：`Pretrain` (`39.2`) → `+SFT` (`70.9`) → **无锚定 vs `+KL RL`** | `59.1` | `38.2` | `26.3` | `15.2` | `16.6` | `50.6` | `44.3` | `31.7` | `80.2` | `90.6` | **`88.2`** | **`48.9 (崩) → 67.3`** *(±5.1)* |
| **结论 3 · 并行基建**：Python 循环 (`61.7`) → **`512×` 编译并行 JEPA** | `58.6` | **`51.5`** | `27.3` | `12.4` | `29.3` | `66.7` | **`44.3`** | **`38.2`** | **`99.0`** | **`100.0`** | `87.6` | **`75.1`** *(±4.2, **快 DiT 401×**)* |
| **结论 4 · 可选 Trick 方差**：无 EMA (`38.5`) → 缺模块 (`64.4`) → **全模块 JEPA** | `58.1` | **`51.5`** | `27.3` | `12.4` | `29.3` | `66.7` | **`44.3`** | **`38.2`** | **`99.0`** | **`100.0`** | `86.7` | **`74.8`** *(±4.2)* |

<p align="center">
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="3-Stage JEPA Pipeline & 512-World Parallel Speed" width="100%" />
</p>

<p align="center">
  <img src="assets/fig_3_is_world_model_thinking.png" alt="Sim+Hard Trick Stack & Unsaturated Tier-3 Sim-Hard Frontier" width="100%" />
</p>

### 从 `Toy → Sim-Simple → Sim-Hard` 看到的 4 条真实结论（详见 [`docs/RESULTS.md`](docs/RESULTS.md)）
1. **剥离 Toy 后，真实仿真差距水落石出**：在 3D MuJoCo `PandaLift-3D`（`59.5%` vs 流扩散 `28.6%` / RL `0%`）与 `PandaDoor-3D` 三维弹簧门锁（**`78.6%`** vs 流扩散 `54.8%`，腕部相机画中画 + `HA-CALI` 比单视角无模块 `40.5%` 提升 `+38.1` 个百分点，三维铰链 `R² = 94.1%`）上，调优 JEPA 显著跨过 `49.6` 通过线。
2. **类 LLM `Pretrain → SFT → RL` 在三维物理中同样铁律分明**：纯预训练（`39.2`）与无 KL 锚定潜空间 RL（`48.9`，在 `PandaDoor-3D` 上从 `73.8%` 直接刷分崩至 `0%`）双双跌破通过线；加 KL 锚定后稳住 `PandaDoor-3D` (`73.8% ± 6.7%`) 并提升 Chromium 网页抗噪能力（`9.3% → 15.2%`），同时暴露精细三维抓取（`PandaLift` 闭合驻留）下标量奖励头的漂移，直接引出 **`TODO-B2: Latent-GRPO/DPO`**。
3. **并行基建与结构化规划优势巨大**：`512` 并发世界单步仅 **`53.8 ms`**（快 `1.03B DiT MPC` `401×`）；在 `3D Key-Lava-Sentinel` 迷宫 POMDP（`55.6%` vs 流扩散 `0%` / RL `0%`）、`3-Box 9×9` 死锁推箱子（`LTT 98.3%` vs RL `23.3%`）与 `Depth-5 OOD ARC`（潜空间束搜索 `72.0%` vs 贪心 `30.7%`）上优势显著。
4. **`Tier 3 Sim-Hard` 远未饱和（`~27%–31%`），留给社区真正的硬骨头**：在同为小样本从头训练预算下，3D 双方块堆叠 `PandaStack-3D`、跨隔板多格分拣 `PandaPickPlace-3D` 以及三阶段暗黑网页 `ChromiumIncident-Hard` 仍处于 `2%–10%` 区间（而随机动作分块扩散在简单单页点击上反而有双峰采样优势），为社区接入 **预训练 `V-JEPA 2 / DINOv2 + SE(3) LoRA`** 与 **12 项开放 Hard 赛道** 提供了最真实的起点！

---

## 30 秒上手 & 认领 12 项 `Sim-Hard` 社区共建任务

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"   # 如需运行 3D MuJoCo / Chromium 仿真：pip install -e ".[sim]"

# 查看三级（Toy / Sim-Simple / Sim-Hard）任务清单、12 项开放 Hard 召集令与五维总榜
latentbench --tiers --leaderboard
python examples/04_latentbench_leaderboard.py
```

想贡献新的 `Sim-Hard` 仿真场景或新 JEPA Trick？请直接打开 **[`docs/ROADMAP.md`（12 项 Hard-Track 召集令 + 8 项算法 Todo）](docs/ROADMAP.md)**！

## License

Apache-2.0.
