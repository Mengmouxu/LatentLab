# LatentDive v0.2.0-beta — Twitter / X Thread (Matched 1-to-1 with Blog & Cinema Assets)

> **Posting Flow:** Tweet 1 opens immediately with the 26.0s Gen-2 cinema-grade 30fps H.264 demo (`assets/latentdive_x_demo.mp4` — Space Grotesk + Inter + JetBrains Mono glassmorphism) + core JEPA thesis (*fastest + strongest latent-space range search, still has rough edges, worth pushing forward*). Every reply is ultra-short (2–4 crisp lines) paired with a custom dark-mode studio visual / Best-Paper diagnostic chart and a direct anchor into the full blog.

---

## English Thread (Primary — Global X)

### Tweet 1 (Main Post) — Attach: `assets/latentdive_x_demo.mp4`
> JEPA is the fastest algorithm I've ever seen — and the strongest at searching through latent space.
>
> It still has real rough edges today, but it's 100% worth pushing forward.
>
> Tonight I'm open-sourcing **LatentDive v0.2.0-beta** (Apache-2.0): an anti-collapse JEPA world model forged on 4 local H200s across 6 worlds + a controlled 4-way showdown vs Flow-Diffusion, VQ-AR GPT & `Qwen3.5-2B`.
>
> Repo: https://github.com/WayneJin0918/LatentDive 🧵👇

---

### Reply 1 (Best-Paper 4-World × 4-Paradigm Showdown & Fair Evaluation!) — Attach BOTH `assets/card_bestpaper_regimes.png` & `assets/card_fair_regime_scorecard.png`
> **1/ Charting JEPA's real future: Best-Paper diagnostic showdown on 4× H200 (95% CI)**
>
> • **Where JEPA wins:** Millisecond Test-Time Latent Search Scaling (`45.0% → 96.2%` ARC @ flat `~29 ms`, `11×–34×` faster), deeper horizons (`H=4`: **`87.5%`** vs FlowDiff `75.0%` @ `7.5×` faster), `384px B=128` (`40.4 ms` vs `154–964 ms`), and `15 ms` LLM verification (`Qwen3.5-2B`: `32.5% → 92.5%`).
> • **Brutally fair weaknesses:** Flow-Diffusion still wins clean 64px 2048 `d=2` digits (`5,178` vs `3,548` before blurring at `d=3`), PSNR (`32.9` vs `22.8 dB`), and unexpectedly matches i.i.d. static (`83.3%` vs `81.7%` at `11×` cost while `VQ-AR` collapses to `1.7%`!). `Qwen3.5-2B` wins English CUA (`85%` Mind2Web).
>
> Best-Paper Eval + Vector PDFs: [docs/BESTPAPER_EVALUATION.md](https://github.com/WayneJin0918/LatentDive/blob/main/docs/BESTPAPER_EVALUATION.md)

---

### Reply 2 (History & Why JEPA Is So Fast) — Attach: `assets/card_reply1_speed_search.png`
> **2/ Why JEPA turns perception into a millisecond search engine**
>
> Video diffusion (`H3-World` 33B, 50 steps) wins 24fps human playback; VLMs win open-world language. JEPA drops pixel reconstruction to dominate **parallel closed-loop search**:
> • **2,095 FPS** reactive control (`0.48 ms`) · **`3.25 ms`** for `128` parallel latent futures · **`19.7 ms`** 3-step ARC beam search
>
> Blog §1: [History & Four Paradigms](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#1-a-brief-history-of-control--world-models-four-paradigms-compared)

---

### Reply 3 (Real-World 321M V-JEPA 2) — Attach: `assets/card_reply2_realworld_v2.png`
> **3/ One 321M causal V-JEPA 2 predictor across 3 real worlds (13 min on 4× H200)**
>
> Strictly held-out test trajectories:
> • LIBERO Robotics: **+13.5%** 3-step rollout, **+17.1%** MPPI gain
> • ViZDoom 3D FPS: **+24.1%** rollout, **50.4%** 18-way IDM acc (`199 ms` K=128 KV-MPPI)
> • Desktop CUA Skydive: **80.3%** IDM / **78.0%** policy acc, **+17.5%** MPPI gain
>
> Blog §4 (Act I): [Real-World Macro Results](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#act-i-real-world-321m-causal-v-jepa-2-strictly-held-out-test-trajectories)

---

### Reply 4 (Closed-Loop Pixel Proof: ARC-AGI & Standalone 60s Uncut 2048 Demo!) — Attach `assets/latentdive_2048_60s_demo.mp4` *(60s uncut 1024-tile run!)* OR BOTH `assets/card_reply3_arc_proof.png` & `assets/card_reply3b_2048_mindseye.png`
> **4/ End-to-end closed-loop proof from raw 64×64 RGB pixels (zero ViT, zero pixel loss)**
>
> • Official ARC-AGI (`evaluation/`): 1-step `45.0%` → 3-step latent beam **`96.2%` exact solve** (`99.8%` cell, `19.7 ms`)
> • 2048: 1-step `2,751` → 3-step 64-branch tree **`3,672` avg** — watch the **60s uncut `10,172`-score / `1024`-tile run** dreaming all 4 futures live (`14.7 ms/move`, Seed `#1020`)!
> • Sokoban: `3.3%` → **`48.3%` solved** (`14.6×` random)
>
> Blog §4 (Act II): [Closed-Loop MicroJEPA](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#act-ii-end-to-end-closed-loop-pixel-to-latent-planning-138m-microjepa-raw-6464-rgb-only)

---

### Reply 5 (Controlled 6-Variant Anti-Collapse Ablation & Failure Taxonomy) — Attach: `assets/card_bestpaper_ablations.png`
> **5/ Controlled leave-one-out ablations: why JEPA collapses — and why L1 loss lies to you**
>
> • `- VICReg+SIGReg` → `-20 pts` solve (`min_std -3.5×`) · `- EMA Target` → `eRank` collapses `14.5 → 4.1` (`-10 pts`) — **yet BOTH cut raw L1 loss `2×–3×`!**
> • `- Decoupled GT-IDM` → `-52.5 pts` real IDM (steganographic watermark collusion!) · `- Spatial Pool` → `-26.3 pts` IDM.
> • Failure taxonomy (`160` unseen `H=2..5`): **`80%` of JEPA errors are beam-pruning misses**, only **`20%`** are world-model drift → `H-JEPA` + MCTS is next!
>
> Blog §5.4: [Best-Paper Ablations & Failure Taxonomy](https://github.com/WayneJin0918/LatentDive/blob/main/docs/BESTPAPER_EVALUATION.md#3-controlled-anti-collapse-ablation--failure-taxonomy)

---

### Reply 6 (Single-GPU Repro, Honest Limits & Full Blog) — Clean link card
> **6/ Reproducible on a single GPU (<4GB VRAM for ARC-AGI / 2048 / Sokoban + the full 4-way showdown!)**
>
> Honest `v0.3` gaps: few-shot ARC rule induction, hierarchical `H-JEPA` for long-horizon Sokoban, native OS Skydive hooks & voice goals.
>
> Full Blog & Beta Release:
> • EN Blog: https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md
> • 中文深度长文: https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_ZH.md
> • Release `v0.2.0-beta`: https://github.com/WayneJin0918/LatentDive/releases/tag/v0.2.0-beta

---
---

## 中文版 Thread（中文 X / 即刻 / 小红书同步发）

### 主贴 — 附视频：`assets/latentdive_x_demo.mp4`
> JEPA 是我见过**最快**、而且在**潜在空间（Latent Space）范围搜索能力最强**的算法。
>
> 它现在确实还有一些小毛病，但绝对值得我们替它找出真正的出路。
>
> 今晚把 **LatentDive v0.2.0-beta** 开源（Apache-2.0）：4× H200 训通 6 大环境，并跑完 **JEPA vs 像素流扩散 vs 自回归 Token GPT vs `Qwen3.5-2B` 超小 VLM** 的同数据受控对决。
>
> 仓库：https://github.com/WayneJin0918/LatentDive 🧵👇

### Reply 1（核心：Best-Paper 级诊断对决 & JEPA 优缺点公平评价！）— 附双图：`assets/card_bestpaper_regimes.png` + `assets/card_fair_regime_scorecard.png`
> **1/ 替 JEPA 找出路：本地 4× H200 Best-Paper 级受控诊断与公平评价（含 95% 置信区间）**
>
> • **JEPA 真正胜出区**：ARC 测试时潜空间搜索缩放（`45.0% → 96.2%` @ 恒定 `~29 ms`，快 `11–34×`）、深步长反超（`H=4`: **`87.5%`** vs 扩散 `75.0%` 且快 `7.5×`）、384px `B=128`（`40.4 ms` 快扩散 `3.8–24×`）、以及 `15 ms` 给 `Qwen3.5-2B` 做物理自校验（`32.5% → 92.5%`）。
> • **毫不避讳的短板**：像素扩散仍赢在 64px 浅层 2048 数字（`5,178` vs `3,548`，但 d=3 糊化掉分）、画质 PSNR（`32.9` vs `22.8 dB`），且独立背景噪声下流扩散靠条件均值去噪意外打平（`83.3%` vs `81.7%`，慢 `11×`，而 `VQ-AR` 直接崩至 `1.7%`）；英文语义则是 `Qwen3.5-2B` 的天下（Mind2Web `85%`）。
>
> 完整报告 + 矢量 PDF：https://github.com/WayneJin0918/LatentDive/blob/main/docs/BESTPAPER_EVALUATION.md

### Reply 2（历史对比 + 生态位）— 附图：`assets/card_reply1_speed_search.png`
> **2/ 为什么 JEPA 像开了潜空间搜索外挂？**
>
> 视频扩散（如 33B `H3-World`）赢在 24fps 人类观感，VLM 赢在开放语言语义；JEPA 甩掉像素重建，独霸**毫秒级并发闭环搜索**：
> • Reactive 控制 **`2,095 FPS`**（0.48ms）· `128` 路并行推演 **`3.25 ms`** · ARC-AGI 3 步束搜索 **`19.7 ms`**

### Reply 3（真实世界 321M V-JEPA 2）— 附图：`assets/card_reply2_realworld_v2.png`
> **3/ 一个 321M 因果预测器打通 3 个真实世界（4× H200 仅训 13 分钟）**
>
> 严格留出真实测试集：
> • LIBERO 机械臂：3 步 Rollout **+13.5%**，MPPI **+17.1%**
> • ViZDoom 3D FPS：Rollout **+24.1%**，18 类 IDM **50.4%**（`199 ms` KV-MPPI）
> • 桌面 CUA Skydive：IDM **80.3%** / 策略 **78.0%**，MPPI **+17.5%**

### Reply 4（纯像素闭环实证 + 60 秒无剪辑 2048 完整实况！）— 可直接附独立 60 秒视频 `assets/latentdive_2048_60s_demo.mp4` 或附双图 `assets/card_reply3_arc_proof.png` + `assets/card_reply3b_2048_mindseye.png`
> **4/ 纯 64×64 RGB 像素闭环实证（无预训练模型、零像素重建梯度）**
>
> • 官方 ARC-AGI 未见集：1 步 `45.0%` → 3 步潜空间束搜索 **`96.2%` 精确全对**（格子 `99.8%`，`19.7 ms`）
> • 2048：3 步 64 分支树 **`3,672` 均分** — 附 **60 秒完整无剪辑实况**（Seed `#1020`，**`10,172` 分合成 `1024` 块**，`14.7 ms/步` 实时脑补全部 4 个方向！）
> • Sokoban：`3.3%` → **`48.3%` 通关**（14.6×）

### Reply 5（6 变体严格消融 + 失败模式分类学）— 附图：`assets/card_bestpaper_ablations.png`
> **5/ 顶会级逐项消融：拆穿 JEPA 坍塌的 4 种死法（以及 L1 损失怎么骗了你）**
>
> • 去 `VICReg+SIGReg` → 解出率暴跌 `-20 pts`（`min_std -3.5×`）；去 `EMA` → 有效秩 `eRank` 从 `14.5` 坍塌到 `4.1`（`-10 pts`）——**但两者都让表面 L1 假性腰斩 `2×–3×`！**
> • 去 `解耦真值 IDM` → 真值 IDM 暴跌 `-52.5 pts`（实锤隐写水印作弊）；去 `空间池化` → IDM 跌 `-26.3 pts`。
> • 160 题失败归因：**`80%` 错误来自固定宽度 Beam 剪枝**，仅 `20%` 是世界模型漂移 → 分层 `H-JEPA` + MCTS 是下一个爆发点！

### Reply 6（单卡 5 分钟复现 + 坦诚不足 + 完整长文）
> **6/ 普通单卡也能玩（<4GB 显存 5 分钟复现 ARC-AGI 96.2% + 完整四范式对比！）**
>
> 坦诚短板（`v0.3` 方向）：ARC 少样本规则归纳、分层 `H-JEPA` 长程规划、真机 OS 钩子与语音目标。
>
> 完整长文 & Beta Release：
> • 中文长文：https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_ZH.md
> • EN Blog：https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md
> • Release：https://github.com/WayneJin0918/LatentDive/releases/tag/v0.2.0-beta
