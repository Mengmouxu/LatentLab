# LatentDive v0.2.0-beta — Twitter / X Thread (Matched 1-to-1 with Blog & Cinema Assets)

> **Posting Flow:** Tweet 1 opens immediately with the 24.8s cinema-grade 30fps H.264 demo (`assets/latentdive_x_demo.mp4`) + core JEPA thesis (*fastest + strongest latent-space range search, still has rough edges, worth pushing forward*). Every reply is ultra-short (2–4 crisp lines) paired with a custom dark-mode studio visual and a direct anchor into the full blog.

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

### Reply 1 (4-Way Showdown & Why JEPA + LLMs Are Complementary!) — Attach BOTH `assets/card_reply5_paradigm_pareto.png` & `assets/card_reply5b_qwen_jepa_synergy.png`
> **1/ Charting JEPA's real future: 4-way H200 showdown on the exact same 80 unseen official ARC-AGI grids**
>
> • `B=128` parallel futures: **MicroJEPA `3.25 ms`** (`39.4k` rollouts/s) vs Flow-Diffusion `63–125 ms` (**19–38× slower**) vs VQ-AR GPT `111 ms` (**34× slower**). Even our **321M `384px` JEPA (`40.6 ms`) beats 16M `64px` 8-step Diffusion by 3.1×!**
> • **Not killing LLMs — completing them:** `Qwen3.5-2B` alone hits `32.5%` on English+grid tasks (fails non-commutative order like `ROT90` vs `GRAV_D`). Add `MicroJEPA` as System-1 physics check → **`53.8%` (0 fallback) → `92.5%` energy-verified (`99.4%` cell)**!
>
> Blog §5: [4-Way Showdown & JEPA × LLM Synergy](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#5-charting-jepas-real-future-controlled-4-way-paradigm-showdown--why-jepa--llms-are-complementary)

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

### Reply 5 (Collapse Post-Mortems & Tuning) — Attach: `assets/card_reply4_anticollapse_v2.png`
> **5/ Real tuning log: how we fixed JEPA collapse**
>
> v0.1 blew up to `NaN` @ Step 475 from steganographic IDM collusion, and global mean pooling erased 2D coordinates in 2048/Sokoban.
> **QK-Norm + Decoupled GT-IDM + VICReg/SIGReg + Counterfactual Margin + Spatial ConvPool** fixed both: zero NaNs, Val IDM loss cut 39–51%.
>
> Blog §3: [Collapse Post-Mortems](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#3-real-engineering-post-mortems-how-we-tuned-jepa-from-collapse-to-working)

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

### Reply 1（核心：四范式受控对决 & JEPA × LLM 互补！）— 附双图：`assets/card_reply5_paradigm_pareto.png` + `assets/card_reply5b_qwen_jepa_synergy.png`
> **1/ 替 JEPA 找出路：同批 80 道未见官方 ARC-AGI，4× H200 公平四范式对决**
>
> • `B=128` 并发推演：**MicroJEPA `3.25 ms`**（3.94 万条/秒）vs 流扩散 `63–125 ms`（**慢 19–38×**）vs 自回归 GPT `111 ms`（**慢 34×**）。连我们 **321M `384px` 真视频 JEPA（`40.6 ms`）都比 16M `64px` 8 步扩散快 3.1×！**
> • **不是取代 LLM，而是天生互补**：`Qwen3.5-2B` 读英文提示仅 `32.5%`（一遇 `ROT90` vs `GRAV_D` 非对易顺序就挂）；接上 `MicroJEPA` 做 System-1 物理校验，零回退直跳 **`53.8%`**，能量校验飙到 **`92.5%`（格子 `99.4%`）**！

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

### Reply 5（真实踩坑与调优过程）— 附图：`assets/card_reply4_anticollapse_v2.png`
> **5/ 怎么把容易坍塌的 JEPA 调成现在这样？**
>
> v0.1 在 Step 475 炸 `NaN`（IDM 隐写串通作弊），全局平均池化抹平了 2048/Sokoban 的 2D 坐标。
> **QK-Norm + 解耦真值 IDM + VICReg/SIGReg + 反事实边际 + 空间 ConvPool** 全程零 NaN，三域验证 IDM 损失直降 39–51%。

### Reply 6（单卡 5 分钟复现 + 坦诚不足 + 完整长文）
> **6/ 普通单卡也能玩（<4GB 显存 5 分钟复现 ARC-AGI 96.2% + 完整四范式对比！）**
>
> 坦诚短板（`v0.3` 方向）：ARC 少样本规则归纳、分层 `H-JEPA` 长程规划、真机 OS 钩子与语音目标。
>
> 完整长文 & Beta Release：
> • 中文长文：https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_ZH.md
> • EN Blog：https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md
> • Release：https://github.com/WayneJin0918/LatentDive/releases/tag/v0.2.0-beta
