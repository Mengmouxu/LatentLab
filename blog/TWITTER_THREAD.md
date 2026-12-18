# LatentDive v0.2.0-beta — Twitter / X Thread (Matched 1-to-1 with Blog & Cinema Assets)

> **Posting Flow:** Tweet 1 opens immediately with the 22s cinema-grade H.264 demo (`assets/latentdive_x_demo.mp4`) + core JEPA thesis (*fastest + strongest latent-space search, still has rough edges, worth pushing forward*). Every reply is ultra-short (2–4 crisp lines) paired with a custom-designed studio visual and a direct anchor into the full blog.

---

## English Thread (Primary — Global X)

### Tweet 1 (Main Post) — Attach: `assets/latentdive_x_demo.mp4`
> JEPA is the fastest algorithm I've ever seen — and the strongest at searching through latent space.
>
> It still has real rough edges today, but it's 100% worth pushing forward.
>
> Tonight I'm open-sourcing **LatentDive v0.2.0-beta** (Apache-2.0): one anti-collapse JEPA world model trained on 4 local H200s across 6 worlds — Robotics, 3D FPS, Desktop CUA (Skydive), 2048, Official ARC-AGI, and Sokoban.
>
> Repo: https://github.com/WayneJin0918/LatentDive 🧵👇

---

### Reply 1 (History & Why JEPA Is So Fast) — Attach: `assets/card_reply1_speed_search.png`
> **1/ Why JEPA turns perception into a search engine**
>
> Generative world models pay the pixel entropy tax; cloud VLMs pay the token tax. JEPA drops pixel reconstruction and searches directly in latent space:
> • **2,095 FPS** reactive control (0.48 ms)
> • **20.2 ms** 3-step latent beam search on ARC-AGI · **199 ms** K=128 KV-MPPI
>
> Blog §1: [History & Why JEPA](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#1-a-brief-history-of-control--world-models-four-paradigms-compared)

---

### Reply 2 (Real-World 321M V-JEPA 2) — Attach: `assets/card_reply2_realworld_v2.png`
> **2/ One 321M causal V-JEPA 2 predictor across 3 real worlds (13 min on 4× H200)**
>
> Strictly held-out test trajectories:
> • LIBERO Robotics: **+13.5%** 3-step rollout, **+17.1%** MPPI gain
> • ViZDoom 3D FPS: **+24.1%** rollout, **50.4%** 18-way IDM acc
> • Desktop CUA Skydive: **80.3%** IDM / **78.0%** policy acc, **+17.5%** MPPI gain
>
> Blog §4 (Act I): [Macro Real-World Results](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#act-i-real-world-321m-causal-v-jepa-2-strictly-held-out-test-trajectories)

---

### Reply 3 (Closed-Loop Pixel Proof: ARC-AGI & 2048) — Attach BOTH `assets/card_reply3_arc_proof.png` & `assets/card_reply3b_2048_mindseye.png`
> **3/ Closed-loop proof from raw 64×64 RGB pixels (zero pretrained ViT, zero pixel loss)**
>
> • Official ARC-AGI (`evaluation/`): 1-step `20.0%` → 3-step latent beam **`95.0%` exact solve** (`99.9%` cell acc)
> • 2048: 1-step `2,751` → 3-step 64-branch tree **`3,672` avg** (`36.7%` ≥512, peak **`10,064` / `1024` tile!**)
> • Sokoban: `3.3%` → **`48.3%` solved** (`14.6×` random)
>
> Blog §4 (Act II): [Closed-Loop MicroJEPA](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#act-ii-end-to-end-closed-loop-pixel-to-latent-planning-138m-microjepa-raw-6464-rgb-only)

---

### Reply 4 (Collapse Post-Mortems & Tuning) — Attach: `assets/card_reply4_anticollapse_v2.png`
> **4/ How we tuned JEPA from collapse to rock-solid**
>
> Our v0.1 blew up to `NaN` @ Step 475 from steganographic IDM collusion, and global mean pooling killed 2D coordinates in 2048/Sokoban.
>
> **QK-Norm + Decoupled GT-IDM + VICReg/SIGReg + Counterfactual Margin + Spatial ConvPool** fixed both: zero NaNs, Val IDM loss cut 39–51%.
>
> Blog §3: [Tuning & Collapse Post-Mortems](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#3-real-engineering-post-mortems-how-we-tuned-jepa-from-collapse-to-working)

---

### Reply 5 (Single-GPU Repro, Honest Limits & Full Blog) — Clean link card
> **5/ Reproducible on a single GPU (<4GB VRAM for 2048 / ARC-AGI / Sokoban in ~5 min!)**
>
> Honest gaps for v0.3: few-shot ARC rule induction, multi-box H-JEPA, native OS Skydive hooks & voice goals.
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
> 它现在确实还有一些小毛病（容易坍塌、开放语义规划还不成熟），但绝对值得我们进一步推进。
>
> 今晚把 **LatentDive v0.2.0-beta** 开源出来（Apache-2.0）：本地 4 张 H200 训的防坍塌 JEPA 世界模型，打通 6 大环境——LIBERO 机械臂、ViZDoom 3D FPS、Mind2Web 桌面 Skydive、2048、官方 ARC-AGI 和 Sokoban。
>
> 仓库：https://github.com/WayneJin0918/LatentDive 🧵👇

### Reply 1（历史对比 + 为什么 JEPA 这么快）— 附图：`assets/card_reply1_speed_search.png`
> **1/ 为什么 JEPA 像开了潜空间搜索外挂？**
>
> 生成式世界模型交“像素熵税”，云端 VLM 交“串行 Token 税”；JEPA 甩掉像素重建，直接在潜空间并行搜：
> • Reactive 控制：**2,095 FPS**（0.48ms），零云端 Token
> • 多步潜空间搜索：ARC-AGI 3 步束搜索仅 **20.2ms**，ViZDoom 128 路 KV-MPPI 仅 **199ms**
>
> Blog §1 历史脉络与四路线对比：`blog/LATENTDIVE_BETA_BLOG_ZH.md`

### Reply 2（真实世界 321M V-JEPA 2）— 附图：`assets/card_reply2_realworld_v2.png`
> **2/ 一个 321M 因果预测器打通 3 个真实世界（4× H200 仅训 13 分钟）**
>
> 严格留出真实测试集：
> • LIBERO 机械臂：3 步 Rollout **+13.5%**，MPPI **+17.1%**
> • ViZDoom 3D FPS：Rollout **+24.1%**，18 类 IDM **50.4%**
> • 桌面 CUA Skydive：IDM **80.3%** / 策略 **78.0%**，MPPI **+17.5%**

### Reply 3（纯像素闭环实证）— 附双图：`assets/card_reply3_arc_proof.png` + `assets/card_reply3b_2048_mindseye.png`
> **3/ 纯 64×64 RGB 像素闭环实证（无预训练模型、零像素重建梯度）**
>
> • 官方 ARC-AGI 未见测试集：1 步 `20.0%` → 3 步潜空间束搜索 **`95.0%` 精确全对**（格子 `99.9%`）
> • 2048：1 步 `2,751` → 3 步 64 分支树 **`3,672` 均分**（`36.7%` ≥512，最高 **`10,064` 分合成 `1024` 块！**）
> • Sokoban 推箱子：`3.3%` → **`48.3%` 通关**（14.6×）

### Reply 4（真实踩坑与调优过程）— 附图：`assets/card_reply4_anticollapse_v2.png`
> **4/ 怎么把容易坍塌的 JEPA 调成现在这样？**
>
> v0.1 在 Step 475 炸 `NaN`（IDM 隐写串通作弊），全局平均池化还抹平了 2048/Sokoban 的 2D 坐标。
>
> 升级 **QK-Norm + 解耦真值 IDM + VICReg/SIGReg + 反事实边际 + 空间 ConvPool** 后全程零 NaN，三域验证 IDM 损失直降 39–51%。

### Reply 5（单卡 5 分钟复现 + 坦诚不足 + 完整 Blog）
> **5/ 普通单卡也能玩（2048 / ARC-AGI / Sokoban 仅需 <4GB 显存，单卡 5 分钟复现！）**
>
> 坦诚说目前还有短板：ARC 少样本规则归纳、复杂多箱子分层规划、真机 OS 驱动和语音目标（v0.3 继续打磨）。
>
> 完整中英文长文 & Release：
> • 中文长文：https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_ZH.md
> • EN Blog：https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md
> • Release：https://github.com/WayneJin0918/LatentDive/releases/tag/v0.2.0-beta
