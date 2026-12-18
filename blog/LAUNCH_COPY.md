# LatentDive v0.2.0-beta Launch Copy Kit

Ready-to-paste posts for **X (Twitter)**, **Show HN**, **Reddit (`r/LocalLLaMA` / `r/MachineLearning`)**, and **V2EX / 即刻**.

---

## 1. X (Twitter) Launch Thread (Attach `assets/latentdive_beta_trailer.mp4`)

**Tweet 1 (Hook + Video):**
Everyone is throwing 100B+ cloud VLMs at Computer Use (Skydive) or spending 90% of FLOPs predicting blurry pixels.

We went the opposite direction: **LatentDive v0.2.0-beta** — an open-source Anti-Collapse **JEPA World Model** forged on 4 local H200s across **6 worlds**:
- LIBERO Robotics (+13.5% rollout, 2,085 FPS)
- ViZDoom 3D FPS (+24.1% rollout, 199ms KV-MPPI)
- Mind2Web Desktop CUA Skydive (80.3% event acc, 2,097 FPS)
- 2048 (`3,672 avg / 36.7% >=512 / Peak 10,064 & 1024 tile` from raw 64×64 RGB!)
- Official ARC-AGI (`95.0%` exact solve on unseen `evaluation/` grids via 3-step latent beam search!)
- Sokoban (`48.3% solved — 14.6× Random` on unseen levels!)

Stop predicting pixels. Dive in latent space. 🧵👇
https://github.com/WayneJin0918/LatentDive

**Tweet 2 (The Anti-Collapse Post-Mortem — High Engagement!):**
Our v0.1 run blew up to `NaN` at Step 475.

Why? Steganographic IDM collusion: when an auxiliary Inverse Dynamics head sees predicted latents `ẑ_{t+1}`, the predictor hides spiky action watermarks inside `ẑ_{t+1}` to cheat the IDM, which explodes BF16 attention during AR rollouts.

Fixing it with our 4-pillar Anti-Collapse suite (QK-Norm + tanh-AdaLN, Decoupled GT-IDM, Delta-Cos + VICReg/SIGReg, Counterfactual Action Margin):
- Zero NaN across 900 steps
- Val IDM loss cut by 39%–51%
- Counterfactual loss down to 0.0033

**Tweet 3 (The 2048 & ARC-AGI "Mind's Eye" Moment — Attach `assets/tiny_benchmarks_hero.png`):**
To prove JEPA actually learns physics from raw pixels with ZERO pixel reconstruction gradient, we trained a stop-gradient diagnostic probe (`z.detach() -> RGB`).

Look at 2048 (Score 4,696): when moving RIGHT with `4 | 4` on Row 3, JEPA imagines them merging into an orange `8` tile while keeping `512` locked in the corner.

And on 80 unseen official ARC-AGI eval grids, 3-step latent beam search jumps from 20% (1-step) → **95.0% exact grid solves** in 20ms/puzzle.

**Tweet 4 (CTA):**
Everything is Apache-2.0 — code, 4x GPU DDP scripts, KV-Cached MPPI, Mind's Eye visualizer, and reproducible single-GPU tiny benchmarks:
https://github.com/WayneJin0918/LatentDive

Blog deep-dive + failure post-mortem inside `blog/LATENTDIVE_BETA_BLOG_EN.md`. Feedback & weird environments to test next very welcome!

---

## 2. Hacker News (`Show HN`)

**Title:** `Show HN: LatentDive – Open-source JEPA world model for CUA, games, ARC-AGI, and robots`

**Body:**
Hi HN,

Following OpenAI's Skydive release and Meta's V-JEPA 2, I wanted to test whether a single open-source JEPA action-conditioned world model trained locally on 4× H200s could handle real-time desktop CUA alongside gaming, robotics, and visual grid puzzles — without generating pixels or calling cloud APIs.

Repo (Apache-2.0): https://github.com/WayneJin0918/LatentDive

What's inside v0.2.0-beta:
1. Macro 321M Causal Predictor on strictly causal V-JEPA 2 ViT-g (384px) latents trained across LIBERO (Robotics), ViZDoom (3D FPS), and Mind2Web + AndroidControl (Desktop/Mobile CUA). Runs reactive policy at ~2,095 FPS and KV-Cached K=128 parallel Latent MPPI in 199–606ms.
2. End-to-end 13.8M pixel-to-latent MicroJEPA (no pretrained encoder) evaluated in real closed-loop on 2048 (3,672 avg score vs 1,085 random; 36.7% reach 512; peak 10,064 score / 1024 tile from 64×64 RGB), unseen official fchollet/ARC-AGI evaluation grids (95.0% exact solve via 3-step latent beam search vs 20.0% 1-step), and Sokoban (48.3% solved vs 3.3% random).
3. Honest post-mortem on two failure modes we hit and fixed: steganographic IDM collusion causing BF16 rollout NaNs at Step 475, and global average pooling erasing 2D spatial coordinates in 2048/Sokoban.

Happy to answer questions on JEPA anti-collapse regularization (VICReg + SIGReg + counterfactual margin), causal tubelet encoding, or where JEPA still lags VLMs (e.g. open-ended language/few-shot ARC rule induction).

---

## 3. Reddit (`r/LocalLLaMA` / `r/MachineLearning`)

**Title:** `[P] LatentDive v0.2-beta: I built an open-source Anti-Collapse JEPA World Model on 4 local H200s and tested it across Desktop CUA (Skydive), ViZDoom, LIBERO, 2048, Official ARC-AGI (95%), and Sokoban`

*(Paste the EN blog summary + attach `assets/latentdive_beta_trailer.mp4` and `assets/latentdive_beta_banner.png`)*

---

## 4. V2EX / 即刻 / 知乎首帖

**标题：** 别再预测像素了：用本地 4 张 H200 搓了个开源防坍塌 JEPA 世界模型 LatentDive（已打通桌面 Skydive、3D 游戏、机械臂、2048 与官方 ARC-AGI）

*(附 `assets/latentdive_beta_trailer.mp4` + `blog/LATENTDIVE_BETA_BLOG_ZH.md`)*
