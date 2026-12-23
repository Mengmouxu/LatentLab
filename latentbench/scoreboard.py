"""LatentBench Unified 3-Tier (Training Probe / Standard Test / Community Frontier) Evaluation Protocol.

Assigns a clear functional role to each tier rather than mixing toy diagnostics with closed-loop testing:
  - 3 Functional Tiers:
      * `tier1_toy`        -> **Training Probe (`训练探针`)**: Fast (<5s) online probes run *during training* to
                              monitor constant collapse, Fake-`eRank`, distractor variance hijacking (`Ctrl-Var %`),
                              and `do(a)` action causality (strictly excluded from closed-loop test scoring).
      * `tier2_sim_simple` -> **Standard Test Suite (`标准测试集`)**: Standardized single-stage closed-loop test tasks
                              on real 3D physics, live headless Chromium DOM, 3D raycast navigation, and few-shot
                              rule induction for fair cross-paradigm pass-line evaluation.
      * `tier3_sim_hard`   -> **Community Frontier (`联合社区探索边界`)**: Unsaturated multi-stage 3D contact & stacking,
                              3-stage dark-pattern multi-tab web flows, 3D POMDP dungeons, and depth-5 OOD search —
                              seeded with honest preliminary baselines and co-explored with the open-source community.
  - 4 Pillars : `cua`, `robo`, `gaming`, `grounding`
  - 5 Metrics : `acc` (0-100), `speed` (0-100), `efficiency` (0-100), `robust` (0-100), `overall` (0-100)
  - 4 Official Non-JEPA Pass Lines:
      1. `passline_vlm_2b`        (`Qwen3.5-2B`, 2.21B Pretrained + LoRA-SFT)
      2. `passline_dit_1b`        (`1.03B DiT` Flow-Diffusion Policy / MPC)
      3. `passline_classical_mpc` (`CV + PD / MPPI / KF+MPC / Grid A*`)
      4. `passline_rl`            (`PPO-100k / DrQ-SAC-80k / Offline Pixel IQL`)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional


PILLAR_NAMES = ("cua", "robo", "gaming", "grounding")
SUBBENCHMARK_NAMES = ("robo", "cua", "gaming")
TIER_NAMES = ("tier1_toy", "tier2_sim_simple", "tier3_sim_hard")

# Explicit Leaderboard Track Taxonomy (All SFT/Offline Tracks; Zero-Shot Track Removed)
LEADERBOARD_TRACK_SPECS: Dict[str, Dict[str, str]] = {
    "track1_pretrained_sft": {
        "short": "Track 1 · Pretrained Backbone + Task SFT (Specialist)",
        "short_zh": "Track 1 · 冻结预训练底座 + 逐任务 SFT（Specialist）",
        "scope": "Per-Task Specialist",
        "regime": "Frozen Pretrained + Task SFT",
        "description": "Frozen external vision/video foundation encoder (DINOv2 / V-JEPA 2) + per-task predictor SFT on 2.6k transitions.",
    },
    "track2_scratch_jepa_sft": {
        "short": "Track 2 · From-Scratch JEPA + Task SFT (Specialist)",
        "short_zh": "Track 2 · 纯从头训练 JEPA + 逐任务 SFT（Specialist）",
        "scope": "Per-Task Specialist",
        "regime": "From-Scratch + Task SFT",
        "description": "100% from-scratch encoder, latent dynamics, and action/subgoal SFT trained per task on locked 2.6k transitions.",
    },
    "track3_nonjepa_baselines": {
        "short": "Track 3 · Non-JEPA Baselines (Specialist Pass Lines)",
        "short_zh": "Track 3 · 非 JEPA 参考基线（Specialist Pass Lines）",
        "scope": "Per-Task Specialist",
        "regime": "Diffusion SFT / Offline RL / Rule",
        "description": "Non-JEPA reference baselines on the exact same 5 Panda tasks (1B DiT SFT, Offline Pixel IQL, TD-MPC2, Classical Servo).",
    },
    "track4_unsupervised_no_sft": {
        "short": "Track 4 · From-Scratch Unsupervised / No-Policy-SFT (Specialist)",
        "short_zh": "Track 4 · 纯无监督自监督世界模型 · 无策略 SFT（Specialist）",
        "scope": "Per-Task Specialist",
        "regime": "Unsupervised (No Policy SFT)",
        "description": "Pure self-supervised latent dynamics + pixel-goal L2 CEM without any expert policy BC/SFT or reward supervision.",
    },
    "track_g_multitask_generalist": {
        "short": "Track G · Multi-Task Generalist + SFT (Single Shared Weights · Open Track)",
        "short_zh": "Track G · 单权重多任务通才 + SFT（Generalist · 开放认领）",
        "scope": "Multi-Task Generalist",
        "regime": "Multi-Task SFT (Locked Budget)",
        "description": "Single shared checkpoint SFT-trained across all 5 tasks without per-task weight separation (Open P1: OpenPI/pi0, VLA-JEPA, WorldVLA).",
    },
}

_ROBO_TAXONOMY_MAP: Dict[str, Dict[str, str]] = {
    "dino_wm_frozen": {
        "track_id": "track1_pretrained_sft",
        "weight_scope": "per_task_specialist",
        "training_regime": "pretrained_backbone_sft",
    },
    "vjepa2_ac_frozen": {
        "track_id": "track1_pretrained_sft",
        "weight_scope": "per_task_specialist",
        "training_regime": "pretrained_backbone_sft",
    },
    "latentlab_jepa_modular": {
        "track_id": "track2_scratch_jepa_sft",
        "weight_scope": "per_task_specialist",
        "training_regime": "scratch_sft",
    },
    "latentlab_jepa_sft": {
        "track_id": "track2_scratch_jepa_sft",
        "weight_scope": "per_task_specialist",
        "training_regime": "scratch_sft",
    },
    "latentlab_jepa_no_trick": {
        "track_id": "track2_scratch_jepa_sft",
        "weight_scope": "per_task_specialist",
        "training_regime": "scratch_sft",
    },
    "intact_zero_direct": {
        "track_id": "track2_scratch_jepa_sft",
        "weight_scope": "per_task_specialist",
        "training_regime": "scratch_sft",
    },
    "intact_zero_local_cem": {
        "track_id": "track2_scratch_jepa_sft",
        "weight_scope": "per_task_specialist",
        "training_regime": "scratch_sft",
    },
    "passline_dit_1b": {
        "track_id": "track3_nonjepa_baselines",
        "weight_scope": "per_task_specialist",
        "training_regime": "scratch_sft",
    },
    "passline_rl": {
        "track_id": "track3_nonjepa_baselines",
        "weight_scope": "per_task_specialist",
        "training_regime": "scratch_offline_rl",
    },
    "passline_classical_mpc": {
        "track_id": "track3_nonjepa_baselines",
        "weight_scope": "per_task_specialist",
        "training_regime": "rule_baseline",
    },
    "tdmpc2_simnorm": {
        "track_id": "track3_nonjepa_baselines",
        "weight_scope": "per_task_specialist",
        "training_regime": "scratch_offline_rl",
    },
    "lewm_sigreg": {
        "track_id": "track4_unsupervised_no_sft",
        "weight_scope": "per_task_specialist",
        "training_regime": "unsupervised_no_sft",
    },
}

_GENERAL_TAXONOMY_MAP: Dict[str, Dict[str, str]] = {
    "passline_classical_mpc": {"weight_scope": "zero_shot_rule", "training_regime": "zero_shot"},
    "passline_vlm_2b": {"weight_scope": "pretrained_generalist_plus_lora", "training_regime": "zero_shot_and_lora_sft"},
    "passline_dit_1b": {"weight_scope": "per_task_specialist", "training_regime": "scratch_sft"},
    "passline_rl": {"weight_scope": "per_task_specialist", "training_regime": "scratch_rl"},
    "t1_untuned_base": {"weight_scope": "per_task_specialist", "training_regime": "scratch_sft"},
    "t1_tuned_base": {"weight_scope": "per_task_specialist", "training_regime": "scratch_sft"},
    "t2_stage1_pretrain": {"weight_scope": "per_task_specialist", "training_regime": "unsupervised_pretrain_no_sft"},
    "t2_stage2_sft": {"weight_scope": "per_task_specialist", "training_regime": "scratch_sft"},
    "t2_stage3_rl_unanchored": {"weight_scope": "per_task_specialist", "training_regime": "scratch_sft_plus_rl"},
    "t2_stage3_rl_anchored": {"weight_scope": "per_task_specialist", "training_regime": "scratch_sft_plus_rl"},
    "t3_eager_python_cem": {"weight_scope": "per_task_specialist", "training_regime": "scratch_sft_plus_rl"},
    "t3_compiled_parallel": {"weight_scope": "per_task_specialist", "training_regime": "scratch_sft_plus_rl"},
    "t4_no_ema_minimal": {"weight_scope": "per_task_specialist", "training_regime": "unsupervised_no_sft"},
    "t4_ablate_domain_trick": {"weight_scope": "per_task_specialist", "training_regime": "scratch_sft"},
    "t4_full_modular_tricks": {"weight_scope": "per_task_specialist", "training_regime": "scratch_sft_plus_rl"},
}

# 3 Vertical Community Sub-Benchmarks (Robo / CUA / Gaming) + Generalist All-in-One Track
SUBBENCHMARK_SPECS: Dict[str, Dict[str, object]] = {
    "robo": {
        "title": "LatentBench-Robo",
        "title_zh": "具身操作与连续力控子榜",
        "status": "P0 Community Ready (v1.8)",
        "simple_tasks": ["PandaLift-3D", "PandaWipe-3D"],
        "hard_tasks": ["PandaDoor-3D", "PandaStack-3D", "PandaPickPlace-3D"],
        "absorbed_grounding": "MuJoCo 3D SE(3) Pose / MultiBody R^2 + LIBERO-384px Anchor",
        "community_p0_done": [
            "INTACT-Zero (Community · vanwayplus/open_solved_jepa)",
            "V-JEPA 2-AC (facebookresearch/vjepa2)",
            "LeWorldModel (lucas-maes/le-wm)",
            "DINO-WM (gaoyuezhou/dino_wm)",
            "TD-MPC2 (nicklashansen/tdmpc2)",
        ],
    },
    "cua": {
        "title": "LatentBench-CUA",
        "title_zh": "网页与桌面 GUI 交互子榜",
        "status": "Community P0 Open TODO",
        "simple_tasks": ["ChromiumDeploy-Sim", "ChromiumFilter-Sim"],
        "hard_tasks": ["ChromiumIncidentConsole-Hard"],
        "absorbed_grounding": "Compositional NL Safety Shield + Mind2Web/AndroidControl-384px Anchor",
        "community_p0_done": [],
    },
    "gaming": {
        "title": "LatentBench-Gaming",
        "title_zh": "三维 POMDP 与规划博弈子榜",
        "status": "Community P0 Open TODO",
        "simple_tasks": ["VoxelArena3D-Sim", "Sokoban-2Box-8x8"],
        "hard_tasks": ["DungeonKeyLava3D-Hard", "Sokoban-3Box-9x9-Hard"],
        "absorbed_grounding": "ARC-3Pair / Depth-5 OOD Program Search + ViZDoom-384px Anchor",
        "community_p0_done": [],
    },
}

# Open Community Solver Integration TODOs across Robo (P1), CUA (P0/P1), and Gaming (P0/P1)
COMMUNITY_SOLVER_TODO_CALLS: List[Dict[str, str]] = [
    {"id": "SOLVER-ROBO-P1-1", "domain": "robo", "priority": "P1", "name": "VLA-JEPA / WorldVLA", "repo": "ginwind/VLA-JEPA · Alibaba-DAMO-Academy/WorldVLA", "focus": "VLA + leakage-free latent world model vs Qwen+JEV"},
    {"id": "SOLVER-ROBO-P1-2", "domain": "robo", "priority": "P1", "name": "LeRobot (ACT/DP) & OpenPI (pi0-FAST)", "repo": "huggingface/lerobot · Physical-Intelligence/openpi", "focus": "Industrial non-JEPA robotics strong baselines"},
    {"id": "SOLVER-ROBO-P1-3", "domain": "robo", "priority": "P1", "name": "DreamZero / NWM", "repo": "dreamzero0/dreamzero · facebookresearch/nwm", "focus": "Video diffusion World Action Model vs latent JEPA"},
    {"id": "SOLVER-CUA-P0-1", "domain": "cua", "priority": "P0", "name": "GUI-JEPA", "repo": "bcwang-sjtu/GUI-JEPA", "focus": "Decoder-free region-conditioned GUI JEPA action scoring"},
    {"id": "SOLVER-CUA-P0-2", "domain": "cua", "priority": "P0", "name": "WebDreamer", "repo": "OSU-NLP-Group/WebDreamer", "focus": "LLM web transition world model for speculative planning"},
    {"id": "SOLVER-CUA-P0-3", "domain": "cua", "priority": "P0", "name": "UI-TARS / OS-Atlas", "repo": "bytedance/UI-TARS · OS-Copilot/OS-Atlas", "focus": "Native GUI grounding VLM pass lines"},
    {"id": "SOLVER-CUA-P1-1", "domain": "cua", "priority": "P1", "name": "WMA-Agents / MobileDreamer", "repo": "kyle8581/WMA-Agents · UITron-hub/MobileDreamer", "focus": "Abstract-state & sketch world models for multi-step UI"},
    {"id": "SOLVER-GAME-P0-1", "domain": "gaming", "priority": "P0", "name": "DreamerV3", "repo": "danijar/dreamerv3", "focus": "RSSM discrete latent world model on 3D POMDP dungeons"},
    {"id": "SOLVER-GAME-P0-2", "domain": "gaming", "priority": "P0", "name": "STORM", "repo": "weipu-zhang/STORM", "focus": "Stochastic Transformer world model on Sokoban/Dungeon3D"},
    {"id": "SOLVER-GAME-P0-3", "domain": "gaming", "priority": "P0", "name": "DIAMOND", "repo": "eloialonso/diamond", "focus": "Diffusion world model vs latent JEPA lookahead speed/acc"},
    {"id": "SOLVER-GAME-P1-1", "domain": "gaming", "priority": "P1", "name": "IRIS / iVideoGPT / JEPA-Anything", "repo": "eloialonso/iris · thuml/iVideoGPT · Gen-Verse/JEPA-Anything", "focus": "Discrete AR token WMs & orthogonal factorized JEPA"},
]

TIER_ROLES: Dict[str, Dict[str, str]] = {
    "tier1_toy": {
        "role": "training_probe",
        "short_en": "Training Probe",
        "short_zh": "训练探针",
        "summary_en": "Online <5s training-time probe for collapse, Fake-eRank, variance hijacking & action causality (not part of test score).",
        "summary_zh": "用于训练期实时在线监控常数坍缩、假高秩、背景方差劫持与动作因果响应（不计入闭环测试分）。",
    },
    "tier2_sim_simple": {
        "role": "standard_test",
        "short_en": "Standard Test Suite",
        "short_zh": "标准测试集",
        "summary_en": "Standardized single-stage closed-loop test suite for fair cross-paradigm evaluation against pass lines.",
        "summary_zh": "用于训练完成后的公平闭环基准测试，在标准仿真任务上对标各跨流派参考通过线。",
    },
    "tier3_sim_hard": {
        "role": "community_frontier",
        "short_en": "Community Frontier",
        "short_zh": "联合社区探索边界",
        "summary_en": "Unsaturated multi-stage contact, multi-tab web, 3D POMDP & OOD tasks co-explored with the community to map JEPA's limits.",
        "summary_zh": "远未饱和的多阶段接触、跨标签网页、三维 POMDP 与深层搜索开放任务，联合开源社区共同探索能力边界。",
    },
}

METRIC_WEIGHTS: Dict[str, float] = {
    "acc": 0.35,
    "speed": 0.20,
    "efficiency": 0.20,
    "robust": 0.25,
}

# Explicit 3-Tier Task Taxonomy across all 4 Pillars
TIER_TASK_CATALOG: Dict[str, Dict[str, List[str]]] = {
    "tier1_toy": {
        "cua": ["CanvasPopup-2D (ScrollModalGUI)", "StatefulToggle-2D (StatefulGUICUA)"],
        "robo": ["TwoRoomWall-2D", "ArticulatedLatch-2D", "PushT-Camouflage-2D", "GranularSweep-2D"],
        "gaming": ["Sokoban-1Box-7x7", "Game2048-4x4", "MiniCraft-EmptyVoxel"],
        "grounding": ["DistractorStateR2-2D (K=6)", "BridgeBlindspot-2D", "ARC-Synthetic-Depth2"],
    },
    "tier2_sim_simple": {
        "cua": ["ChromiumDeploy-Sim (Live Playwright DOM)", "ChromiumFilter-Sim (Live Playwright DOM)"],
        "robo": ["PandaLift-3D (MuJoCo 7-DoF Franka)", "PandaWipe-3D (MuJoCo Contact Force)"],
        "gaming": ["VoxelArena3D-Sim (Perspective Raycast)", "Sokoban-2Box-8x8 (Deadlock Puzzle)"],
        "grounding": ["MuJoCo3DPose-Simple (3D EEF+Cube R2)", "ARC-3Pair-Eval-Simple (Depth-3)"],
    },
    "tier3_sim_hard": {
        "cua": [
            "ChromiumIncidentConsole-Hard (3-Stage Phishing Modal -> Tab Swap -> Scroll Trap + Dark-Mode OOD)",
            "Mind2Web+AndroidControl-384px (Real Web/Mobile Foundation Anchor)",
        ],
        "robo": [
            "PandaDoor-3D (MuJoCo Articulated Latch >=1.05 rad + Swing >0.30 rad + Lock-Jam Safety)",
            "PandaStack-3D (MuJoCo 2-Stage 3D Pick-Transport-Stack + Wrist-Cam PiP + Lighting OOD)",
            "PandaPickPlace-3D (MuJoCo Multi-Bin Cluttered Sorting Over Partition + LIBERO-384px Anchor)",
        ],
        "gaming": [
            "DungeonKeyLava3D-Hard (3D Perspective Key-Gate-Lava-Sentinel POMDP Dungeon)",
            "Sokoban-3Box-9x9-Hard (3-Crate Exponential Corridor Deadlock + ViZDoom-384px Anchor)",
        ],
        "grounding": [
            "MuJoCo3DMultiBody-Hard (6D CubeA+CubeB & Handle+Hinge Physical R2 Under OOD Cam/Light)",
            "ARC-Depth5-OOD-Hard (12^5 Program Space Under OOD Palette Permutation)",
            "CompositionalSafety-NL-Hard (Multi-Clause WHILE/AND NL -> <0.2ms Latent Shield)",
        ],
    },
}

# 12 Open Community Hard-Track Expansion Blueprints (invited for community PRs via `register_benchmark_task`)
COMMUNITY_HARD_CALL_TASKS: List[Dict[str, str]] = [
    {"id": "HARD-ROBO-1", "pillar": "robo", "name": "Bimanual-RoboTwin2-PegInHole", "engine": "SAPIEN / RoboTwin 2.0", "challenge": "14-DoF dual-arm synchronized 3D peg insertion & handover"},
    {"id": "HARD-ROBO-2", "pillar": "robo", "name": "RoboCasa-GR1-KitchenMobile", "engine": "MuJoCo / RoboCasa", "challenge": "Mobile kitchen drawer/cabinet/stove multi-room horizon (>250 steps)"},
    {"id": "HARD-ROBO-3", "pillar": "robo", "name": "ManiSkill3-DeformableCloth", "engine": "GPU ManiSkill3 / Warp", "challenge": "Infinite-DoF cloth folding & cable routing in latent space"},
    {"id": "HARD-CUA-1", "pillar": "cua", "name": "OSWorld-UbuntuMultiApp", "engine": "Docker QEMU Desktop VM", "challenge": "Cross-app Terminal + VSCode + LibreOffice workflows"},
    {"id": "HARD-CUA-2", "pillar": "cua", "name": "BrowserGym-WebArenaAuth", "engine": "Playwright / WebArena", "challenge": "Authenticated GitLab PR review, ShoppingAdmin & dynamic AJAX"},
    {"id": "HARD-CUA-3", "pillar": "cua", "name": "AndroidWorld-LiveIntent", "engine": "Android Emulator", "challenge": "Multi-app gesture + soft-keyboard + permission dialog handoffs"},
    {"id": "HARD-GAME-1", "pillar": "gaming", "name": "Crafter-22TechTree-1kSteps", "engine": "Crafter / MineRL", "challenge": "1,000+ step survival tech-tree (wood -> stone -> iron -> diamond)"},
    {"id": "HARD-GAME-2", "pillar": "gaming", "name": "Procgen-UnseenGenSuite", "engine": "Procgen / ALE-57", "challenge": "Zero-shot procedural level generalization under stochastic enemies"},
    {"id": "HARD-GAME-3", "pillar": "gaming", "name": "RTS-FogOfWar-MultiAgent", "engine": "MicroRTS / StarCraft-Lite", "challenge": "Opponent modeling & multi-unit partial observability"},
    {"id": "HARD-GRND-1", "pillar": "grounding", "name": "IntPhys2-3DVoEPermanence", "engine": "OpenPhysics / Kubric 3D", "challenge": "3D Violation-of-Expectation (object permanence, mass ratio, support)"},
    {"id": "HARD-GRND-2", "pillar": "grounding", "name": "Ego4D-HandObjectAffordance", "engine": "Ego4D / 3DGS", "challenge": "Egocentric hand-object contact & pre-grasp affordance forecasting"},
    {"id": "HARD-GRND-3", "pillar": "grounding", "name": "LTL200-TemporalSafetyBench", "engine": "LLM-to-Latent Shield", "challenge": "200+ compositional temporal-logic (`UNTIL`/`ALWAYS`) safety constraints"},
]


@dataclass
class LatentBenchEntry:
    key: str
    display_name: str
    category: str  # "pass_line" | "track1_base" | "track2_3stage" | "track3_parallel" | "track4_trick"
    provenance: str
    # Primary Anti-Toy Simulation Pillar Accuracies (0.45 * Sim-Simple + 0.55 * Sim-Hard, 0-100)
    cua_acc: float
    robo_acc: float
    gaming_acc: float
    grounding_acc: float
    # Multi-seed std across simulation tasks (percentage points)
    seed_std: float
    # Raw operational measurements used to compute Speed, Efficiency, and Robustness (0-100)
    step_latency_ms: float
    sample_budget_k: float
    zero_train_crashes: bool
    supports_passive_video: bool
    ood_retention_pct: float
    safety_compliance_pct: float
    notes: str = ""
    # Stratified 3-Tier Accuracies (0-100): Tier 1 Toy is isolated from Primary Sim Acc!
    tier1_toy_acc: float = 0.0
    tier2_sim_simple_acc: float = 0.0
    tier3_sim_hard_acc: float = 0.0
    tier_breakdown: Optional[Dict[str, Dict[str, float]]] = None
    weight_scope: str = "per_task_specialist"
    training_regime: str = "scratch_sft"

    @property
    def acc(self) -> float:
        return round(0.25 * (self.cua_acc + self.robo_acc + self.gaming_acc + self.grounding_acc), 1)

    @property
    def speed(self) -> float:
        ms = max(0.5, float(self.step_latency_ms))
        raw = 100.0 * (math.log10(5000.0) - math.log10(ms)) / (math.log10(5000.0) - math.log10(0.5))
        return round(min(100.0, max(0.0, raw)), 1)

    @property
    def efficiency(self) -> float:
        if self.sample_budget_k <= 0.1:
            data_score = 92.0
        else:
            data_score = 100.0 * min(1.0, 18.0 / max(6.0, self.sample_budget_k)) ** 0.45
        safety_bonus = 12.0 if self.zero_train_crashes else -22.0
        passive_bonus = 8.0 if self.supports_passive_video else 0.0
        util_gate = min(1.0, max(0.25, self.acc / 35.0))
        return round(min(100.0, max(0.0, (0.80 * data_score + safety_bonus + passive_bonus) * util_gate)), 1)

    @property
    def robust(self) -> float:
        return round(0.55 * self.ood_retention_pct + 0.45 * self.safety_compliance_pct, 1)

    @property
    def overall(self) -> float:
        val = (
            METRIC_WEIGHTS["acc"] * self.acc
            + METRIC_WEIGHTS["speed"] * self.speed
            + METRIC_WEIGHTS["efficiency"] * self.efficiency
            + METRIC_WEIGHTS["robust"] * self.robust
        )
        return round(val, 1)

    def to_summary_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d.update({
            "acc": self.acc,
            "speed": self.speed,
            "efficiency": self.efficiency,
            "robust": self.robust,
            "overall": self.overall,
        })
        return d


# Plug-in registries for community benchmark tasks & custom solvers
CUSTOM_TASK_REGISTRY: Dict[str, Callable] = {}
CUSTOM_TASK_TIERS: Dict[str, str] = {}
CUSTOM_SOLVER_REGISTRY: Dict[str, Callable] = {}
CUSTOM_DOMAIN_SOLVER_REGISTRY: Dict[str, Dict[str, Callable]] = {d: {} for d in ("robo", "cua", "gaming", "all")}


@dataclass
class DomainBenchEntry:
    """Single-domain leaderboard row for `LatentBench-Robo`, `LatentBench-CUA`, or `LatentBench-Gaming`."""

    key: str
    display_name: str
    domain: str  # "robo" | "cua" | "gaming"
    family: str
    provenance: str
    repo: str
    sim_simple_acc: float
    sim_hard_acc: float
    grounding_score: float
    seed_std: float
    step_latency_ms: float
    ood_retention_pct: float
    safety_compliance_pct: float
    per_task_sr: Optional[Dict[str, float]] = None
    notes: str = ""
    weight_scope: str = "per_task_specialist"
    training_regime: str = "scratch_sft"
    track_id: str = ""

    @property
    def is_generalist(self) -> bool:
        return "generalist" in self.weight_scope or self.weight_scope == "multi_task"

    @property
    def labeled_name(self) -> str:
        if self.is_generalist and not self.display_name.endswith("*"):
            return f"{self.display_name} *"
        return self.display_name

    @property
    def acc(self) -> float:
        return round(0.45 * self.sim_simple_acc + 0.55 * self.sim_hard_acc, 1)

    @property
    def speed(self) -> float:
        ms = max(0.5, float(self.step_latency_ms))
        raw = 100.0 * (math.log10(5000.0) - math.log10(ms)) / (math.log10(5000.0) - math.log10(0.5))
        return round(min(100.0, max(0.0, raw)), 1)

    @property
    def robust(self) -> float:
        return round(0.55 * self.ood_retention_pct + 0.45 * self.safety_compliance_pct, 1)

    @property
    def overall(self) -> float:
        # Domain Overall = 0.45*Acc + 0.20*Speed + 0.20*Robust + 0.15*Grounding/Safety
        val = 0.45 * self.acc + 0.20 * self.speed + 0.20 * self.robust + 0.15 * self.grounding_score
        return round(val, 1)

    def to_summary_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d.update({
            "acc": self.acc,
            "speed": self.speed,
            "robust": self.robust,
            "overall": self.overall,
        })
        return d


def register_domain_solver(name: str, domain: str, builder: Callable) -> None:
    """Register a community solver targeting a specific sub-benchmark (`robo`, `cua`, `gaming`, or `all`)."""
    valid = ("robo", "cua", "gaming", "all")
    if domain not in valid:
        raise ValueError(f"domain must be one of {valid}, got {domain}")
    CUSTOM_DOMAIN_SOLVER_REGISTRY[domain][name] = builder
    CUSTOM_SOLVER_REGISTRY[f"{domain}/{name}"] = builder


def register_benchmark_task(
    name: str,
    pillar: str,
    factory: Callable,
    tier: str = "tier3_sim_hard",
) -> None:
    """Register a new community evaluation environment under `cua`, `robo`, `gaming`, or `grounding`."""
    if pillar not in PILLAR_NAMES:
        raise ValueError(f"pillar must be one of {PILLAR_NAMES}, got {pillar}")
    if tier not in TIER_NAMES:
        raise ValueError(f"tier must be one of {TIER_NAMES}, got {tier}")
    full_key = f"{pillar}/{name}"
    CUSTOM_TASK_REGISTRY[full_key] = factory
    CUSTOM_TASK_TIERS[full_key] = tier


def register_jepa_solver(name: str, builder: Callable) -> None:
    """Register a community JEPA training/planning trick or solver for LatentBench evaluation."""
    CUSTOM_SOLVER_REGISTRY[name] = builder


def run_toy_training_probe(
    encode_fn: Callable,
    predict_fn: Optional[Callable] = None,
    batch_size: int = 32,
    action_dim: int = 4,
    image_size: int = 64,
    device: str = "cpu",
) -> Dict[str, object]:
    """Fast (<50ms) Tier-1 `Toy` online training probe to attach inside JEPA training loops.

    Synthesizes paired 2D agent-vs-distractor probe frames:
      - Batch A varies controllable agent position while holding high-entropy corner distractors fixed;
      - Batch B varies high-entropy corner distractors while holding controllable agent position fixed.
    Reports latent `std`, centered spectral `erank`, `fake_erank_collapse` flag, `ctrl_var_pct`
    (controllable variance ratio vs distractor hijacking), optional `action_sensitivity` (`do(a)`),
    and overall `healthy` boolean.
    """
    import torch

    with torch.no_grad():
        g = torch.Generator(device="cpu").manual_seed(2026)
        base_noise = torch.rand(1, 3, 14, 14, generator=g, dtype=torch.float32)

        # Pair 1: Sweep controllable foreground sprite, freeze corner distractor
        x_ctrl = torch.zeros(batch_size, 3, image_size, image_size, dtype=torch.float32)
        x_ctrl[:, :, :14, :14] = base_noise
        for i in range(batch_size):
            px = 18 + (i * 7) % (image_size - 28)
            py = 18 + (i * 11) % (image_size - 28)
            x_ctrl[i, 1:, py : py + 8, px : px + 8] = 0.92

        # Pair 2: Freeze foreground sprite, sweep high-entropy corner distractor
        x_dist = torch.zeros(batch_size, 3, image_size, image_size, dtype=torch.float32)
        x_dist[:, 1:, 28:36, 28:36] = 0.92
        x_dist[:, :, :14, :14] = torch.rand(batch_size, 3, 14, 14, generator=g, dtype=torch.float32)

        z_ctrl = encode_fn(x_ctrl.to(device)).detach().float()
        z_dist = encode_fn(x_dist.to(device)).detach().float()

        # Center along batch dim=0 BEFORE flattening spatial tokens to avoid positional-embedding fake variance
        zc = (z_ctrl - z_ctrl.mean(dim=0, keepdim=True)).reshape(-1, z_ctrl.shape[-1])
        zd = (z_dist - z_dist.mean(dim=0, keepdim=True)).reshape(-1, z_dist.shape[-1])

        std_val = float(zc.std(dim=0).mean().item())
        var_ctrl = float(zc.var(dim=0).sum().item())
        var_dist = float(zd.var(dim=0).sum().item())
        ctrl_var_pct = 100.0 * var_ctrl / max(1e-9, var_ctrl + var_dist)

        svals = torch.linalg.svdvals(zc)
        p = svals.pow(2)
        p = p / p.sum().clamp_min(1e-12)
        erank = float(torch.exp(-(p * (p + 1e-12).log()).sum()).item())
        fake_erank = bool(std_val < 1e-2 and erank > 8.0)

        act_sens = None
        if predict_fn is not None:
            a_pos = torch.ones(batch_size, action_dim, device=device) * 0.6
            a_neg = -a_pos
            z_p1 = predict_fn(z_ctrl.to(device), a_pos)
            z_p2 = predict_fn(z_ctrl.to(device), a_neg)
            if isinstance(z_p1, tuple):
                z_p1 = z_p1[0]
            if isinstance(z_p2, tuple):
                z_p2 = z_p2[0]
            act_sens = round(float((z_p1.float() - z_p2.float()).norm(dim=-1).mean().item()), 4)

        healthy = bool(std_val >= 0.05 and not fake_erank and ctrl_var_pct >= 15.0)
        return {
            "tier_role": "tier1_toy:training_probe",
            "std": round(std_val, 4),
            "erank": round(erank, 2),
            "fake_erank_collapse": fake_erank,
            "ctrl_var_pct": round(ctrl_var_pct, 2),
            "action_sensitivity": act_sens,
            "healthy": healthy,
        }


def load_official_leaderboard(repo_root: Optional[Path] = None) -> List[LatentBenchEntry]:
    """Loads the verified 3-Tier LatentBench v1.4 leaderboard (4 Pass Lines + 4 JEPA Baseline Tracks)."""
    root = repo_root or Path(__file__).resolve().parents[1]
    v14_path = root / "benchmarks" / "v14_latentbench_3tier_sim_and_hard.json"
    if v14_path.exists():
        raw = json.loads(v14_path.read_text())
        if "leaderboard_entries" in raw:
            out: List[LatentBenchEntry] = []
            for row in raw["leaderboard_entries"]:
                entry = LatentBenchEntry(**row)
                tax = _GENERAL_TAXONOMY_MAP.get(entry.key)
                if tax:
                    entry.weight_scope = tax["weight_scope"]
                    entry.training_regime = tax["training_regime"]
                out.append(entry)
            return out

    v13_path = root / "benchmarks" / "v13_latentbench_4pillars_3stage_and_variance.json"
    if v13_path.exists():
        raw = json.loads(v13_path.read_text())
        if "leaderboard_entries" in raw:
            return [LatentBenchEntry(**row) for row in raw["leaderboard_entries"]]

    return [
        LatentBenchEntry(
            key="passline_vlm_2b",
            display_name="PassLine · Qwen3.5-2B (VLM + LoRA)",
            category="pass_line",
            provenance="Pretrained 2.21B VLM (Zero-Shot & LoRA-SFT)",
            cua_acc=37.0,
            robo_acc=4.0,
            gaming_acc=13.0,
            grounding_acc=36.4,
            seed_std=2.1,
            step_latency_ms=206.0,
            sample_budget_k=18.0,
            zero_train_crashes=True,
            supports_passive_video=True,
            ood_retention_pct=52.0,
            safety_compliance_pct=75.0,
            tier1_toy_acc=25.1,
            tier2_sim_simple_acc=28.2,
            tier3_sim_hard_acc=18.0,
        ),
        LatentBenchEntry(
            key="passline_dit_1b",
            display_name="PassLine · 1.03B DiT Diffusion (Policy/MPC)",
            category="pass_line",
            provenance="From-Scratch 1.033B AdaLN-Zero Flow-Diffusion",
            cua_acc=32.5,
            robo_acc=42.8,
            gaming_acc=38.0,
            grounding_acc=42.7,
            seed_std=3.8,
            step_latency_ms=66.2,
            sample_budget_k=18.0,
            zero_train_crashes=True,
            supports_passive_video=False,
            ood_retention_pct=41.0,
            safety_compliance_pct=85.7,
            tier1_toy_acc=46.6,
            tier2_sim_simple_acc=49.5,
            tier3_sim_hard_acc=30.4,
        ),
        LatentBenchEntry(
            key="passline_classical_mpc",
            display_name="PassLine · Classical CV + PD/MPPI/A*",
            category="pass_line",
            provenance="Zero-Training Geometric CV & RGB Visual Servoing",
            cua_acc=24.0,
            robo_acc=36.5,
            gaming_acc=35.0,
            grounding_acc=20.6,
            seed_std=1.4,
            step_latency_ms=2.2,
            sample_budget_k=0.0,
            zero_train_crashes=True,
            supports_passive_video=False,
            ood_retention_pct=11.5,
            safety_compliance_pct=88.0,
            tier1_toy_acc=41.5,
            tier2_sim_simple_acc=39.2,
            tier3_sim_hard_acc=20.7,
        ),
        LatentBenchEntry(
            key="passline_rl",
            display_name="PassLine · Pixel RL (PPO-100k / SAC / IQL)",
            category="pass_line",
            provenance="From-Scratch Model-Free Online & Offline Pixel RL",
            cua_acc=19.5,
            robo_acc=18.2,
            gaming_acc=16.4,
            grounding_acc=11.3,
            seed_std=6.8,
            step_latency_ms=1.9,
            sample_budget_k=90.0,
            zero_train_crashes=False,
            supports_passive_video=False,
            ood_retention_pct=18.0,
            safety_compliance_pct=34.0,
            tier1_toy_acc=24.3,
            tier2_sim_simple_acc=22.8,
            tier3_sim_hard_acc=11.1,
        ),
    ]


def load_subbenchmark_leaderboard(
    domain: str,
    repo_root: Optional[Path] = None,
) -> List[DomainBenchEntry]:
    """Loads a vertical sub-benchmark leaderboard (`robo`, `cua`, or `gaming`).

    For `robo`, combines verified v1.4 Robo pass lines + LatentLab JEPA baselines with
    the verified v1.8 Robo P0 Community Suite (`benchmarks/v18_robo_p0_community_suite.json`).
    """
    if domain not in SUBBENCHMARK_NAMES:
        raise ValueError(f"domain must be one of {SUBBENCHMARK_NAMES}, got {domain}")
    root = repo_root or Path(__file__).resolve().parents[1]
    entries: List[DomainBenchEntry] = []

    if domain == "robo":
        v18_path = root / "benchmarks" / "v18_robo_p0_community_suite.json"
        if v18_path.exists():
            raw18 = json.loads(v18_path.read_text())
            for row in raw18.get("robo_leaderboard_entries", []):
                entry = DomainBenchEntry(**row)
                tax = _ROBO_TAXONOMY_MAP.get(entry.key)
                if tax:
                    entry.track_id = entry.track_id or tax["track_id"]
                    entry.weight_scope = tax["weight_scope"]
                    entry.training_regime = tax["training_regime"]
                entries.append(entry)
            if entries:
                entries.sort(key=lambda e: (e.acc, e.overall), reverse=True)
                return entries

    # Fallback / CUA & Gaming extraction from official v14 leaderboard
    general = load_official_leaderboard(repo_root=root)
    for e in general:
        if e.key not in (
            "passline_rl",
            "passline_classical_mpc",
            "passline_vlm_2b",
            "passline_dit_1b",
            "t1_tuned_base",
            "t3_compiled_parallel",
        ):
            continue
        dom_acc = getattr(e, f"{domain}_acc")
        tb = e.tier_breakdown or {}
        sim_s = float(tb.get("tier2_sim_simple", {}).get(domain, dom_acc))
        sim_h = float(tb.get("tier3_sim_hard", {}).get(domain, dom_acc))
        tax = _ROBO_TAXONOMY_MAP.get(e.key, {})
        entries.append(
            DomainBenchEntry(
                key=e.key,
                display_name=e.display_name,
                domain=domain,
                family=e.category,
                provenance=e.provenance,
                repo="WayneJin0918/LatentLab",
                sim_simple_acc=round(sim_s, 1),
                sim_hard_acc=round(sim_h, 1),
                grounding_score=round(e.grounding_acc, 1),
                seed_std=e.seed_std,
                step_latency_ms=e.step_latency_ms,
                ood_retention_pct=e.ood_retention_pct,
                safety_compliance_pct=e.safety_compliance_pct,
                notes=e.notes,
                weight_scope=tax.get("weight_scope", e.weight_scope),
                training_regime=tax.get("training_regime", e.training_regime),
                track_id=tax.get("track_id", "track2_scratch_jepa_sft"),
            )
        )
    entries.sort(key=lambda x: (x.acc, x.overall), reverse=True)
    return entries


def group_subbenchmark_by_track(entries: List[DomainBenchEntry]) -> Dict[str, List[DomainBenchEntry]]:
    """Groups sub-benchmark entries into strictly separated tracks sorted by Closed-Loop SR (`acc`)."""
    grouped: Dict[str, List[DomainBenchEntry]] = {k: [] for k in LEADERBOARD_TRACK_SPECS}
    for e in entries:
        tid = e.track_id if e.track_id in grouped else "track2_scratch_jepa_sft"
        grouped[tid].append(e)
    for tid in grouped:
        grouped[tid].sort(key=lambda x: (x.acc, x.overall), reverse=True)
    return grouped
