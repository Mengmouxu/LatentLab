"""LatentBench v1.4 Unified 3-Tier x 4-Pillar x 5-Metric Evaluation Protocol & Pass-Line Registry.

Separates diagnostic unit probes from real physics/browser/3D simulation & open Hard challenges:
  - 3 Tiers:
      * `tier1_toy`        : Diagnostic 2D / synthetic unit probes (isolated for <5s collapse/hijack debugging;
                             excluded from primary LatentBench v1.4 simulation capability score!)
      * `tier2_sim_simple` : Real Physics / Headless Chromium / 3D Raycast Single-Stage Standard Tasks
      * `tier3_sim_hard`   : Multi-Stage 3D Articulated Contact & Stacking (MuJoCo Franka Panda),
                             3-Stage Dark-Pattern Multi-Tab Chromium Console, 3D Key-Gate-Lava-Sentinel
                             POMDP Dungeon, 3-Box 9x9 Deadlocks, Multi-Body 3D Grounding & Depth-5 OOD ARC
                             (Core Hard subset shipped; 12 expansion Hard tasks open for Community PRs!)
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
TIER_NAMES = ("tier1_toy", "tier2_sim_simple", "tier3_sim_hard")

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


def load_official_leaderboard(repo_root: Optional[Path] = None) -> List[LatentBenchEntry]:
    """Loads the verified 3-Tier LatentBench v1.4 leaderboard (4 Pass Lines + 4 JEPA Baseline Tracks)."""
    root = repo_root or Path(__file__).resolve().parents[1]
    v14_path = root / "benchmarks" / "v14_latentbench_3tier_sim_and_hard.json"
    if v14_path.exists():
        raw = json.loads(v14_path.read_text())
        if "leaderboard_entries" in raw:
            return [LatentBenchEntry(**row) for row in raw["leaderboard_entries"]]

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
