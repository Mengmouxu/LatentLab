"""LatentBench Unified 4-Pillar x 5-Metric Evaluation Protocol & Pass-Line Registry.

Covers the full JEPA evaluation lifecycle across:
  - 4 Pillars : `cua`, `robo`, `gaming`, `grounding`
  - 5 Metrics : `acc` (0-100), `speed` (0-100), `efficiency` (0-100), `robust` (0-100), `overall` (0-100)
  - 4 Official Pass Lines:
      1. `passline_vlm_2b`        (`Qwen3.5-2B`, 2.21B Pretrained + LoRA-SFT)
      2. `passline_dit_1b`        (`1.03B DiT` Flow-Diffusion Policy / MPC)
      3. `passline_classical_mpc` (`CV + PD / MPPI / KF+MPC / Grid A*`)
      4. `passline_rl`            (`PPO-100k / DrQ-SAC-80k / Offline Pixel IQL`)
  - 4 Preliminary JEPA Baseline Tracks:
      Track 1: Base Training & Hyperparameter Search (`Untuned` vs `Tuned SIGReg+EMA+CollapseGuard`)
      Track 2: LLM-Style 3-Stage Pipeline (`Stage 1 Pretrain` -> `Stage 2 SFT` -> `Stage 3 Anchored RL`)
      Track 3: Parallel Rollout Infra (`Python Loop` -> `CUDAGraph` -> `512x BatchedFleet + LLM Shield`)
      Track 4: Optional Architectural Tricks & Multi-Seed Variance Matrix
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional


PILLAR_NAMES = ("cua", "robo", "gaming", "grounding")

METRIC_WEIGHTS: Dict[str, float] = {
    "acc": 0.35,
    "speed": 0.20,
    "efficiency": 0.20,
    "robust": 0.25,
}


@dataclass
class LatentBenchEntry:
    key: str
    display_name: str
    category: str  # "pass_line" | "track1_base" | "track2_3stage" | "track3_parallel" | "track4_trick"
    provenance: str
    # Per-pillar accuracy / task score (0-100)
    cua_acc: float
    robo_acc: float
    gaming_acc: float
    grounding_acc: float
    # Multi-seed std across pillars (percentage points)
    seed_std: float
    # Raw operational measurements used to compute Speed, Efficiency, and Robustness (0-100)
    step_latency_ms: float           # Effective per-world planning/control latency (ms)
    sample_budget_k: float           # Training transitions in thousands (0 for zero-shot)
    zero_train_crashes: bool         # True if offline/safe training with 0 physical crashes
    supports_passive_video: bool     # True if utilizes unlabeled passive video (>=80% recovery)
    ood_retention_pct: float         # Performance retention under camouflage / noise / wind OOD (0-100)
    safety_compliance_pct: float     # 100 - runtime hazard / trap violation rate (0-100)
    notes: str = ""

    @property
    def acc(self) -> float:
        return round(0.25 * (self.cua_acc + self.robo_acc + self.gaming_acc + self.grounding_acc), 1)

    @property
    def speed(self) -> float:
        # Log-latency score: <=0.5 ms -> 100, 3 ms -> 80.5, 50 ms -> 50.0, 500 ms -> 25.0, >=5000 ms -> 0
        ms = max(0.5, float(self.step_latency_ms))
        raw = 100.0 * (math.log10(5000.0) - math.log10(ms)) / (math.log10(5000.0) - math.log10(0.5))
        return round(min(100.0, max(0.0, raw)), 1)

    @property
    def efficiency(self) -> float:
        # Combines sample efficiency (<=18k transitions vs 80k-100k online RL), zero-crash safety, and passive video
        if self.sample_budget_k <= 0.1:
            data_score = 92.0
        else:
            data_score = 100.0 * min(1.0, 18.0 / max(6.0, self.sample_budget_k)) ** 0.45
        safety_bonus = 12.0 if self.zero_train_crashes else -22.0
        passive_bonus = 8.0 if self.supports_passive_video else 0.0
        # Penalize methods whose accuracy is near-zero despite small budget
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
CUSTOM_SOLVER_REGISTRY: Dict[str, Callable] = {}


def register_benchmark_task(name: str, pillar: str, factory: Callable) -> None:
    """Register a new community evaluation environment under `cua`, `robo`, `gaming`, or `grounding`."""
    if pillar not in PILLAR_NAMES:
        raise ValueError(f"pillar must be one of {PILLAR_NAMES}, got {pillar}")
    CUSTOM_TASK_REGISTRY[f"{pillar}/{name}"] = factory


def register_jepa_solver(name: str, builder: Callable) -> None:
    """Register a community JEPA training/planning trick or solver for LatentBench evaluation."""
    CUSTOM_SOLVER_REGISTRY[name] = builder


def load_official_leaderboard(repo_root: Optional[Path] = None) -> List[LatentBenchEntry]:
    """Loads the verified LatentBench leaderboard (4 Official Pass Lines + 4 JEPA Baseline Tracks)."""
    root = repo_root or Path(__file__).resolve().parents[1]
    v13_path = root / "benchmarks" / "v13_latentbench_4pillars_3stage_and_variance.json"
    if v13_path.exists():
        raw = json.loads(v13_path.read_text())
        if "leaderboard_entries" in raw:
            return [LatentBenchEntry(**row) for row in raw["leaderboard_entries"]]

    # Fallback canonical entries backed by benchmarks/ waves E01-V12 if v13 not yet generated
    return [
        LatentBenchEntry(
            key="passline_vlm_2b",
            display_name="PassLine · Qwen3.5-2B (VLM + LoRA)",
            category="pass_line",
            provenance="Pretrained 2.21B VLM (Zero-Shot & LoRA-SFT)",
            cua_acc=42.5,
            robo_acc=5.0,
            gaming_acc=14.0,
            grounding_acc=38.8,
            seed_std=1.8,
            step_latency_ms=206.0,
            sample_budget_k=18.0,
            zero_train_crashes=True,
            supports_passive_video=True,
            ood_retention_pct=52.0,
            safety_compliance_pct=75.0,
            notes="Strong semantic instruction parsing; fails continuous contact physics & 512-world speed (4.35s).",
        ),
        LatentBenchEntry(
            key="passline_dit_1b",
            display_name="PassLine · 1.03B DiT Diffusion (Policy/MPC)",
            category="pass_line",
            provenance="From-Scratch 1.033B AdaLN-Zero Flow-Diffusion",
            cua_acc=28.6,
            robo_acc=48.2,
            gaming_acc=64.0,
            grounding_acc=45.6,
            seed_std=3.4,
            step_latency_ms=66.2,
            sample_budget_k=18.0,
            zero_train_crashes=True,
            supports_passive_video=False,
            ood_retention_pct=41.0,
            safety_compliance_pct=85.7,
            notes="Strong trajectory cloning; hits 401x parallel MPC wall (21.6s) & 86x RL wall (1,350s).",
        ),
        LatentBenchEntry(
            key="passline_classical_mpc",
            display_name="PassLine · Classical CV + PD/MPPI/A*",
            category="pass_line",
            provenance="Zero-Training Geometric CV & Privileged/RGB MPC",
            cua_acc=35.0,
            robo_acc=68.5,
            gaming_acc=44.0,
            grounding_acc=18.7,
            seed_std=0.9,
            step_latency_ms=2.2,
            sample_budget_k=0.0,
            zero_train_crashes=True,
            supports_passive_video=False,
            ood_retention_pct=11.5,
            safety_compliance_pct=88.0,
            notes="Wins clean <4ms reflex; collapses 70% -> 2.5% under same-color camouflage clutter.",
        ),
        LatentBenchEntry(
            key="passline_rl",
            display_name="PassLine · Pixel RL (PPO-100k / SAC / IQL)",
            category="pass_line",
            provenance="From-Scratch Model-Free Online & Offline Pixel RL",
            cua_acc=26.2,
            robo_acc=24.5,
            gaming_acc=38.4,
            grounding_acc=8.0,
            seed_std=6.8,
            step_latency_ms=1.9,
            sample_budget_k=90.0,
            zero_train_crashes=False,
            supports_passive_video=False,
            ood_retention_pct=18.0,
            safety_compliance_pct=34.0,
            notes="Fast 1.9ms inference; 0% on 2-Box Sokoban deadlocks & 7,800 online training crashes.",
        ),
    ]
