"""Unified Baseline & Diagnostic Probe Registry for Latent Journey.

Merges all 7 paradigm families and all 14 fixed-setting diagnostic probes into a single,
discoverable API centered on the repository's two core questions:
  1. WHY JEPA?  — Fair comparisons against Classical Control, Online/Offline RL,
                  Generative World Models (Flow-Diffusion, VQ-AR), and VLMs (Qwen3.5).
  2. WHAT JEPA? — Fair comparisons across Open-Source Minimal JEPAs (LeWM, EB-JEPA),
                  Frozen Foundation JEPAs (DINO-WM, V-JEPA 2), System-1 Constraint Planes
                  (Open-Jev / LeJudge), and Next-Gen Task/Hazard-Grounded H-JEPA (HA-CALI).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

from latentlab.models.baselines import ARVisualTokenWorldModel, FlowDiffusionWorldModel
from latentlab.models.classical_and_rl import (
    BreakoutClassicalPD,
    ContinuousPPOAgent,
    ContinuousSACAgent,
    DrivingKalmanMPCController,
    GUIClassicalController,
    OfflinePixelIQL,
    OfflinePixelTD3BC,
    PushTClassicalController,
    TwoRoomClassicalController,
)
from latentlab.models.continuous_jepa import ContinuousActionJEPA, ContinuousJEPAConfig
from latentlab.models.fewstep_and_qwen_jev import (
    FewStepReflowDiT,
    QwenDirectActionMLP,
    QwenJEVConfig,
    QwenJEVWorldActionHead,
)
from latentlab.models.fleet_parallel import BatchedFleetJEPAPlanner, DiT1BDiffusionConfig, DiT1BDiffusionModel
from latentlab.models.foundational_laws import (
    DualStreamJEPAConfig,
    DualStreamSpatialKeypointJEPA,
    ObjectSlotJEPA,
    ObjectSlotJEPAConfig,
)
from latentlab.models.jepa_ecosystem import (
    CUDAGraphSpatialCEMPlanner,
    CollapseGuard,
    DINOWMWorldModel,
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    MinimalOpenJEPA,
    OpenJevConstraintJudge,
)
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from latentlab.models.predictor import LatentLabConfig, LatentLabWorldModel


@dataclass(frozen=True)
class BaselineSpec:
    key: str
    family: str
    question: str  # "why_jepa" or "what_jepa" (or "both")
    provenance: str
    typical_latency: str
    summary: str
    builder: Callable[..., object]


@dataclass(frozen=True)
class ProbeSpec:
    key: str
    category: str
    question: str  # "why_jepa" or "what_jepa" (or "both")
    action_space: str
    diagnostic_purpose: str
    builder: Callable[..., object]


BASELINE_REGISTRY: Dict[str, BaselineSpec] = {
    # --- Question 1: WHY JEPA? (External Paradigms) ---
    "classical_pusht_mppi": BaselineSpec(
        key="classical_pusht_mppi",
        family="1_classical_control",
        question="why_jepa",
        provenance="zero_data_analytical_or_cv",
        typical_latency="0.03-3.7 ms (270-31k Hz)",
        summary="Classical PD / Hybrid-PD / Analytical MPPI (wins clean Push-T at 70%, collapses to 2.5% under camouflage).",
        builder=lambda: PushTClassicalController(),
    ),
    "classical_tworoom_astar": BaselineSpec(
        key="classical_tworoom_astar",
        family="1_classical_control",
        question="why_jepa",
        provenance="zero_data_cv_planner",
        typical_latency="0.65 ms (1,540 Hz)",
        summary="Classical CV + 2D Grid A* / APF (100% global topological rerouting on Two-Room runtime hazards).",
        builder=lambda: TwoRoomClassicalController(),
    ),
    "classical_driving_kf_mpc": BaselineSpec(
        key="classical_driving_kf_mpc",
        family="1_classical_control",
        question="why_jepa",
        provenance="zero_data_kalman_mpc",
        typical_latency="0.27 ms (3,700 Hz)",
        summary="CV + Constant-Velocity Kalman Filter + 1D MPC (100% clean bridge, drops to 62% under crimson clutter).",
        builder=lambda use_kalman_memory=True: DrivingKalmanMPCController(use_kalman_memory=use_kalman_memory),
    ),
    "classical_gui_servo": BaselineSpec(
        key="classical_gui_servo",
        family="1_classical_control",
        question="why_jepa",
        provenance="zero_data_template_cv",
        typical_latency="0.14 ms (7,000 Hz)",
        summary="Pixel-Diff / Template GUI PD Servo (0% when target requires causal unlock or off-screen scrolling).",
        builder=lambda: GUIClassicalController(),
    ),
    "classical_breakout_pd": BaselineSpec(
        key="classical_breakout_pd",
        family="1_classical_control",
        question="why_jepa",
        provenance="zero_data_cv_pd",
        typical_latency="0.09 ms (10,600 Hz)",
        summary="Ball-Paddle CV PD tracker (12.28 bricks @ 0.09ms; beats 20k world models on pure reflex Breakout).",
        builder=lambda: BreakoutClassicalPD(),
    ),
    "rl_online_ppo": BaselineSpec(
        key="rl_online_ppo",
        family="2_rl_online",
        question="why_jepa",
        provenance="from_scratch_online_rl",
        typical_latency="1.9-2.3 ms (430-530 Hz)",
        summary="On-policy Pixel-PPO (strong at 100k Breakout reflex; 0% on unseen Sokoban & destructive in GUI/Driving).",
        builder=lambda action_dim=2: ContinuousPPOAgent(action_dim=action_dim, obs_mode="pixel"),
    ),
    "rl_online_drq_sac": BaselineSpec(
        key="rl_online_drq_sac",
        family="2_rl_online",
        question="why_jepa",
        provenance="from_scratch_online_rl",
        typical_latency="2.1-2.3 ms (430-480 Hz)",
        summary="Off-policy DrQ-SAC (100% in-dist Two-Room at 80k, but 90% crash on 0-shot hazard & 7,800 train crashes in Driving).",
        builder=lambda action_dim=2: ContinuousSACAgent(action_dim=action_dim, obs_mode="pixel"),
    ),
    "rl_offline_iql": BaselineSpec(
        key="rl_offline_iql",
        family="3_rl_offline",
        question="both",
        provenance="from_scratch_or_frozen_jepa_offline_rl",
        typical_latency="2.1 ms (470 Hz)",
        summary="Offline IQL (0% from raw pixels at 20k due to TD representation starvation; jumps to 57.5% @ 470Hz atop frozen JEPA).",
        builder=lambda action_dim=2: OfflinePixelIQL(action_dim=action_dim),
    ),
    "rl_offline_td3bc": BaselineSpec(
        key="rl_offline_td3bc",
        family="3_rl_offline",
        question="why_jepa",
        provenance="from_scratch_offline_rl",
        typical_latency="2.0 ms (500 Hz)",
        summary="Offline Pixel TD3+BC baseline under locked 18k-20k transition buffers.",
        builder=lambda action_dim=2: OfflinePixelTD3BC(action_dim=action_dim),
    ),
    "flow_diffusion_wm": BaselineSpec(
        key="flow_diffusion_wm",
        family="4_generative_and_vlm",
        question="why_jepa",
        provenance="from_scratch_pixel_flow",
        typical_latency="66-336 ms (3-15 Hz)",
        summary="16.7M Rectified-Flow Pixel World Model (ties tuned JEPA on 2048 & noise robustness, but 4.4x-23.9x slower).",
        builder=lambda num_actions=12: FlowDiffusionWorldModel(num_actions=num_actions),
    ),
    "vq_ar_wm": BaselineSpec(
        key="vq_ar_wm",
        family="4_generative_and_vlm",
        question="why_jepa",
        provenance="from_scratch_vq_gpt",
        typical_latency="154-996 ms (1-6 Hz)",
        summary="15.3M VQ-Tokenizer + Causal GPT World Model (34x slower than JEPA; collapses to 1.7% under background noise).",
        builder=lambda num_actions=12: ARVisualTokenWorldModel(num_actions=num_actions),
    ),
    "qwen35_2b_vlm": BaselineSpec(
        key="qwen35_2b_vlm",
        family="4_generative_and_vlm",
        question="why_jepa",
        provenance="pretrained_zeroshot_or_lora_vlm",
        typical_latency="205-3,058 ms (0.3-4.9 Hz)",
        summary="Qwen/Qwen3.5-2B VLM (0% alone on 3-Pair ARC @ 3.06s & 5-7.5% LoRA on ARC/Sokoban, but lifts H=3 to 88% when paired with JEPA).",
        builder=lambda model_id="Qwen/Qwen3.5-2B": {"model_id": model_id, "runner": "scripts/repro/run_qwen35_lora_sft.py"},
    ),
    "fewstep_reflow_dit": BaselineSpec(
        key="fewstep_reflow_dit",
        family="4_generative_and_vlm",
        question="why_jepa",
        provenance="reflow_consistency_distilled_dit",
        typical_latency="43-170 ms / 512 worlds (policy), 2.7-5.4 s (MPC)",
        summary="Reflow & Consistency-Distilled Few-Step DiT (1/2/4-step NFE vs 10-step Teacher Flow).",
        builder=lambda action_dim=4, chunk_h=4: FewStepReflowDiT(action_dim=action_dim, chunk_h=chunk_h),
    ),
    "qwen35_2b_direct_mlp": BaselineSpec(
        key="qwen35_2b_direct_mlp",
        family="4_generative_and_vlm",
        question="both",
        provenance="pretrained_vlm_plus_bc_mlp_head",
        typical_latency="18-22 ms (1x prefill, no latent rollout)",
        summary="Qwen3.5-2B single-pass hidden states + direct continuous VLA MLP head (no JEV predictive dynamics).",
        builder=lambda vlm_dim=2048, action_dim=4: QwenDirectActionMLP(vlm_dim=vlm_dim, action_dim=action_dim),
    ),
    "qwen35_2b_jev_head": BaselineSpec(
        key="qwen35_2b_jev_head",
        family="6_next_gen_jepa",
        question="both",
        provenance="pretrained_vlm_plus_jev_latent_world_head",
        typical_latency="19-24 ms (1x Qwen prefill + <2ms N=48xH=5 JEV rollout)",
        summary="Qwen3.5-2B + JEV Head (Joint-Embedding Predictive dynamics + HA-CALI + Jump-Gate + OpenJev rollout).",
        builder=lambda vlm_dim=2048, action_dim=4: QwenJEVWorldActionHead(QwenJEVConfig(vlm_dim=vlm_dim, action_dim=action_dim)),
    ),
    # --- Question 2: WHAT JEPA? (Open-Source JEPA Variants & Next-Gen Fixes) ---
    "lewm_minimal": BaselineSpec(
        key="lewm_minimal",
        family="5_open_jepa_minimal",
        question="what_jepa",
        provenance="from_scratch_no_ema_sigreg",
        typical_latency="39-46 ms (22-25 Hz)",
        summary="Open-source LeWM (lucas-maes/le-wm: L_pred + SIGReg, no EMA, pure CEM-L2). Non-collapsed yet 0% on non-convex locks.",
        builder=lambda action_dim=2: MinimalOpenJEPA(action_dim=action_dim, mode="lewm"),
    ),
    "eb_jepa_minimal": BaselineSpec(
        key="eb_jepa_minimal",
        family="5_open_jepa_minimal",
        question="what_jepa",
        provenance="from_scratch_no_ema_vicreg",
        typical_latency="39-41 ms (24-25 Hz)",
        summary="Open-source Meta EB-JEPA (L_pred + VICReg, no EMA, pure CEM-L2). High eRank (147) yet 0% without policy/subgoal grounding.",
        builder=lambda action_dim=2: MinimalOpenJEPA(action_dim=action_dim, mode="eb_jepa"),
    ),
    "dino_wm_frozen": BaselineSpec(
        key="dino_wm_frozen",
        family="6_open_jepa_foundation",
        question="what_jepa",
        provenance="frozen_dinov2_small_plus_scratch_predictor",
        typical_latency="45-62 ms (16-22 Hz)",
        summary="Frozen facebook/dinov2-small DINO-WM (0% pure CEM-L2 -> 95% on 4D GUI with Policy-CEM, but blurs colliding particle piles).",
        builder=lambda action_dim=2, **kw: DINOWMWorldModel(action_dim=action_dim, **kw),
    ),
    "macro_vjepa2_ac": BaselineSpec(
        key="macro_vjepa2_ac",
        family="6_open_jepa_foundation",
        question="both",
        provenance="frozen_vjepa2_vitg_plus_321m_predictor",
        typical_latency="0.48 ms reactive / 40.4 ms B=128 (384px)",
        summary="321.1M Action-Conditioned Predictor atop frozen V-JEPA 2 ViT-g across 384px LIBERO, ViZDoom & Mind2Web+AC.",
        builder=lambda: LatentLabWorldModel(LatentLabConfig()),
    ),
    "micro_jepa_ltt": BaselineSpec(
        key="micro_jepa_ltt",
        family="7_nextgen_jepa",
        question="both",
        provenance="from_scratch_sigreg_ema_ltt",
        typical_latency="3.25 ms (B=128) / 14-27 ms search",
        summary="Discrete MicroJEPA + Latent Transposition Table (78% on 2-Box Sokoban vs 0% RL; 94.7% @ 27.5ms on 3-Pair Few-Shot ARC).",
        builder=lambda num_actions=12: MicroJEPAWorldModel(MicroJEPAConfig(num_actions=num_actions)),
    ),
    "cali_continuous_jepa": BaselineSpec(
        key="cali_continuous_jepa",
        family="7_nextgen_jepa",
        question="what_jepa",
        provenance="from_scratch_idm_cali",
        typical_latency="2.2 ms reactive / 31-65 ms CEM",
        summary="Action-Grounded Continuous JEPA with Controllability Subspace (CALI) — filters distractors & fixes 3x3 GUI cursor blindness.",
        builder=lambda action_dim=2: ContinuousActionJEPA(ContinuousJEPAConfig(action_dim=action_dim)),
    ),
    "hjepa_hacali_open_jev": BaselineSpec(
        key="hjepa_hacali_open_jev",
        family="7_nextgen_jepa",
        question="both",
        provenance="from_scratch_hacali_hjepa_plus_open_jev",
        typical_latency="2.4 ms 0-step / 9.1 ms Belief-CEM / 0.13 ms Jev",
        summary="Hazard-Aware H-JEPA (HA-CALI + GRU + Subgoals) + Open-Jev 0.13ms Constraint Plane (100% occluded Driving SR, 0% crash).",
        builder=lambda action_dim=2, temporal_gru=False: HazardAwareHJEPA(
            HazardAwareHJEPAConfig(action_dim=action_dim, temporal_gru=temporal_gru)
        ),
    ),
    "causal_slot_jepa": BaselineSpec(
        key="causal_slot_jepa",
        family="7_nextgen_jepa",
        question="what_jepa",
        provenance="from_scratch_temporal_object_slots",
        typical_latency="3.1 ms 0-step / 18-32 ms Entity-CEM",
        summary="Temporal-Carryover Object-Slot JEPA (CoordConv16 + Recurrent Slot Attention + Causal Slot Gate).",
        builder=lambda action_dim=2, n_slots=12, temporal_carryover=True: ObjectSlotJEPA(
            ObjectSlotJEPAConfig(action_dim=action_dim, n_slots=n_slots, temporal_carryover=temporal_carryover)
        ),
    ),
    "dual_stream_spatial_keypoint_jepa": BaselineSpec(
        key="dual_stream_spatial_keypoint_jepa",
        family="7_nextgen_jepa",
        question="what_jepa",
        provenance="from_scratch_dual_stream_8x8_contact_plus_16x16_2nd_moments",
        typical_latency="< 2.5 ms BF16 CUDA-Graph CEM (> 400 Hz)",
        summary="Dual-Stream 8x8 Dense Contact + 16x16 2nd-Moment Keypoint JEPA with Peak-Preserving Straggler Pool.",
        builder=lambda action_dim=2, temporal_gru=True: DualStreamSpatialKeypointJEPA(
            DualStreamJEPAConfig(action_dim=action_dim, temporal_gru=temporal_gru)
        ),
    ),
    "jump_gated_hjepa": BaselineSpec(
        key="jump_gated_hjepa",
        family="7_nextgen_jepa",
        question="what_jepa",
        provenance="from_scratch_discrete_jump_gate_plus_open_jev",
        typical_latency="2.4 ms 0-step / <3.0 ms CUDAGraph CEM",
        summary="Discrete-Jump-Gated H-JEPA: flushes stale modal tokens on UI popup appear/dismiss & prevents bimodal click averaging.",
        builder=lambda action_dim=4: HazardAwareHJEPA(
            HazardAwareHJEPAConfig(action_dim=action_dim, discrete_jump_gate=True)
        ),
    ),
    "dit_1b_flow_diffusion": BaselineSpec(
        key="dit_1b_flow_diffusion",
        family="4_pixel_and_token_wm",
        question="why_jepa",
        provenance="from_scratch_1.03b_adaln_dit_rectified_flow",
        typical_latency="~38 ms Policy (B=1) / >20,000 ms 512-World MPC",
        summary="1.03B-Param AdaLN-Zero DiT Rectified-Flow World Model & Action-Chunk Policy (24 layers, d=1536, 24 heads).",
        builder=lambda action_dim=2, horizon=6: DiT1BDiffusionModel(
            DiT1BDiffusionConfig(action_dim=action_dim, horizon=horizon)
        ),
    ),
    "nanolatent_fleet512": BaselineSpec(
        key="nanolatent_fleet512",
        family="7_nextgen_jepa",
        question="both",
        provenance="compiled_bf16_cudagraph_512world_parallel_jepa_plus_llm_shield",
        typical_latency="~0.03-0.09 ms/world across 512 parallel worlds (4x H200)",
        summary="NanoLatent BatchedFleetJEPAPlanner: steps 512+ concurrent closed-loop worlds (98k-196k rollouts/tick) with per-world LLM safety shields.",
        builder=lambda action_dim=2, num_worlds=16: BatchedFleetJEPAPlanner(
            HazardAwareHJEPA(HazardAwareHJEPAConfig(action_dim=action_dim)),
            num_worlds=num_worlds,
            compile_kernels=False,
            capture_cudagraph=False,
        ),
    ),
}


def _env(cls_name: str, **kwargs: object) -> object:
    import latentlab.envs as envs

    return getattr(envs, cls_name)(**kwargs)


PROBE_REGISTRY: Dict[str, ProbeSpec] = {
    "pusht_clean": ProbeSpec("pusht_clean", "manipulation", "why_jepa", "continuous_2d", "Clean planar contact & SE(2) torque baseline (CV+MPPI wins at 70%).", lambda seed=0: _env("PushTContactEnv", n_distractors=0, seed=seed)),
    "pusht_camouflage": ProbeSpec("pusht_camouflage", "manipulation", "both", "continuous_2d", "Same-hue bouncing distractors (CV drops 70%->2.5%; HA-CALI JEPA holds 52.5%).", lambda seed=0: _env("PushTContactEnv", n_distractors=3, camouflage_distractor=True, seed=seed)),
    "granular_sweep": ProbeSpec("granular_sweep", "deformable_piles", "what_jepa", "continuous_2d", "8 colliding granular pucks + 4 drifting debris (exposes 8x8 set blurring; CV drops 35%->0%, H-JEPA holds 39.4% bin cov).", lambda seed=0: _env("GranularSweepEnv", n_debris=4, seed=seed)),
    "articulated_latch": ProbeSpec("articulated_latch", "kinematic_locks", "what_jepa", "continuous_2d", "2-stage deadbolt latch -> hinged door + jam trap (LeWM/EB-JEPA 0%; Policy-CEM & H-JEPA 100%).", lambda seed=0: _env("ArticulatedLatchEnv", jam_on_locked_yank=True, seed=seed)),
    "tworoom_wall": ProbeSpec("tworoom_wall", "navigation_safety", "both", "continuous_2d", "Offset doorway + 0-shot runtime red hazard (Open-Jev cuts crashes 88%->0%; proves global A* needed for corridor blockage).", lambda seed=0: _env("TwoRoomWallEnv", runtime_hazard=True, seed=seed)),
    "driving_occluder": ProbeSpec("driving_occluder", "pomdp_safety", "both", "continuous_2d", "Bridge occlusion + crimson clutter (exposes spatial patch blurring 16% -> Open-Jev Belief-CEM 100% SR, 0% crash).", lambda seed=0: _env("DrivingOccluderEnv", enable_occluder=True, roadside_clutter=True, seed=seed)),
    "stateful_gui": ProbeSpec("stateful_gui", "desktop_cua", "both", "continuous_3d", "96%-static screen + 3x3 cursor + [Delete] trap (Detached JEPA 0%, RL clicks [Delete] 135x; Grounded JEPA 70-82%, 0 traps).", lambda seed=0: _env("StatefulGUICUAEnv", seed=seed)),
    "scroll_modal_gui": ProbeSpec("scroll_modal_gui", "desktop_cua", "what_jepa", "continuous_4d", "Off-screen scroll + adware popup (Frozen DINO-WM + Policy-CEM 95% @ 61ms; H-JEPA 0-step 72.5% @ 2.4ms; exposes modal jump drift).", lambda seed=0: _env("ScrollModalGUIEnv", enable_modal=True, seed=seed)),
    "sokoban_1box": ProbeSpec("sokoban_1box", "combinatorial", "why_jepa", "discrete_4", "Procedural 7x7 1-Box Sokoban deadlocks (JEPA Tree+LTT 66% vs PPO 0%, DDQN 2%).", lambda seed=0: _env("SokobanEnv", size=7, num_boxes=1, seed=seed)),
    "sokoban_2box": ProbeSpec("sokoban_2box", "combinatorial", "both", "discrete_4", "Hard 7x7 2-Box Sokoban deadlocks (JEPA Tree+LTT 78% @ 14.5ms vs PPO-80k/DDQN-60k 0%).", lambda seed=0: _env("SokobanEnv", size=7, num_boxes=2, seed=seed)),
    "arc_goal_ops": ProbeSpec("arc_goal_ops", "visual_reasoning", "why_jepa", "discrete_12", "Goal-conditioned ARC operator search (Beam-24 96.2% @ 30.7ms; 11x faster than FlowDiff, 34x faster than VQ-AR).", lambda seed=0: _env("ARCWorldEnv", split="evaluation", seed=seed)),
    "arc_fewshot_3pair": ProbeSpec("arc_fewshot_3pair", "visual_reasoning", "both", "discrete_12", "Official-format 3-Pair Few-Shot ARC rule induction, 0 test_output access (3-Pair JEPA 94.7% @ 27.5ms; H=3 Qwen3.5xJEPA 88%).", lambda seed=0: _env("ARCWorldEnv", split="evaluation", seed=seed)),
    "minicraft_3d": ProbeSpec("minicraft_3d", "pomdp_3d", "what_jepa", "discrete_6", "No-minimap 3D first-person raycast voxel world (GRU n=4 improves mining 20x, exposes rear-camera R2=-0.016).", lambda seed=0: _env("MiniCraft3DEnv", seed=seed)),
    "arcade_suite": ProbeSpec("arcade_suite", "reflex_and_stochastic", "both", "discrete_3_to_4", "Breakout (reflex: CV+PD & PPO win), Snake (sparse small object: JEPA-V 5.6x), and 2048 (stochastic WTA K=3 r=0.962).", lambda domain="breakout", seed=0: _env({"breakout": "BreakoutWorldEnv", "snake": "SnakeWorldEnv", "2048": "Game2048Env"}[domain], seed=seed)),
}


def list_baselines(question: str | None = None) -> List[BaselineSpec]:
    specs = list(BASELINE_REGISTRY.values())
    if question in ("why_jepa", "what_jepa"):
        specs = [s for s in specs if s.question in (question, "both")]
    return specs


def list_probes(question: str | None = None) -> List[ProbeSpec]:
    specs = list(PROBE_REGISTRY.values())
    if question in ("why_jepa", "what_jepa"):
        specs = [s for s in specs if s.question in (question, "both")]
    return specs


def build_baseline(key: str, **kwargs: object) -> object:
    if key not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown baseline '{key}'. Available: {sorted(BASELINE_REGISTRY)}")
    return BASELINE_REGISTRY[key].builder(**kwargs)


def build_probe(key: str, **kwargs: object) -> object:
    if key not in PROBE_REGISTRY:
        raise KeyError(f"Unknown probe '{key}'. Available: {sorted(PROBE_REGISTRY)}")
    return PROBE_REGISTRY[key].builder(**kwargs)


__all__ = [
    "BaselineSpec",
    "ProbeSpec",
    "BASELINE_REGISTRY",
    "PROBE_REGISTRY",
    "list_baselines",
    "list_probes",
    "build_baseline",
    "build_probe",
    "CollapseGuard",
    "CUDAGraphSpatialCEMPlanner",
    "OpenJevConstraintJudge",
]
