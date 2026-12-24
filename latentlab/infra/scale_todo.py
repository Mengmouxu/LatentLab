"""Large-Scale JEPA Training Blueprint, Data-Mixture Curriculum & Community TODOs (`latentlab/infra/scale_todo.py`).

Defines concrete, parameter-counted distributed configurations (`Action-JEPA-1.1B-Dense` and
`MoE-Action-JEPA-3.8B-A1.1B`), a 3-phase video/image/embodied/GUI data-mixture curriculum grounded in
`V-JEPA 2` (`VideoMix22M` + `DROID`), `DINOv2` / `I-JEPA`, `OXE`, and `DeepSeek-V3` MoE practices,
an analytical FLOPs / H100-hour budget estimator, and structured open engineering TODOs.

Run directly to verify parameter counts, phase weight normalization, and compute budgets:
    python -m latentlab.infra.scale_todo
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class LargeScaleJEPASpec:
    name: str
    encoder_arch: str
    encoder_dim: int
    encoder_layers: int
    predictor_dim: int
    predictor_layers: int
    num_routed_experts: int
    top_k_experts: int
    approx_total_params_b: float
    approx_active_params_b: float
    parallelism_strategy: str
    encoder_moe_layers: int = 0
    shared_experts: int = 1

    def analytical_param_breakdown_b(self) -> Dict[str, float]:
        """Analytical SwiGLU-Transformer parameter estimate (in billions, trainable online branch)."""
        # SwiGLU FFN hidden ~= 8/3 * d (~2.67d) -> Attn (4 d^2) + SwiGLU (3 * d * 2.67d = 8 d^2) = 12 d^2
        d_e = float(self.encoder_dim)
        d_p = float(self.predictor_dim)

        enc_dense_l = self.encoder_layers - self.encoder_moe_layers
        enc_dense = enc_dense_l * (12.0 * d_e * d_e)
        if self.encoder_moe_layers > 0 and self.num_routed_experts > 0:
            # Fine-grained experts (DeepSeek-V3 style): 1 shared + Top-2 routed == 1x dense FFN width (8 d^2)
            exp_ffn_e = (8.0 / 3.0) * d_e * d_e
            enc_moe_total = self.encoder_moe_layers * (
                4.0 * d_e * d_e + (self.shared_experts + self.num_routed_experts) * exp_ffn_e
            )
            enc_moe_active = self.encoder_moe_layers * (
                4.0 * d_e * d_e + (self.shared_experts + self.top_k_experts) * exp_ffn_e
            )
        else:
            enc_moe_total = 0.0
            enc_moe_active = 0.0

        # Predictor includes AdaLN conditioning (~2 d^2 per layer)
        if self.num_routed_experts > 0:
            exp_ffn_p = (8.0 / 3.0) * d_p * d_p
            pred_total = self.predictor_layers * (
                6.0 * d_p * d_p + (self.shared_experts + self.num_routed_experts) * exp_ffn_p
            )
            pred_active = self.predictor_layers * (
                6.0 * d_p * d_p + (self.shared_experts + self.top_k_experts) * exp_ffn_p
            )
        else:
            pred_total = self.predictor_layers * (14.0 * d_p * d_p)
            pred_active = pred_total

        embed_proj = 4.0 * d_e * d_p + 16.0 * d_e * d_e  # patch embed + cross-dim projections + heads
        tot_b = (enc_dense + enc_moe_total + pred_total + embed_proj) / 1e9
        act_b = (enc_dense + enc_moe_active + pred_active + embed_proj) / 1e9
        ema_teacher_b = (enc_dense + enc_moe_total) / 1e9
        return {
            "encoder_total_b": round((enc_dense + enc_moe_total) / 1e9, 3),
            "predictor_total_b": round(pred_total / 1e9, 3),
            "total_trainable_b": round(tot_b, 3),
            "active_per_token_b": round(act_b, 3),
            "ema_teacher_b": round(ema_teacher_b, 3),
        }


@dataclass(frozen=True)
class DataSourceSpec:
    bucket_id: str
    category: str
    datasets: str
    has_ground_truth_action: bool
    phase1_weight: float
    phase2_weight: float
    phase3_weight: float
    filtering_rule: str
    role: str


@dataclass(frozen=True)
class PretrainPhaseSpec:
    phase_id: str
    name: str
    resolution: int
    num_frames: int
    patch_size: int
    tubelet_size: int
    visible_ratio: float
    global_batch_clips: int
    steps: int
    rollout_horizon: str
    lr_schedule: str
    moe_overhead_mult: float

    @property
    def tokens_per_clip_total(self) -> int:
        return (self.num_frames // self.tubelet_size) * ((self.resolution // self.patch_size) ** 2)

    @property
    def visible_tokens_per_clip(self) -> int:
        return int(round(self.tokens_per_clip_total * self.visible_ratio))

    @property
    def total_visible_tokens_b(self) -> float:
        return (self.visible_tokens_per_clip * self.global_batch_clips * self.steps) / 1e9

    @property
    def total_patch_tokens_b(self) -> float:
        return (self.tokens_per_clip_total * self.global_batch_clips * self.steps) / 1e9


SCALE_BLUEPRINTS: Dict[str, LargeScaleJEPASpec] = {
    "let_1b4_reuse": LargeScaleJEPASpec(
        name="LeT-1.4B (Reused Pretrain Backbone)",
        encoder_arch="LeT-1.4B (24L x 2048d Next-Embedding Transformer + Frozen RAEv2 DINOv3-L + vMF MixtureHead)",
        encoder_dim=2048,
        encoder_layers=24,
        predictor_dim=2048,
        predictor_layers=0,
        num_routed_experts=0,
        top_k_experts=0,
        approx_total_params_b=1.67,
        approx_active_params_b=1.67,
        parallelism_strategy="Single-GPU BF16 + LoRA (r=16, 7.6M) + Zero-VRAM disable_lora SFT-KL Anchor",
        encoder_moe_layers=0,
        shared_experts=0,
    ),
    "let_7b_reuse": LargeScaleJEPASpec(
        name="LeT-7B (Reused Pretrain Backbone)",
        encoder_arch="LeT-7B (32L x 4096d Next-Embedding Transformer + Frozen RAEv2 DINOv3-L + vMF MixtureHead)",
        encoder_dim=4096,
        encoder_layers=32,
        predictor_dim=4096,
        predictor_layers=0,
        num_routed_experts=0,
        top_k_experts=0,
        approx_total_params_b=7.06,
        approx_active_params_b=7.06,
        parallelism_strategy="Single-H200 BF16 + LoRA (r=16/32) or FSDP2 + Zero-VRAM disable_lora SFT-KL Anchor",
        encoder_moe_layers=0,
        shared_experts=0,
    ),
    "jepa_1b_dense_3stage": LargeScaleJEPASpec(
        name="Action-JEPA-1.1B-Dense",
        encoder_arch="ViT-g/16 (3D-RoPE + QK-Norm + Context-Mask Pruning)",
        encoder_dim=1408,
        encoder_layers=40,
        predictor_dim=1024,
        predictor_layers=12,
        num_routed_experts=0,
        top_k_experts=0,
        approx_total_params_b=1.16,
        approx_active_params_b=1.16,
        parallelism_strategy="PyTorch FSDP2 (Full-Shard BF16) + Async CUDA-Stream EMA",
        encoder_moe_layers=0,
        shared_experts=0,
    ),
    "jepa_3b8_a1b1_moe": LargeScaleJEPASpec(
        name="MoE-Action-JEPA-3.8B-A1.1B",
        encoder_arch="ViT-g/16 (28L Dense + 12L MoE-FFN) + 16L Sparse-MoE Dynamics Predictor",
        encoder_dim=1408,
        encoder_layers=40,
        predictor_dim=1024,
        predictor_layers=16,
        num_routed_experts=16,
        top_k_experts=2,
        approx_total_params_b=3.82,
        approx_active_params_b=1.14,
        parallelism_strategy="FSDP2 (Encoder DP) + Expert Parallelism (EP=8/16 Grouped GEMM) + Aux-Free Router Bias",
        encoder_moe_layers=12,
        shared_experts=1,
    ),
}


PRETRAIN_DATA_SOURCES: List[DataSourceSpec] = [
    DataSourceSpec(
        bucket_id="open_video",
        category="General Open-World Video",
        datasets="Panda-70M (motion-filtered), Kinetics-700, InternVid / HowTo100M",
        has_ground_truth_action=False,
        phase1_weight=0.35,
        phase2_weight=0.10,
        phase3_weight=0.00,
        filtering_rule="Bilateral optical-flow threshold (drop static slides & hard scene cuts); 4-8 FPS",
        role="Broad object appearance, camera motion, and macroscopic physics priors",
    ),
    DataSourceSpec(
        bucket_id="ego_interaction",
        category="First-Person & Hand-Object Video",
        datasets="Ego4D, Ego-Exo4D, Something-Something v2, EPIC-KITCHENS",
        has_ground_truth_action=False,
        phase1_weight=0.25,
        phase2_weight=0.35,
        phase3_weight=0.10,
        filtering_rule="Active hand-object interaction clips; suppress pure background/walking segments",
        role="Contact causality, occlusion permanence, and fine-grained manipulation dynamics",
    ),
    DataSourceSpec(
        bucket_id="highres_images",
        category="High-Res Static Images (Pseudo-Video)",
        datasets="ImageNet-22K, DataComp-1B / SA-1B curated subset (micro pan/zoom clips)",
        has_ground_truth_action=False,
        phase1_weight=0.20,
        phase2_weight=0.10,
        phase3_weight=0.00,
        filtering_rule="Aesthetic + dedup filter; convert to 2-frame identity or synthetic smooth camera crop",
        role="Prevent video motion-blur degradation and anchor crisp spatial grounding",
    ),
    DataSourceSpec(
        bucket_id="synthetic_game",
        category="Synthetic 3D Physics & Game POMDP",
        datasets="Kubric / IntPhys, MineRL / VPT, MuJoCo / ManiSkill3 synthetic rollouts",
        has_ground_truth_action=False,
        phase1_weight=0.10,
        phase2_weight=0.10,
        phase3_weight=0.15,
        filtering_rule="Balanced episode lengths with occlusion, multi-object contact, and deadlock states",
        role="Clean causal counterfactuals, POMDP memory, and multi-step planning structure",
    ),
    DataSourceSpec(
        bucket_id="embodied_robot",
        category="Action-Labeled Robotics Trajectories",
        datasets="Open X-Embodiment (OXE), DROID, BridgeData V2, LIBERO",
        has_ground_truth_action=True,
        phase1_weight=0.05,
        phase2_weight=0.20,
        phase3_weight=0.45,
        filtering_rule="Unified 7-DoF delta-EEF action normalization at 5-10 Hz; drop failed/idle tails",
        role="Anchor LatentActionBridge FSQ codebook early; drive HA-CALI 3D control in Phase 2-3",
    ),
    DataSourceSpec(
        bucket_id="digital_gui",
        category="Digital Desktop & Web GUI Trajectories",
        datasets="AndroidControl, GUI-Odyssey, Mind2Web, OSWorld / Chromium traces",
        has_ground_truth_action=True,
        phase1_weight=0.05,
        phase2_weight=0.15,
        phase3_weight=0.30,
        filtering_rule="Unified normalized (x, y, action_type) schema; preserve pre/post DOM transition pairs",
        role="Seed discrete state-jump experts early for MoE; power multi-stage CUA flows",
    ),
]


PRETRAIN_CURRICULUM_1B: List[PretrainPhaseSpec] = [
    PretrainPhaseSpec(
        phase_id="Phase-1",
        name="Foundation Spatio-Temporal Pretrain (WSD Stable)",
        resolution=256,
        num_frames=16,
        patch_size=16,
        tubelet_size=2,
        visible_ratio=0.25,
        global_batch_clips=2048,
        steps=60_000,
        rollout_horizon="H=1 (tubelet masked prediction)",
        lr_schedule="WSD: 3k warmup -> stable peak 3e-4 (AdamW b2=0.95, QK-Norm)",
        moe_overhead_mult=1.20,
    ),
    PretrainPhaseSpec(
        phase_id="Phase-2",
        name="High-Res & Long-Horizon Cooldown (Annealing)",
        resolution=384,
        num_frames=32,
        patch_size=16,
        tubelet_size=2,
        visible_ratio=0.25,
        global_batch_clips=512,
        steps=15_000,
        rollout_horizon="H=1 -> 4 -> 8 (Teacher-Forcing annealing)",
        lr_schedule="WSD cosine/linear decay 3e-4 -> 1e-5; EMA tau 0.996 -> 0.9995",
        moe_overhead_mult=1.22,
    ),
    PretrainPhaseSpec(
        phase_id="Phase-3",
        name="Action-Grounded HA-CALI LoRA SFT + Pessimistic Latent-GRPO",
        resolution=256,
        num_frames=16,
        patch_size=16,
        tubelet_size=2,
        visible_ratio=0.50,
        global_batch_clips=256,
        steps=8_000,
        rollout_horizon="H=4..8 imagined GRPO groups (G=8, SFT KL beta=0.35)",
        lr_schedule="Frozen/0.1x trunk; predictor + LoRA 1e-4 -> 1e-5",
        moe_overhead_mult=1.15,
    ),
]


def estimate_pretrain_budget(
    spec: LargeScaleJEPASpec,
    phase: PretrainPhaseSpec,
    h100_effective_tflops: float = 415.0,
) -> Dict[str, float]:
    """Estimates training FLOPs and H100 GPU-hours for a JEPA pretraining phase.

    Accounts for:
      - Context Encoder fwd+bwd on `visible_ratio` tokens (~6 * N_enc_act * T_vis)
      - EMA Target Encoder fwd-only on full tokens (~2 * N_enc_act * T_all)
      - Predictor fwd+bwd on full target+context tokens (~6 * N_pred_act * T_all)
    """
    bd = spec.analytical_param_breakdown_b()
    n_enc_act = (bd["active_per_token_b"] - (bd["predictor_total_b"] if spec.num_routed_experts == 0 else 0.33)) * 1e9
    n_enc_act = max(0.2e9, n_enc_act)
    n_pred_act = max(0.15e9, bd["active_per_token_b"] * 1e9 - n_enc_act)

    t_vis = phase.total_visible_tokens_b * 1e9
    t_all = phase.total_patch_tokens_b * 1e9
    flops = 6.0 * n_enc_act * t_vis + 2.0 * n_enc_act * t_all + 6.0 * n_pred_act * t_all
    if spec.num_routed_experts > 0:
        flops *= phase.moe_overhead_mult

    h100_hours = flops / (h100_effective_tflops * 1e12 * 3600.0)
    return {
        "visible_tokens_b": round(phase.total_visible_tokens_b, 2),
        "total_patch_tokens_b": round(phase.total_patch_tokens_b, 2),
        "est_flops_e21": round(flops / 1e21, 3),
        "est_h100_hours": round(h100_hours, 1),
        "days_on_64x_h100": round(h100_hours / (64.0 * 24.0), 2),
    }


def validate_data_curriculum() -> Dict[str, float]:
    """Verifies that all three curriculum phase mixtures sum cleanly to 1.00."""
    sums = {
        "phase1": round(sum(s.phase1_weight for s in PRETRAIN_DATA_SOURCES), 6),
        "phase2": round(sum(s.phase2_weight for s in PRETRAIN_DATA_SOURCES), 6),
        "phase3": round(sum(s.phase3_weight for s in PRETRAIN_DATA_SOURCES), 6),
    }
    for k, v in sums.items():
        if abs(v - 1.0) > 1e-6:
            raise ValueError(f"Data curriculum weights for {k} sum to {v}, expected 1.0")
    return sums


JEPA_INFRA_AND_SCALING_TODOS: List[Dict[str, str]] = [
    {
        "id": "TODO-PRE-1",
        "track": "Pretrain Backbone (Active · Reuse LeT)",
        "title": "Reuse Pretrained LeT-1.4B & LeT-7B Next-Embedding Backbones (Defer From-Scratch 1B Pretrain)",
        "module": "docs/SCALE_1B_PRETRAIN_TODO.md",
        "goal": "Temporarily replace from-scratch 1B video/image pretraining with released LeT-1.4B / LeT-7B checkpoints (built-in DINOv3-L + vMF MixtureHead) to iterate directly on Latent RL & multimodal post-training.",
    },
    {
        "id": "TODO-PRE-2",
        "track": "Pretrain Infra (Deferred · From-Scratch)",
        "title": "[Deferred] 3-Phase Video/Image/Action/GUI Streaming via LatentActionBridge & FlexAttention",
        "module": "latentlab/infra/pretrain_infra.py",
        "goal": "Archived from-scratch track: stream Panda-70M/Ego4D/SSv2/ImageNet-22K + 10% OXE/DROID/GUI shards through FSQ LatentActionBridge with FlexAttention varlen packing.",
    },
    {
        "id": "TODO-RL-1",
        "track": "Latent RL Infra (Active · LeT)",
        "title": "LeT-1.4B -> LeT-7B Continuous Latent-GRPO (Soft-Latent & vMF-Code vs Token-GRPO)",
        "module": "latentlab/infra/rl_infra.py",
        "goal": "Scale the verified LeT-1.4B Latent-GRPO recipe (T=1.35 top-k=32, binary 0/1 GRPO, mode-aligned SFT-KL) to LeT-7B and multimodal image+text reasoning.",
    },
    {
        "id": "TODO-RL-2",
        "track": "Latent RL Infra",
        "title": "Async Real-to-Latent Surprise Replay & Online World-Model Calibration",
        "module": "latentlab/infra/rl_infra.py",
        "goal": "Close the async Dyna loop between real-env rollouts and HallucinationCalibrationBuffer so high-residual contact states continuously repair world-model blind spots.",
    },
    {
        "id": "TODO-MOE-1",
        "track": "MoE-JEPA (Deferred)",
        "title": "3.8B-A1.1B Sparse-MoE Predictor (1 Shared Inertial + 16 Routed Regime Experts)",
        "module": "latentlab/infra/moe_jepa.py",
        "goal": "Scale AuxFreeTopKRouter + Grouped-GEMM Expert Parallelism (EP=8/16) so rigid-body contact, discrete UI jumps, and free-space motion specialize without inflating 512-world MPC latency.",
    },
    {
        "id": "TODO-SCALE-1",
        "track": "Large-Scale 3-Stage",
        "title": "LeT-1.4B/7B Latent RL + HA-CALI Bridge (and Deferred From-Scratch 1.1B/3.8B Track)",
        "module": "docs/SCALE_1B_PRETRAIN_TODO.md",
        "goal": "Complete LET-M2..M4 on reused LeT-1.4B/7B weights first, then revisit from-scratch multi-node video+action pretraining if needed.",
    },
]


def _print_summary() -> None:
    sums = validate_data_curriculum()
    print("=== LatentLab 1B-Scale JEPA Pretraining Blueprint & Data/MoE Budget ===")
    print(f"Data Curriculum Weight Sums Verified: {sums}\n")
    for spec in SCALE_BLUEPRINTS.values():
        bd = spec.analytical_param_breakdown_b()
        print(
            f"[{spec.name}] total={bd['total_trainable_b']:.2f}B | active/tok={bd['active_per_token_b']:.2f}B | "
            f"ema_teacher={bd['ema_teacher_b']:.2f}B | {spec.parallelism_strategy}"
        )
        tot_h = 0.0
        for ph in PRETRAIN_CURRICULUM_1B:
            est = estimate_pretrain_budget(spec, ph)
            tot_h += est["est_h100_hours"]
            print(
                f"  - {ph.phase_id} ({ph.resolution}px x {ph.num_frames}f, {ph.steps:,} steps): "
                f"vis={est['visible_tokens_b']:.1f}B tok | {est['est_flops_e21']:.2f}e21 FLOPs | "
                f"~{est['est_h100_hours']:,.0f} H100h ({est['days_on_64x_h100']:.2f}d @ 64xH100)"
            )
        print(f"  => Total Phase 1-3: ~{tot_h:,.0f} H100h ({tot_h / (64.0 * 24.0):.2f} days on 64x H100)\n")


if __name__ == "__main__":
    _print_summary()
