"""Large-Scale JEPA Training Blueprint & Structured Community TODOs (`latentlab/infra/scale_todo.py`).

Defines concrete, parameter-counted distributed configurations (`1.1B Dense Action-JEPA` and
`3.8B-A1.1B Sparse-MoE Action-JEPA`) alongside structured open engineering TODOs across:
  1. Pretrain Infra (`FSDP2` + Context-Only Jagged Packing + `LatentActionBridge` Video/Action Mix)
  2. Latent RL Infra (`Latent-GRPO` + Epistemic Ensemble Pessimism + Online Surprise Recalibration)
  3. Sparse MoE World Models (`1 Shared + 16 Routed Top-2` Expert-Parallel Dynamics Predictor)
  4. Foundation Scaling & Data Curation (`Ego4D` / `SSv2` + `OXE` / `Droid` + Web/OS Interaction)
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


SCALE_BLUEPRINTS: Dict[str, LargeScaleJEPASpec] = {
    "jepa_1b_dense_3stage": LargeScaleJEPASpec(
        name="Action-JEPA-1.1B-Dense",
        encoder_arch="ViT-g/14 (RoPE-2D + Context-Mask Pruning)",
        encoder_dim=1408,
        encoder_layers=40,
        predictor_dim=1024,
        predictor_layers=12,
        num_routed_experts=0,
        top_k_experts=0,
        approx_total_params_b=1.11,
        approx_active_params_b=1.11,
        parallelism_strategy="PyTorch FSDP2 (Shard-Grad-Op / Full-Shard) + Async CUDA-Stream EMA",
    ),
    "jepa_3b8_a1b1_moe": LargeScaleJEPASpec(
        name="MoE-Action-JEPA-3.8B-A1.1B",
        encoder_arch="ViT-g/14 (Shared Vision Trunk) + Sparse-MoE Dynamics Predictor",
        encoder_dim=1408,
        encoder_layers=40,
        predictor_dim=1024,
        predictor_layers=16,
        num_routed_experts=16,
        top_k_experts=2,
        approx_total_params_b=3.82,
        approx_active_params_b=1.14,
        parallelism_strategy="FSDP2 (Encoder DP) + Expert Parallelism (EP=8/16 Grouped GEMM) + Aux-Free Router Bias",
    ),
}


JEPA_INFRA_AND_SCALING_TODOS: List[Dict[str, str]] = [
    {
        "id": "TODO-PRE-1",
        "track": "Pretrain Infra",
        "title": "FlexAttention Varlen Context-Mask Packing & Async EMA Stream",
        "module": "latentlab/infra/pretrain_infra.py",
        "goal": "Extend SpatioTemporalBlockMasker to variable-length jagged tubelet packing with PyTorch FlexAttention and DistributedIsotropyReducer across multi-node FSDP2.",
    },
    {
        "id": "TODO-PRE-2",
        "track": "Pretrain Infra",
        "title": "95% Unlabeled Video + 5% Embodied Action Streaming via LatentActionBridge",
        "module": "latentlab/infra/pretrain_infra.py",
        "goal": "Stream mixed Ego4D/SSv2 unlabeled video shards and OXE/Droid/Browser trajectories through FSQ LatentActionBridge without wasting predictor FLOPs on unlabeled clips.",
    },
    {
        "id": "TODO-RL-1",
        "track": "Latent RL Infra",
        "title": "Critic-Free Latent-GRPO + Epistemic Disagreement Pessimism at Scale",
        "module": "latentlab/infra/rl_infra.py",
        "goal": "Scale VectorizedLatentImaginationEnv (2,048+ GPU-resident parallel worlds) with PessimisticEnsemblePredictor to eliminate 3-step reward hacking on 3D multi-object contact.",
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
        "track": "MoE-JEPA",
        "title": "3.8B-A1.1B Sparse-MoE Predictor (1 Shared Inertial + 16 Routed Regime Experts)",
        "module": "latentlab/infra/moe_jepa.py",
        "goal": "Scale AuxFreeTopKRouter + Grouped-GEMM Expert Parallelism so rigid-body contact, discrete UI jumps, and free-space motion specialize without inflating 512-world MPC latency.",
    },
    {
        "id": "TODO-SCALE-1",
        "track": "Large-Scale 3-Stage",
        "title": "1.1B Dense / 3.8B MoE Three-Stage Distributed Training (Pretrain -> HA-CALI LoRA -> Latent-GRPO)",
        "module": "examples/05_scale_1b_jepa_3stage_todo.py",
        "goal": "Execute multi-node 3-stage training on open video + manipulation + GUI corpora and test whether Sim-Hard 3D two-cube stacking (currently 2.4%) and 3-stage web tasks break 60%+.",
    },
]
