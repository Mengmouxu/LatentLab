"""NanoLatent: Minimal, High-Throughput Parallel JEPA Dynamics Solver & Planner.

Inspired by Andrej Karpathy's nano-repos (`nanoGPT`, `llm.c`, `nanochat`):
  - Diffusion renders pixels; LLMs reason in words; JEPA solves dynamics in parallel.
  - `BatchedFleetJEPAPlanner` steps 512+ concurrent worlds (`196,608` imagined transitions/tick)
    with per-world LLM-compiled safety shields in a single compiled BF16 GPU pass.
"""

from latentlab import __version__
from latentlab.models.fleet_parallel import (
    BatchedFleetJEPAPlanner,
    DiT1BDiffusionConfig,
    DiT1BDiffusionModel,
    train_fleet_imagined_rl,
)
from latentlab.models.foundational_laws import (
    DualStreamEncoder,
    DualStreamJEPAConfig,
    DualStreamSpatialKeypointJEPA,
)
from latentlab.models.jepa_ecosystem import (
    CUDAGraphSpatialCEMPlanner,
    CollapseGuard,
    CollapseGuardReport,
    DINOWMWorldModel,
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    MinimalOpenJEPA,
    OpenJevConstraintJudge,
)
from latentlab.models.unified_baselines import (
    BASELINE_REGISTRY,
    PROBE_REGISTRY,
    build_baseline,
    build_probe,
    list_baselines,
    list_probes,
)

__project_name__ = "NanoLatent"

__all__ = [
    "__project_name__",
    "__version__",
    "BatchedFleetJEPAPlanner",
    "CUDAGraphSpatialCEMPlanner",
    "DiT1BDiffusionConfig",
    "DiT1BDiffusionModel",
    "train_fleet_imagined_rl",
    "DualStreamEncoder",
    "DualStreamJEPAConfig",
    "DualStreamSpatialKeypointJEPA",
    "CollapseGuard",
    "CollapseGuardReport",
    "DINOWMWorldModel",
    "HazardAwareHJEPA",
    "HazardAwareHJEPAConfig",
    "MinimalOpenJEPA",
    "OpenJevConstraintJudge",
    "BASELINE_REGISTRY",
    "PROBE_REGISTRY",
    "build_baseline",
    "build_probe",
    "list_baselines",
    "list_probes",
]
