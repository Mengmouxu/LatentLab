"""LatentLab — Why JEPA, What JEPA: an open, reproducible benchmark & toolbox for JEPA."""

__project_name__ = "LatentLab"
__version__ = "1.7.0"

from latentlab.adapters.actions import Domain, UnifiedActionAdapter
from latentlab.models.fleet_parallel import (
    BatchedFleetJEPAPlanner,
    DiT1BDiffusionConfig,
    DiT1BDiffusionModel,
    train_fleet_imagined_rl,
)
from latentlab.models.foundational_laws import (
    CounterfactualResidualPlanner,
    DualStreamEncoder,
    DualStreamJEPAConfig,
    DualStreamSpatialKeypointJEPA,
    ObjectSlotJEPA,
    ObjectSlotJEPAConfig,
    SelfSupervisedCausalMetric,
    compute_do_interventional_loss,
    measure_variance_hijacking,
    plan_cem_placebo_and_trust,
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
from latentlab.models.predictor import LatentLabConfig, LatentLabWorldModel
from latentlab.models.unified_baselines import (
    BASELINE_REGISTRY,
    PROBE_REGISTRY,
    BaselineSpec,
    ProbeSpec,
    build_baseline,
    build_probe,
    list_baselines,
    list_probes,
)
from latentlab.planner.mppi import LatentMPPIPlanner

__all__ = [
    "__project_name__",
    "__version__",
    "Domain",
    "UnifiedActionAdapter",
    "LatentLabConfig",
    "LatentLabWorldModel",
    "LatentMPPIPlanner",
    "BatchedFleetJEPAPlanner",
    "DiT1BDiffusionConfig",
    "DiT1BDiffusionModel",
    "train_fleet_imagined_rl",
    "CUDAGraphSpatialCEMPlanner",
    "CollapseGuard",
    "CollapseGuardReport",
    "MinimalOpenJEPA",
    "DINOWMWorldModel",
    "OpenJevConstraintJudge",
    "HazardAwareHJEPAConfig",
    "HazardAwareHJEPA",
    "DualStreamEncoder",
    "DualStreamJEPAConfig",
    "DualStreamSpatialKeypointJEPA",
    "ObjectSlotJEPAConfig",
    "ObjectSlotJEPA",
    "SelfSupervisedCausalMetric",
    "CounterfactualResidualPlanner",
    "plan_cem_placebo_and_trust",
    "compute_do_interventional_loss",
    "measure_variance_hijacking",
    "BaselineSpec",
    "ProbeSpec",
    "BASELINE_REGISTRY",
    "PROBE_REGISTRY",
    "list_baselines",
    "list_probes",
    "build_baseline",
    "build_probe",
]
