"""Latent Journey: Fixed-budget, fair multi-paradigm probes answering WHY JEPA and WHAT JEPA."""

from latentlab import (
    Domain,
    LatentLabConfig,
    LatentLabWorldModel,
    LatentMPPIPlanner,
    UnifiedActionAdapter,
    __version__,
)
from latentlab.models.jepa_ecosystem import (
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
    BaselineSpec,
    ProbeSpec,
    build_baseline,
    build_probe,
    list_baselines,
    list_probes,
)

__project_name__ = "Latent Journey"

__all__ = [
    "__project_name__",
    "__version__",
    "Domain",
    "UnifiedActionAdapter",
    "LatentLabConfig",
    "LatentLabWorldModel",
    "LatentMPPIPlanner",
    "CollapseGuard",
    "CollapseGuardReport",
    "MinimalOpenJEPA",
    "DINOWMWorldModel",
    "OpenJevConstraintJudge",
    "HazardAwareHJEPAConfig",
    "HazardAwareHJEPA",
    "BaselineSpec",
    "ProbeSpec",
    "BASELINE_REGISTRY",
    "PROBE_REGISTRY",
    "list_baselines",
    "list_probes",
    "build_baseline",
    "build_probe",
]
