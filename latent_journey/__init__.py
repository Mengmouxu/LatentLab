"""Latent Journey: Fixed-budget, fair multi-paradigm probes charting how future action-conditioned JEPA should be built."""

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
]
