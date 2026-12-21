"""LatentLab: Open Empirical Testbed & Parallel Infra Probing Why JEPA & What JEPA."""

__version__ = "1.7.0"

from latentlab.adapters.actions import Domain, UnifiedActionAdapter
from latentlab.models.predictor import LatentLabConfig, LatentLabWorldModel
from latentlab.planner.mppi import LatentMPPIPlanner

__all__ = [
    "__version__",
    "Domain",
    "UnifiedActionAdapter",
    "LatentLabConfig",
    "LatentLabWorldModel",
    "LatentMPPIPlanner",
]
