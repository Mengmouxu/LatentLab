"""LatentDive: Reproducible JEPA-for-Control Science Bench & Millisecond Latent Search Engine."""

__version__ = "0.3.0"

from latentdive.adapters.actions import Domain, UnifiedActionAdapter
from latentdive.models.predictor import LatentDiveConfig, LatentDiveWorldModel
from latentdive.planner.mppi import LatentMPPIPlanner

__all__ = [
    "__version__",
    "Domain",
    "UnifiedActionAdapter",
    "LatentDiveConfig",
    "LatentDiveWorldModel",
    "LatentMPPIPlanner",
]
