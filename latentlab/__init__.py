"""LatentLab: Reproducible JEPA-for-Control Science Bench & Millisecond Latent Search Engine."""

__version__ = "0.7.0"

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
