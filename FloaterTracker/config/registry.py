"""typedefs/registry.py - Manual registry mapping technique names to their class."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Type

from core.technique import Technique

from techniques.normalize import Normalize
from techniques.flow import Flow
from techniques.dinov3_pca import DinoV3PCA
from techniques.temporal_bg_sub import TemporalBgSub
from techniques.simpleflow import SimpleFlow
from techniques.image_stablize import SLOStabilize
from techniques.dinov3 import DINOv3Extract
from techniques.percentile_normalize import PercentileNormalize
from techniques.spatiotemporal_bilateral import SpatiotemporalBilateral
from techniques.ema_stdmap import DinoEmaStdmap
from techniques.floater_log_tracker import FloaterLogTracker
from techniques.frangi import FrangiVesselRemoval


@dataclass
class RegistryEntry:
    cls: Type[Technique]


# Add entries here as concrete techniques are implemented:
# from techniques.normalize import Normalize
# REGISTRY: dict[str, RegistryEntry] = {
#     "normalize": RegistryEntry(cls=Normalize),
# }

REGISTRY: dict[str, RegistryEntry] = {
    "normalize": RegistryEntry(cls=Normalize),
    "flow": RegistryEntry(cls=Flow),
    "dinov3_pca": RegistryEntry(cls=DinoV3PCA),
    "temp_bg": RegistryEntry(cls=TemporalBgSub),
    "simple_flow": RegistryEntry(cls=SimpleFlow),
    "percentile_normalize": RegistryEntry(cls=PercentileNormalize),
    "STB": RegistryEntry(cls=SpatiotemporalBilateral),
    "dinov3": RegistryEntry(cls=DINOv3Extract),
    "image_stabilize": RegistryEntry(cls=SLOStabilize),
    "ema_stdmap": RegistryEntry(cls=DinoEmaStdmap),
    "floater_log_tracker": RegistryEntry(cls=FloaterLogTracker),
    "frangi": RegistryEntry(cls=FrangiVesselRemoval)
}