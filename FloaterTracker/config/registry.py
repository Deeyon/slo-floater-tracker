"""typedefs/registry.py - Manual registry mapping technique names to their class."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Type

from core.technique import Technique

from techniques.normalize import Normalize
from techniques.flow import Flow
from techniques.dinov3_pca import DinoV3PCA
from techniques.temporal_bg_sub import TemporalBgSub
from techniques.alignment import Alignment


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
    "alignment": RegistryEntry(cls=Alignment),
}