"""typedefs/registry.py - Manual registry mapping technique names to their class."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Type

from core.technique import Technique

from techniques.normalize import Normalize
from techniques.simpleflow import SimpleFlow
from techniques.temporal_bg_sub import TemporalBgSub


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
    "simple_flow": RegistryEntry(cls=SimpleFlow),
    "temporal_bg_sub": RegistryEntry(cls=TemporalBgSub),
}