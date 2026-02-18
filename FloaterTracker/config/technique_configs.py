"""typedefs/technique_configs.py - TypedDict config definitions per technique."""
from __future__ import annotations
from typing import TypedDict


class InputFileConfig(TypedDict, total=False):
    id: str
    frames_back: int  # defaults to 1


class OutputFileConfig(TypedDict, total=False):
    id: str
    path: str  # if omitted, output is temp


class BaseTechniqueConfig(TypedDict, total=False):
    name: str
    inputs: dict[str, InputFileConfig]
    outputs: dict[str, OutputFileConfig]
    config_input_id: str  # optional, polls this FileSet each run() to override params