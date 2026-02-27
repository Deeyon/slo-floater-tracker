"""technique.py - Abstract Technique base class."""
from __future__ import annotations
from abc import ABC, abstractmethod
from core.file import FileSet


class Technique(ABC):
    """
    Abstract base for all processing techniques (PCA, DINOv3, etc.).
    Concrete subclasses must implement run().

    input_file_sets and output_file_sets are dicts keyed by semantic name,
    defined per technique (e.g. "frames", "background", "features", "mask").

    config_file_set is an optional FileSet polled each run() to override
    technique parameters in real time from a previous technique's output.
    """
    
    def __init__(
        self,
        input_file_sets: dict[str, FileSet],
        output_file_sets: dict[str, FileSet],
        frames_back: dict[str, int],
        params: dict | None = None,
        config_file_set: FileSet | None = None,
    ) -> None:
        self.input_file_sets = input_file_sets
        self.output_file_sets = output_file_sets
        self.frames_back = frames_back
        self.config_file_set = config_file_set
        self.params = params or {}

    @abstractmethod
    def run(self) -> None: ...