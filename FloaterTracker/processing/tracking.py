"""tracking.py - Tracker: synchronously processes a frame."""
from __future__ import annotations
from core.technique import Technique


class Tracker:
    def __init__(self, techniques: list[Technique]) -> None:
        self.techniques: list[Technique] = techniques

    def run(self) -> None:
        for technique in self.techniques:
            technique.run()

    def __repr__(self) -> str:
        return f"Tracker(techniques={len(self.techniques)})"