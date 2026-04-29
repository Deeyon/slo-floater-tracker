"""segmentation.py - Segmentation: asynchronously processes a frame."""
from __future__ import annotations
import threading
from core.technique import Technique


class Segmentation:
    """
    Runs segmentation techniques on a background thread.

    Because segmentation is expensive (e.g. DINOv3), it runs asynchronously
    so it does not block the main pipeline loop. The pipeline checks ready
    each frame and skips segmentation if it is still running or if not enough
    frames have passed since the last run.

    min_frames guards against the case where tracking is slow enough that
    segmentation could technically run every frame, producing results that
    appear valid but are computed on near-identical inputs with no meaningful
    temporal separation.

    Attributes:
        techniques: Techniques to run in sequence each segmentation pass.
        min_frames: Minimum number of frames that must pass between runs.
        ready: True if segmentation is not running and min_frames is satisfied.
    """
     
    def __init__(self, techniques: list[Technique], min_frames: int = 1, sync: bool = False) -> None:
        self.techniques: list[Technique] = techniques
        self.min_frames: int = min_frames
        self.sync: bool = sync
        self._running: bool = False
        self._frames_since_last: int = 0

    @property
    def ready(self) -> bool:
        return not self._running and self._frames_since_last >= self.min_frames

    def tick(self) -> None:
        """Called by the pipeline every frame."""
        self._frames_since_last += 1

    def run(self) -> None:
        self._running = True
        self._frames_since_last = 0
        def _worker() -> None:
            for technique in self.techniques:
                technique.run()
            self._running = False
        
        if self.sync:
            # Synchronous: run blocking in main thread
            _worker()
        else:
            # Asynchronous: run in background thread
            thread = threading.Thread(target=_worker, daemon=True)
            thread.start()