"""techniques/optical_flow.py - Simple optical flow between last two frames."""
from __future__ import annotations
import numpy as np
from core.file import FileSet
from core.technique import Technique


class SimpleFlow(Technique):
    def __init__(self, in_fs, out_fs, frames_back, params):
        super().__init__(in_fs, out_fs, frames_back, params)
        self._counter: int = 0

    def run(self) -> None:
        fs = self.input_file_sets["frames"]
        out_fs = self.output_file_sets["flow"]

        path = self._next_path(out_fs)

        # Not enough frames yet.
        if len(fs.files) < 2:
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return

        prev_file = fs.files[-2]
        curr_file = fs.files[-1]

        # Wait for both to be ready.
        prev_ok = prev_file.wait() and not prev_file.is_defunct
        curr_ok = curr_file.wait() and not curr_file.is_defunct

        if not prev_ok or not curr_ok:
            out_fs.add(np.array([]), path=path)
            out_fs.files[-1]._mark_failed()
            return

        prev = np.load(prev_file.path)
        curr = np.load(curr_file.path)
        flow = curr - prev
        out_fs.add(flow, path=path)

    def _next_path(self, out_fs: FileSet) -> str:
        import os
        os.makedirs(out_fs.path, exist_ok=True)
        path = f"{out_fs.path}/flow_{self._counter:06d}.npy"
        self._counter += 1
        return path