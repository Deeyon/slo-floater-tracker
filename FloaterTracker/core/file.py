"""file.py — File and FileSet data structures."""
from __future__ import annotations
import math
import os
import threading
import tempfile
import uuid
import numpy as np
import cv2


class File:
    """
    Represents a single image file on disk.
    Call wait() before reading to ensure the async write has completed.
    """
    def __init__(self, path: str) -> None:
        self.path: str = path
        self.is_defunct: bool = False
        self._ready = threading.Event()

    def wait(self, timeout: float | None = None) -> bool:
        self._ready.wait(timeout)
        return not self.is_defunct

    def _mark_ready(self) -> None:
        self._ready.set()

    def _mark_failed(self) -> None:
        self.is_defunct = True
        self._ready.set()
        self.delete()

    def delete(self) -> None:
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass

    def __repr__(self) -> str:
        return f"File(path={self.path!r}, is_defunct={self.is_defunct})"


class FileSet:
    """
    A bounded, optionally temporary collection of File objects.
    Writes are dispatched asynchronously on a background thread.

    Temp FileSets (is_temp=True):
        - path is auto-generated per file using a shared temp dir
        - add(data) — no path needed
        - evicted and deleted files are removed from disk

    Persistent FileSets (is_temp=False):
        - add(data, path) — caller provides explicit path
    """

    def __init__(self, depth: float = math.inf, is_temp: bool = False, path: str | None = None, format: str | None = None):
        self.files: list[File] = []
        self.depth: float = depth
        self.is_temp: bool = is_temp
        if not self.is_temp:
            self.depth = math.inf
        self._lock = threading.Lock()
        self._temp_dir: str | None = tempfile.mkdtemp() if is_temp else None
        self.path = path
        self.format: str | None = format

    def add(self, data, path: str | None = None) -> None:
        """
        Enqueue an async write and track the resulting File.
        - Temp FileSets: path is auto-generated, do not pass path.
        - Persistent FileSets: path must be provided.
        """
        if self.is_temp:
            resolved_path = os.path.join(self._temp_dir, f"{uuid.uuid4().hex}.npy")
        else:
            if path is None:
                raise ValueError("Persistent FileSet requires an explicit path.")
            resolved_path = path

        file = File(resolved_path)

        with self._lock:
            self.files.append(file)
            while len(self.files) > self.depth:
                evicted = self.files.pop(0)
                if self.is_temp:
                    evicted.delete()

        thread = threading.Thread(target=self._write, args=(file, data), daemon=True)
        thread.start()

    def _write(self, file: File, data) -> None:
        try:
            np.save(file.path, data)
            if file.is_defunct:
                file.delete()
            else:
                file._mark_ready()
        except Exception:
            file._mark_failed()

    def delete(self) -> None:
        with self._lock:
            for f in self.files:
                if not f.is_defunct and f.path.endswith(".npy"):
                    if self.format and self.path:
                        arr = np.load(f.path)
                        out_path = f.path.replace(".npy", f".{self.format}")
                        cv2.imwrite(out_path, arr.astype(np.uint8))
                    f.delete()
                elif f.is_defunct:
                    f.delete()
            self.files.clear()
        if self._temp_dir and os.path.isdir(self._temp_dir):
            try:
                os.rmdir(self._temp_dir)
            except OSError:
                pass

    def __len__(self) -> int:
        return len(self.files)

    def __repr__(self) -> str:
        return (
            f"FileSet(depth={self.depth}, "
            f"is_temp={self.is_temp}, "
            f"n_files={len(self.files)})"
        )