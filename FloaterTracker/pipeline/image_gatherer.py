"""image_gatherer.py - Builds an SLO input FileSet from a folder, ordered by date."""
from __future__ import annotations
import os
from core.file import File, FileSet


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}


class ImageGatherer:
    """
    Scans a folder for image files and builds a FileSet ordered by file modification date.
    Files are treated as already on disk - no write is performed.
    """

    def __init__(self, folder: str) -> None:
        self.folder: str = folder

    def build_file_set(self) -> FileSet:
        """Scan folder, sort by date, return a persistent FileSet."""
        paths = [
            os.path.join(self.folder, f)
            for f in os.listdir(self.folder)
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
        ]

        if not paths:
            raise RuntimeError(f"ImageGatherer: no images found in {self.folder!r}")

        paths.sort(key=lambda p: os.path.getmtime(p))

        fs = FileSet(is_temp=False)
        for path in paths:
            file = File(path)
            file._mark_ready()  # already on disk
            fs.files.append(file)

        return fs