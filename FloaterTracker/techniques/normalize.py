"""techniques/normalize.py - Simple min/max normalization."""
from __future__ import annotations
from core.file import FileSet
from core.technique import Technique
import numpy as np
import os
import cv2
from sklearn.cluster import MiniBatchKMeans

class Normalize(Technique):
    def __init__(self, input_file_sets, output_file_sets, frames_back, params):
        super().__init__(input_file_sets, output_file_sets, frames_back, params)
        self.min: float = float(params["min"])
        self.max: float = float(params["max"])
        self._counter: int = 0

    def run(self) -> None:
        fs = self.input_file_sets["frames"]
        if not fs.files:
            return

        file = fs.files[-1]
        out_fs = self.output_file_sets["normalized"]

        if not file.wait() or file.is_defunct:
            out_fs.add(np.array([]).tobytes())
            out_fs.files[-1].is_defunct = True
            return

        data = cv2.imread(file.path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        data = cv2.GaussianBlur(data, (5,5), sigmaX=1.0, sigmaY=1.0)
        normalized = (data - data.min()) / (data.max() - data.min() + 1e-8)
        normalized = normalized * (self.max - self.min) + self.min
        pixels = normalized.reshape(-1, 1)

        # Fit KMeans with 8 clusters
        kmeans = MiniBatchKMeans(n_clusters=8, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)

        # Replace each pixel by its cluster center
        quantized = kmeans.cluster_centers_[labels].reshape(data.shape)

        os.makedirs(out_fs.path, exist_ok=True)
        filename = os.path.join(out_fs.path, f"{self._counter:04d}.npy")
        self._counter += 1
        out_fs.add(quantized, path=filename)