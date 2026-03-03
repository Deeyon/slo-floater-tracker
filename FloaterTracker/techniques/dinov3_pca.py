"""techniques/dinov3_pca.py - Simple DinoV3 PCA feature extraction."""
from __future__ import annotations
import cv2
import numpy as np
import timm
import torch
import os
from sklearn.decomposition import PCA

from core.technique import Technique


class DinoV3PCA(Technique):
    """
    Extract DinoV3 features and reduce with PCA.
    """
    
    def __init__(self, input_file_sets, output_file_sets, frames_back, params):
        super().__init__(input_file_sets, output_file_sets, frames_back, params)
        self.n_components = int(params.get("n_components", 64))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self._dinov3 = timm.create_model(
            "vit_small_patch16_dinov3.lvd1689m",
            pretrained=True,
            num_classes=0,
        ).to(self.device)
        self._dinov3.eval()
        print(f"DINOv3 loaded on {self.device}")
        self._pca = PCA(n_components=self.n_components, whiten=True)
        self._counter = 0
    
    def run(self) -> None:
        """Extract DinoV3 features and apply PCA."""
        fs = self.input_file_sets["frames"]
        if not fs.files:
            return
        
        file = fs.files[-1]
        out_fs = self.output_file_sets["features"]
        
        # Wait for input
        if not file.wait() or file.is_defunct:
            out_fs.add(np.array([]))
            out_fs.files[-1].is_defunct = True
            return
        
        img = np.load(file.path)
        tensor = torch.tensor(np.stack([img] * 3, axis=0)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self._dinov3.forward_features(tensor).cpu().numpy()
        # fit on the very first run
        if not hasattr(self._pca, "components_"):
            self._pca.fit(features.reshape(-1, features.shape[-1]))
        features_pca = self._pca.transform(features.reshape(-1, features.shape[-1]))
        
        # Save
        os.makedirs(out_fs.path, exist_ok=True)
        feat_path = os.path.join(out_fs.path, f"features_{self._counter:04d}.npy")
        self._counter += 1
        
        np.save(feat_path, features_pca)
        out_fs.add(features_pca, path=feat_path)
