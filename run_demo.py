import os
from src.pipeline import HyperspectralCubeProcessor
from src.model import SpatialSpectralHybridViT
import torch

def verify_pipeline():
    print("1. Generating synthetic 224-band hyperspectral cube...")
    proc = HyperspectralCubeProcessor(n_components=30)
    cube_path = proc.generate_synthetic_cube(height=64, width=64, bands=224, save_path="mock_hyperspectral.h5")
    print(f"   Created: {cube_path}")

    print("2. Loading cube and running PCA dimensionality reduction...")
    cube = proc.load_cube(cube_path)
    reduced = proc.fit_transform_pca(cube)
    print(f"   Reduced shape from {cube.shape} -> {reduced.shape}")

    print("3. Validating 3D-CNN + ViT forward pass...")
    model = SpatialSpectralHybridViT(reduced_bands=30, patch_size=9, num_classes=2)
    
    