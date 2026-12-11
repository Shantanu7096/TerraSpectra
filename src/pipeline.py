import numpy as np
import h5py
from sklearn.decomposition import PCA
from typing import Tuple, Generator, Dict

class HyperspectralCubeProcessor:
    def __init__(self, n_components: int = 30):
        """
        Processes 224-band hyperspectral cubes (Height, Width, Bands: 400nm - 2500nm).
        Computes narrowband vegetation indices and performs PCA compression.
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.is_fitted = False
        self.wavelengths = np.linspace(400, 2500, 224)

    def _band_idx(self, nm: float) -> int:
        return int(np.argmin(np.abs(self.wavelengths - nm)))

    def compute_vegetation_indices(self, cube: np.ndarray) -> Dict[str, np.ndarray]:
        """Computes narrowband hyperspectral indices for pre-symptomatic stress."""
        b_red = cube[:, :, self._band_idx(670)]
        b_re = cube[:, :, self._band_idx(720)]     # Red-Edge
        b_nir = cube[:, :, self._band_idx(850)]    # Near-Infrared
        b_531 = cube[:, :, self._band_idx(531)]    # Xanthophyll pigment band
        b_570 = cube[:, :, self._band_idx(570)]

        eps = 1e-6
        ndvi = (b_nir - b_red) / (b_nir + b_red + eps)
        ndre = (b_nir - b_re) / (b_nir + b_re + eps)
        pri = (b_531 - b_570) / (b_531 + b_570 + eps)
        return {"NDVI": ndvi, "NDRE": ndre, "PRI": pri}

    def generate_synthetic_cube(
        self, height: int = 128, width: int = 128, bands: int = 224,
        save_path: str = "mock_hyperspectral.h5", seed: int = 42
    ) -> str:
        """
        Generates a realistic 224-band field cube with:
        - Class 0: Healthy Canopy
        - Class 1: Pre-Symptomatic Fungal Blight (NIR & Red-Edge drop)
        - Class 2: Early Nutrient/Water Stress (SWIR & 531nm shift)
        """
        np.random.seed(seed)
        wl = np.linspace(400, 2500, bands)
        # Healthy vegetation curve: chlorophyll peak at 550nm, red absorption at 670nm, strong NIR plateau
        healthy_curve = (
            0.08 * np.exp(-((wl - 550) / 45) ** 2)
            + 0.62 * np.exp(-((wl - 880) / 260) ** 2)
            + 0.08
        )

        cube = np.zeros((height, width, bands), dtype=np.float32)
        labels = np.zeros((height, width), dtype=np.int64)

        for b in range(bands):
            cube[:, :, b] = healthy_curve[b] + np.random.normal(0, 0.015, (height, width))

        # Zone 1: Pre-symptomatic Fungal Blight outbreak (elliptical infection front)
        y, x = np.ogrid[:height, :width]
        blight_mask = ((y - int(height * 0.45)) ** 2) / (18 ** 2) + ((x - int(width * 0.42)) ** 2) / (22 ** 2) <= 1.0
        cube[blight_mask, 32:95] *= 0.70  # Red-edge & NIR cellular breakdown
        labels[blight_mask] = 1

        # Zone 2: Secondary Early Watch / Moisture Stress pocket
        stress_mask = ((y - int(height * 0.72)) ** 2) / (12 ** 2) + ((x - int(width * 0.68)) ** 2) / (14 ** 2) <= 1.0
        cube[stress_mask, 40:80] *= 0.84
        cube[stress_mask, 110:160] *= 0.78
        labels[stress_mask] = 2

        with h5py.File(save_path, "w") as f:
            f.create_dataset("radiance", data=cube)
            f.create_dataset("ground_truth", data=labels)
            f.attrs["bands"] = bands
            f.attrs["height"] = height
            f.attrs["width"] = width

        return save_path

    def load_cube(self, file_path: str) -> np.ndarray:
        with h5py.File(file_path, "r") as f:
            return np.array(f["radiance"], dtype=np.float32)

    def load_labels(self, file_path: str) -> np.ndarray:
        with h5py.File(file_path, "r") as f:
            if "ground_truth" in f:
                return np.array(f["ground_truth"], dtype=np.int64)
        return None

    def fit_transform_pca(self, cube: np.ndarray) -> np.ndarray:
        h, w, b = cube.shape
        flat = cube.reshape(-1, b)
        reduced = self.pca.fit_transform(flat)
        self.is_fitted = True
        return reduced.reshape(h, w, self.n_components)

    @staticmethod
    def extract_patches(
        cube: np.ndarray, patch_size: int = 9, stride: int = 4
    ) -> Generator[Tuple[int, int, np.ndarray], None, None]:
        h, w, c = cube.shape
        pad = patch_size // 2
        padded = np.pad(cube, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

        for r in range(0, h, stride):
            for col in range(0, w, stride):
                patch = padded[r:r + patch_size, col:col + patch_size, :]
                yield r, col, patch