from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import SpatialSpectralHybridViT
from src.pipeline import HyperspectralCubeProcessor

app = FastAPI(title="TerraSpectra Geospatial Inference & Tiling API", version="2.0.0")

processor = HyperspectralCubeProcessor(n_components=30)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SpatialSpectralHybridViT(reduced_bands=30, patch_size=9, num_classes=3).to(device)
WEIGHTS_PATH = "models/terraspectra_hybrid_vit.pth"
if os.path.exists(WEIGHTS_PATH):
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
model.eval()

class PredictionRequest(BaseModel):
    file_path: str
    stride: int = 4
    patch_size: int = 9
    base_lat: float = 16.7050
    base_lon: float = 74.2433

@app.get("/health")
def health_check():
    return {
        "status": "active",
        "device": str(device),
        "weights_loaded": os.path.exists(WEIGHTS_PATH)
    }

@app.post("/predict_raster")
def predict_raster(request: PredictionRequest):
    if not os.path.exists(request.file_path):
        raise HTTPException(status_code=404, detail="Raster file not found")

    if os.path.exists(WEIGHTS_PATH):
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
        model.eval()

    raw_cube = processor.load_cube(request.file_path)
    indices = processor.compute_vegetation_indices(raw_cube)
    reduced_cube = processor.fit_transform_pca(raw_cube)

    h, w, _ = reduced_cube.shape
    blight_map = np.zeros((h, w), dtype=np.float32)
    stress_map = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    patches, coords = [], []
    for r, c, patch in processor.extract_patches(reduced_cube, patch_size=request.patch_size, stride=request.stride):
        tensor_patch = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).float()
        patches.append(tensor_patch)
        coords.append((r, c))

    if patches:
        batch = torch.stack(patches).to(device)
        with torch.no_grad():
            outputs = model(batch)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()  # (N, 3)

        half = request.patch_size // 2
        for (r, c), prob in zip(coords, probs):
            r0, r1 = max(0, r - half), min(h, r + half + 1)
            c0, c1 = max(0, c - half), min(w, c + half + 1)
            blight_map[r0:r1, c0:c1] += prob[1]
            stress_map[r0:r1, c0:c1] += prob[2]
            counts[r0:r1, c0:c1] += 1.0

    counts[counts == 0] = 1.0
    blight_norm = blight_map / counts
    stress_norm = stress_map / counts
    combined_risk = np.clip(blight_norm + 0.6 * stress_norm, 0.0, 1.0)

    # Extract mean spectral curves for healthy vs flagged pixels
    healthy_mask = combined_risk < 0.35
    blight_mask = blight_norm >= 0.45
    healthy_spectrum = raw_cube[healthy_mask].mean(axis=0).tolist() if np.any(healthy_mask) else raw_cube.mean(axis=(0, 1)).tolist()
    blight_spectrum = raw_cube[blight_mask].mean(axis=0).tolist() if np.any(blight_mask) else healthy_spectrum

    # Build GeoJSON FeatureCollection for precision sprayer export
    features = []
    cell_lat, cell_lon = 0.00018, 0.00018
    for i in range(0, h, 4):
        for j in range(0, w, 4):
            risk_val = float(combined_risk[i, j])
            if risk_val >= 0.45:
                lat0 = request.base_lat + (i - h / 2) * cell_lat
                lon0 = request.base_lon + (j - w / 2) * cell_lon
                features.append({
                    "type": "Feature",
                    "properties": {
                        "zone_type": "Pre-Symptomatic Blight" if blight_norm[i, j] >= 0.45 else "Chlorophyll Watch",
                        "risk_score": round(risk_val, 3),
                        "recommended_dosage_L_per_acre": 1.8 if blight_norm[i, j] >= 0.45 else 0.9
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [lon0, lat0],
                            [lon0 + cell_lon * 3.8, lat0],
                            [lon0 + cell_lon * 3.8, lat0 + cell_lat * 3.8],
                            [lon0, lat0 + cell_lat * 3.8],
                            [lon0, lat0]
                        ]]
                    }
                })

    total_acres = round((h * w) * 0.02, 2)
    affected_acres = round(int(np.sum(combined_risk > 0.45)) * 0.02, 2)

    return {
        "status": "success",
        "total_acres_monitored": total_acres,
        "predicted_affected_acres": affected_acres,
        "risk_percentage": round((affected_acres / total_acres) * 100, 2),
        "risk_grid": combined_risk.tolist(),
        "blight_grid": blight_norm.tolist(),
        "stress_grid": stress_norm.tolist(),
        "indices_summary": {
            "mean_ndvi": round(float(np.mean(indices["NDVI"])), 3),
            "mean_ndre": round(float(np.mean(indices["NDRE"])), 3),
            "mean_pri": round(float(np.mean(indices["PRI"])), 4),
        },
        "healthy_spectrum": healthy_spectrum,
        "blight_spectrum": blight_spectrum,
        "geojson_prescription": {"type": "FeatureCollection", "features": features}
    }