import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pipeline import HyperspectralCubeProcessor
from src.model import SpatialSpectralHybridViT

def train_terraspectra():
    os.makedirs("models", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training TerraSpectra 3D-CNN + ViT on device: {device}")

    proc = HyperspectralCubeProcessor(n_components=30)
    cube_path = proc.generate_synthetic_cube(height=128, width=128, bands=224, save_path="mock_hyperspectral.h5")
    raw_cube = proc.load_cube(cube_path)
    gt_labels = proc.load_labels(cube_path)
    reduced_cube = proc.fit_transform_pca(raw_cube)

    # Extract labeled training patches
    X_list, y_list = [], []
    for r, c, patch in proc.extract_patches(reduced_cube, patch_size=9, stride=2):
        X_list.append(np.transpose(patch, (2, 0, 1))[np.newaxis, ...])  # (1, 30, 9, 9)
        y_list.append(int(gt_labels[r, c]))

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)), batch_size=128)

    model = SpatialSpectralHybridViT(reduced_bands=30, patch_size=9, num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    history = {"epoch": [], "train_loss": [], "val_acc": []}

    for epoch in range(1, 13):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * bx.size(0)

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                out = model(bx.to(device))
                preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                targets.extend(by.numpy())

        val_acc = accuracy_score(targets, preds)
        avg_loss = running_loss / len(X_train)
        history["epoch"].append(epoch)
        history["train_loss"].append(round(avg_loss, 4))
        history["val_acc"].append(round(val_acc * 100, 2))
        print(f"Epoch {epoch:02d}/12 | Loss: {avg_loss:.4f} | Validation Accuracy: {val_acc*100:.2f}%")

    # Final evaluation metrics & ViT spectral attention extraction
    precision, recall, f1, _ = precision_recall_fscore_support(targets, preds, average="weighted", zero_division=0)
    cm = confusion_matrix(targets, preds).tolist()

    sample_blight = torch.from_numpy(X_val[y_val == 1][:16]).to(device)
    with torch.no_grad():
        _, attn_w = model.forward_with_attention(sample_blight)
        # CLS token attention across the 6 spectral band groups
        spectral_attention = attn_w[:, 0, 1:].mean(dim=0).cpu().numpy().tolist()

    torch.save(model.state_dict(), "models/terraspectra_hybrid_vit.pth")

    metrics_payload = {
        "validation_accuracy": round(val_acc * 100, 2),
        "weighted_precision": round(precision * 100, 2),
        "weighted_recall": round(recall * 100, 2),
        "weighted_f1": round(f1 * 100, 2),
        "confusion_matrix": cm,
        "class_names": ["Healthy Canopy", "Fungal Blight (Early)", "Nutrient/Water Stress"],
        "spectral_band_attention": spectral_attention,
        "band_group_labels": ["400-700nm (VIS)", "700-1000nm (Red-Edge/NIR)", "1000-1350nm (NIR-2)", "1350-1700nm (SWIR-1)", "1700-2100nm (SWIR-2)", "2100-2500nm (Cellulose)"],
        "history": history,
    }
    with open("models/training_metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\nSaved trained weights -> models/terraspectra_hybrid_vit.pth")
    print(f"Final Validation Accuracy: {metrics_payload['validation_accuracy']}% | F1-Score: {metrics_payload['weighted_f1']}%")

if __name__ == "__main__":
    train_terraspectra()