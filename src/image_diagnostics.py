import cv2
import numpy as np
from typing import Dict, Any

def generate_sample_leaf(disease_type: str = "Fungal Blight") -> np.ndarray:
    """Generates a realistic RGB leaf image with simulated fungal lesions for live demos."""
    img = np.full((360, 480, 3), (235, 240, 238), dtype=np.uint8)  # Clean lab background
    center = (240, 180)
    # Draw green leaf ellipse
    cv2.ellipse(img, center, (165, 105), -12, 0, 360, (42, 138, 56), -1)
    # Draw central midrib & veins
    cv2.line(img, (85, 212), (395, 148), (68, 165, 78), 4)
    for offset in [-80, -40, 0, 40, 80]:
        cx = 240 + offset
        cv2.line(img, (cx, 180), (cx + 28, 125), (60, 155, 70), 2)
        cv2.line(img, (cx, 180), (cx + 20, 235), (60, 155, 70), 2)

    rng = np.random.default_rng(42)
    if disease_type == "Fungal Blight":
        # Brown necrotic spots with yellow halos
        spots = [(185, 165, 26), (255, 200, 32), (305, 150, 20), (210, 215, 18), (150, 195, 14)]
        for (x, y, r) in spots:
            cv2.circle(img, (x, y), r + 7, (195, 180, 62), -1)  # Yellow chlorotic halo
            cv2.circle(img, (x, y), r, (105, 62, 34), -1)       # Brown necrotic lesion
    elif disease_type == "Chlorosis (Nutrient Stress)":
        # Yellowing patches along edges
        cv2.ellipse(img, (190, 135), (75, 42), -10, 0, 360, (198, 192, 65), -1)
        cv2.ellipse(img, (295, 210), (65, 35), 15, 0, 360, (188, 180, 58), -1)

    # Add subtle natural sensor grain
    noise = rng.normal(0, 4, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def analyze_leaf_image(rgb_image: np.ndarray) -> Dict[str, Any]:
    """
    Runs a multi-stage computer vision pipeline on a leaf photo:
    1. HSV segmentation to isolate the leaf canopy from the background
    2. Color-space thresholding to isolate yellow chlorosis & brown necrotic lesions
    3. Morphological cleanup to remove noise
    4. Contour & edge analysis for lesion counting and severity grading
    """
    img = cv2.resize(rgb_image, (480, 360))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # 1. Isolate entire leaf region (green + yellow + brown hues)
    leaf_mask = cv2.inRange(hsv, np.array([8, 45, 35]), np.array([92, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel)

    # 2. Isolate diseased / stressed pixels inside the leaf
    # Yellow chlorosis + brown fungal necrosis (Hue 5-36)
    necrosis_mask = cv2.inRange(hsv, np.array([5, 55, 30]), np.array([34, 255, 230]))
    lesion_mask = cv2.bitwise_and(necrosis_mask, leaf_mask)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # 3. Healthy green pixels
    healthy_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(lesion_mask))

    # 4. Quantify areas
    leaf_pixels = max(int(np.count_nonzero(leaf_mask)), 1)
    lesion_pixels = int(np.count_nonzero(lesion_mask))
    healthy_pixels = int(np.count_nonzero(healthy_mask))

    affected_pct = round((lesion_pixels / leaf_pixels) * 100.0, 2)
    healthy_pct = round((healthy_pixels / leaf_pixels) * 100.0, 2)

    # 5. Count distinct lesion spots via contours
    contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    significant_contours = [c for c in contours if cv2.contourArea(c) > 35]
    lesion_count = len(significant_contours)

    # 6. Build annotated overlay & edge map
    annotated = img.copy()
    cv2.drawContours(annotated, significant_contours, -1, (255, 45, 45), 2)

    # False-color segmentation mask (Green = healthy, Red = diseased)
    seg_visual = np.zeros_like(img)
    seg_visual[healthy_mask > 0] = (16, 185, 129)   # Emerald green
    seg_visual[lesion_mask > 0] = (239, 68, 68)     # Alert red

    # Canny edge & texture map (highlights lesion boundaries)
    edges = cv2.Canny(gray, 55, 150)

    # 7. Severity grading & agronomic diagnosis
    if affected_pct >= 20.0:
        severity = "Severe Infection"
        diagnosis = "Advanced Fungal Blight / Necrosis"
        action = "Immediate targeted fungicide application within 24–48 hours; isolate surrounding block."
    elif affected_pct >= 5.0:
        severity = "Moderate Stress"
        diagnosis = "Early Fungal Blight / Chlorotic Haloing"
        action = "Apply preventative copper or bio-fungicide mist across flagged GPS polygon."
    elif affected_pct >= 1.5:
        severity = "Mild Watch"
        diagnosis = "Minor Chlorosis / Nutrient Deficiency"
        action = "Re-scan in 5 days; verify soil nitrogen and moisture balance."
    else:
        severity = "Healthy Canopy"
        diagnosis = "No Significant Disease Lesions Detected"
        action = "Continue standard monitoring schedule. No chemical spray required."

    return {
        "original": img,
        "annotated": annotated,
        "segmentation": seg_visual,
        "edges": edges,
        "affected_pct": affected_pct,
        "healthy_pct": healthy_pct,
        "lesion_count": lesion_count,
        "severity": severity,
        "diagnosis": diagnosis,
        "action": action,
    }
