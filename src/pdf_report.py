from fpdf import FPDF
from datetime import datetime
from typing import Dict, Any, Optional


def generate_pdf_report(
    sector: str,
    total_acres: float,
    blight_acres: float,
    affected_acres: float,
    risk_pct: float,
    indices: Dict[str, Any],
    chemical_saved: float,
    yield_protected: float,
    cv_summary: Optional[Dict[str, Any]] = None,
) -> bytes:
    pdf = FPDF()
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(15, 46, 32)
    pdf.rect(0, 0, 210, 30, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(12, 8)
    pdf.cell(0, 7, "TerraSpectra Field Inspection & Agronomy Report", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(12)
    pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Sector: {sector}", ln=True)

    # Section 1: Satellite Hyperspectral Summary
    pdf.set_y(38)
    pdf.set_text_color(20, 30, 45)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Satellite Hyperspectral Scan Summary (224 Bands)", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Surveyed Area: {total_acres} acres", ln=True)
    pdf.cell(0, 6, f"Fungal Blight Alert Zone: {blight_acres} acres", ln=True)
    pdf.cell(0, 6, f"Total At-Risk Area (Blight + Watch): {affected_acres} acres ({risk_pct}%)", ln=True)
    pdf.cell(
        0, 6,
        f"Vegetation Indices -> NDVI: {indices.get('mean_ndvi')} | "
        f"NDRE: {indices.get('mean_ndre')} | PRI: {indices.get('mean_pri')}",
        ln=True,
    )

    # Section 2: ROI & Spray Prescription
    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Variable-Rate Prescription & Economic Impact", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Direct Chemical & Labor Savings: INR {chemical_saved:,.0f} ({round(100 - risk_pct, 1)}% reduction)", ln=True)
    pdf.cell(0, 6, f"Estimated Protected Harvest Value (85% prevention): INR {yield_protected:,.0f}", ln=True)
    pdf.cell(0, 6, "Recommended Action: Apply preventative copper/bio-fungicide mist to flagged polygons within 72h.", ln=True)

    # Section 3: Ground-Truth Leaf CV Analysis (if run)
    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Ground-Truth Leaf Image Diagnostics (OpenCV)", ln=True)
    pdf.set_font("Helvetica", "", 10)
    if cv_summary:
        pdf.cell(0, 6, f"Affected Leaf Area: {cv_summary['affected_pct']}%  |  Lesions Detected: {cv_summary['lesion_count']}", ln=True)
        pdf.cell(0, 6, f"Severity Grade: {cv_summary['severity']}", ln=True)
        pdf.cell(0, 6, f"Diagnosis: {cv_summary['diagnosis']}", ln=True)
    else:
        pdf.cell(0, 6, "Run a leaf scan in Tab 5 (Leaf Image Diagnostics) to attach ground-truth photo metrics.", ln=True)

    # Footer
    pdf.set_y(-18)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(110, 110, 110)
    pdf.cell(0, 6, "TerraSpectra Precision Agronomy Platform  |  3D-CNN + Vision Transformer + OpenCV Diagnostics", align="C")

    return bytes(pdf.output())
