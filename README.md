---
title: ClaimGuard AI API
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

<div align="center">

<img src="assets/claimguard_logo.svg" alt="ClaimGuard AI logo" width="110" />

# ClaimGuard AI

### Vehicle Damage Forensics & Repair Claim Audit

An AI-assisted prototype that analyzes vehicle damage photographs, extracts repair invoice details, and generates explainable claim-audit findings for human review.

[Repository](https://github.com/radhikash21/ClaimGaurd-AI) · [API documentation](#api-reference) · [Limitations](#limitations)

</div>

---

## Overview

ClaimGuard AI is a decision-support prototype for preliminary vehicle insurance claim screening. It brings together computer-vision-based damage segmentation, invoice text extraction, and rule-based auditing in one workflow.

The system is designed to help a reviewer compare visible vehicle damage with the repair work and amounts listed on an invoice. It highlights information that may need attention; it does **not** determine whether a claim is fraudulent or make an insurance settlement decision.

## Key capabilities

- **Vehicle damage segmentation:** identifies and segments six damage categories in uploaded photographs.
- **Invoice extraction:** extracts text and repair information from PDF invoices, with OCR support for scanned documents.
- **Repair-to-damage checks:** compares invoice descriptions against detected damage using predefined, explainable rules.
- **Financial validation:** checks invoice totals and related arithmetic fields where the required values can be extracted.
- **Review findings:** summarizes matched, unmatched, and manually reviewable items and calculates a rule-based review-priority score.
- **Exportable output:** returns structured analysis data through the API; the interface supports downloading the audit report as JSON.

## How it works

1. **Upload evidence** — provide one or more vehicle damage photographs and a repair invoice PDF.
2. **Analyze photographs** — a trained YOLOv8n-Seg model detects and segments visible damage.
3. **Read the invoice** — PyMuPDF extracts text from digital PDFs; PaddleOCR is available for scanned/image-based PDFs.
4. **Audit the claim** — Python rules compare detected damage categories with invoice repair descriptions and validate available financial totals.
5. **Review the report** — the application presents the analysis, findings, and review-priority score for human assessment.

## Supported damage categories

The model is trained to recognize these six CarDD categories:

| Class | Description |
|---|---|
| Dent | Visible dent or deformation |
| Scratch | Surface scratch |
| Crack | Crack damage |
| Glass shatter | Broken or shattered vehicle glass |
| Lamp broken | Broken vehicle lamp |
| Tire flat | Flat tire |

## Model and evaluation

- **Model:** YOLOv8n-Seg (Ultralytics)
- **Task:** instance segmentation
- **Dataset:** CarDD (Car Damage Detection)
- **Training environment:** Google Colab with an NVIDIA Tesla T4 GPU
- **Training duration:** 50 epochs
- **Input image size:** 640
- **Default confidence threshold:** 0.25 (configurable in the interface/API)
- **Model file:** `models/cardd_yolov8n_seg_final.pt` (approximately 6.7 MB)

Reported test-set metrics at confidence 0.25:

| Metric | Result |
|---|---:|
| Pixel accuracy | 92.77% |
| Precision | 82.51% |
| Recall | 90.71% |
| F1 score | 86.42% |

**Metric note:** pixel accuracy measures pixel-level agreement for the evaluated segmentation masks. Precision, recall, and F1 summarize detection performance under the project's evaluation setup. These results are from the CarDD test evaluation and should not be interpreted as guaranteed performance on every real-world vehicle, camera, or lighting condition.

## Technology stack

| Layer | Technologies |
|---|---|
| User interface | Streamlit |
| API | FastAPI, Uvicorn |
| Damage analysis | Python, PyTorch, Ultralytics YOLOv8n-Seg |
| Invoice processing | PyMuPDF, PaddleOCR |
| Image handling | Pillow, NumPy |
| Audit logic | Python rule-based matching and validation |
| Packaging | Docker |

## Repository structure

```text
ClaimGaurd-AI/
├── app.py                         # Streamlit application
├── backend/
│   └── main.py                    # FastAPI endpoints
├── utils/
│   ├── damage_detection.py        # Model loading and image inference
│   ├── invoice_processing.py      # PDF/OCR invoice extraction
│   └── claim_audit.py             # Rule-based claim audit
├── models/
│   └── cardd_yolov8n_seg_final.pt # Trained segmentation model
├── assets/
│   ├── claimguard_logo.svg
│   └── claimguard_hero.svg
├── tests/
│   ├── test_claim_audit.py
│   └── test_invoice_processing.py
├── requirements.txt               # Streamlit dependencies
├── backend-requirements.txt       # API and model dependencies
├── Dockerfile                     # Container configuration for the API
└── README.md
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/radhikash21/ClaimGaurd-AI.git
cd ClaimGaurd-AI
```

Use Python 3.10 or 3.11 for the environment. The backend dependencies include PyTorch/Ultralytics and PaddleOCR/PaddlePaddle, so installation can take some time and requires a compatible environment.

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Install the backend and frontend requirements:

```bash
python -m pip install --upgrade pip
pip install -r backend-requirements.txt
pip install -r requirements.txt
```

If PaddlePaddle installation fails, install a PaddlePaddle build compatible with your operating system and Python version by following the official PaddlePaddle installation guide.

### 4. Start the API

Open a terminal in the repository root:

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

The API health endpoint should respond at:

```text
http://127.0.0.1:8000/health
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### 5. Start the Streamlit interface

Open a second terminal, activate the same virtual environment, and run:

```bash
streamlit run app.py
```

By default, the interface connects to the API at `http://127.0.0.1:8000`.

To use a different API address, set the `CLAIMGUARD_API_URL` environment variable before starting Streamlit. For Streamlit Community Cloud, add an `API_URL` value in the app's Secrets settings, pointing to a publicly reachable backend URL:

```toml
API_URL = "https://your-public-api-host"
```

The backend must be running and reachable from the Streamlit deployment. A temporary tunnel URL may change when the tunnel is restarted.

## Run with Docker

The included Dockerfile packages the **FastAPI backend** and exposes port 7860:

```bash
docker build -t claimguard-ai-api .
docker run --rm -p 7860:7860 claimguard-ai-api
```

Check the service at `http://localhost:7860/health` and open the API docs at `http://localhost:7860/docs`.

The Streamlit interface is started separately using the local instructions above.

## API reference

Base URL for local development: `http://127.0.0.1:8000`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check API availability |
| POST | `/upload-claim` | Validate and receive claim files |
| POST | `/analyze-claim` | Analyze damage images and a repair invoice |

### Analyze a claim

Send a multipart form request to `/analyze-claim` with:

| Field | Type | Required | Details |
|---|---|---|---|
| `images` | File(s) | Yes | One or more JPEG, PNG, or WebP vehicle photographs |
| `invoice` | PDF file | Yes | Repair invoice PDF |
| `confidence` | Number | No | YOLO confidence threshold from 0.10 to 0.90; defaults to 0.25 |

Example using cURL:

```bash
curl -X POST "http://127.0.0.1:8000/analyze-claim" \
  -F "images=@vehicle_damage.jpg" \
  -F "invoice=@repair_invoice.pdf" \
  -F "confidence=0.25"
```

A successful response includes image-level detections and annotated images, extracted invoice details and repair items, financial validation, and the generated audit report.

## Testing

The repository includes automated tests for the claim-audit and invoice-processing modules:

```bash
python -m pytest tests -q
```

The tests cover the implemented rule-based audit and invoice-processing logic. They are not a substitute for large-scale evaluation on real insurance claims or production load and security testing.

## Limitations

- The model is trained and evaluated on CarDD; performance may vary on real-world images that differ in vehicle type, camera angle, resolution, weather, or lighting.
- The audit uses predefined repair-description mappings. Unusual wording, missing invoice details, and repairs outside the configured rules may require manual review.
- OCR and PDF extraction can make mistakes, especially with low-quality scans, unusual layouts, or handwritten content.
- A detected damage category does not establish when the damage occurred, what caused it, or whether it is related to the submitted claim.
- The review-priority score is a rule-based indicator for prioritizing human review. It is **not** a fraud probability, fraud verdict, or insurance approval/rejection.
- This is a prototype decision-support system, not a production insurance adjudication platform.

## Future improvements

- Expand training and evaluation across additional diverse vehicle-damage datasets.
- Improve part-level localization and repair-description matching.
- Add broader invoice-layout support and confidence indicators for extracted fields.
- Evaluate optimized inference formats on target deployment hardware.
- Add secure claim storage, user roles, audit trails, monitoring, and production-grade deployment controls.

## Acknowledgements

- **CarDD** dataset for vehicle damage detection and segmentation research.
- **Ultralytics** for the YOLO implementation.
- **PyMuPDF** and **PaddleOCR** for invoice text extraction and OCR.
- **FastAPI** and **Streamlit** for the API and user interface frameworks.

---

<div align="center">

**ClaimGuard AI — supporting faster, more explainable preliminary claim review.**

</div>
