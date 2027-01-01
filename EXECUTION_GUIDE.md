# Execution Guide: Explainable AI Clinical Decision Support System (XAI-CDSS)
## PhD Research Prototype (Experiment 2: ResNet50 Multi-Label Chest X-Ray Pipeline)

---

## Executive Overview

This execution guide provides end-to-end, step-by-step instructions for preparing, verifying, training, evaluating, serving, and interacting with the **Explainable AI Clinical Decision Support System (XAI-CDSS)** prototype. 

The system trains a **ResNet50 backbone** on the **NIH ChestX-ray14 dataset** across **14 target radiological findings**, performs validation-based optimal decision thresholding ($\tau_c^*$), generates class-specific **Grad-CAM visual attribution heatmaps**, and exposes a real-time **FastAPI backend** paired with an interactive **medical CDSS web interface**.

---

## Table of Contents

1. [System & Hardware Requirements](#1-system--hardware-requirements)
2. [Environment Setup & Installation](#2-environment-setup--installation)
3. [Repository Directory Structure](#3-repository-directory-structure)
4. [Phase 1: Data Integrity & Verification Audit](#phase-1-data-integrity--verification-audit)
5. [Phase 2: Pre-Training Verification & Weight Generation](#phase-2-pre-training-verification--weight-generation)
6. [Phase 3: Model Training](#phase-3-model-training)
7. [Phase 4: Model Evaluation & Threshold Calibration](#phase-4-model-evaluation--threshold-calibration)
8. [Phase 5: Standalone Inference & Grad-CAM Verification](#phase-5-standalone-inference--grad-cam-verification)
9. [Phase 6: Backend API Deployment](#phase-6-backend-api-deployment)
10. [Phase 7: Frontend Web Dashboard Execution](#phase-7-frontend-web-dashboard-execution)
11. [Troubleshooting & FAQs](#troubleshooting--faqs)
12. [Clinical Safety Disclaimer](#clinical-safety-disclaimer)

---

## 1. System & Hardware Requirements

### Minimum Hardware
* **CPU**: 4-Core Processor (Intel Core i5 / AMD Ryzen 5 or equivalent)
* **System RAM**: 16 GB RAM
* **Storage**: 50 GB free disk space (excluding raw NIH ChestX-ray14 PNG images)
* **GPU**: NVIDIA GPU with CUDA support (Minimum 6 GB VRAM recommended; e.g., RTX 3060/4060)
  * *Note: CPU fallback is fully supported for testing and backend serving.*

### Recommended Hardware (Full Training)
* **CPU**: 8+ Physical Cores
* **System RAM**: 32 GB RAM
* **Storage**: 100+ GB High-Speed NVMe SSD
* **GPU**: NVIDIA GPU with 12+ GB VRAM (e.g., RTX 3090 / RTX 4090 / A100)

### Software Prerequisites
* **Operating System**: Windows 10/11, Ubuntu 20.04+, or macOS (Apple Silicon Supported)
* **Python**: `3.9` or `3.10`
* **CUDA Toolkit**: `11.8` or `12.1` (if running with GPU acceleration)
* **Web Browser**: Chrome, Edge, Safari, or Firefox (modern ES6 support)

---

## 2. Environment Setup & Installation

### Step 2.1: Clone / Open Project Location
Navigate to the cloned repository directory:
```bash
cd <repository-directory>
```

### Step 2.2: Create and Activate Virtual Environment
Using `venv` or `conda`:

**Option A: Standard Python `venv` (Windows PowerShell)**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Option B: Standard Python `venv` (Linux / macOS)**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 2.3: Install Dependencies
Install PyTorch with CUDA acceleration (adjust CUDA version to match your driver):
```bash
# PyTorch with CUDA 11.8 support
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
```

Install core dependencies for data handling, deep learning, server API, and computer vision:
```bash
pip install fastapi uvicorn pydantic pillow opencv-python pyyaml pandas numpy scikit-learn matplotlib seaborn psutil requests
```

---

## 3. Repository Directory Structure

```
<repository-directory>\
├── 01_Splits/                       # Patient-level leakage-free split CSV files
│   └── Experiment2_image_level_split.csv
├── backend/                         # FastAPI application
│   └── main.py                      # REST API endpoints & CORS handler
├── checkpoints/                     # Model weights storage
│   ├── best_model.pt                # Validation-optimized best checkpoint
│   └── smoke_checkpoint.pt          # Debug / testing checkpoint
├── configs/                         # Model & hyperparameter configurations
│   └── experiment2.yaml
├── data/                            # Raw data splits & references
├── experiment2_dataset/             # Consolidated metadata
│   └── Experiment2_metadata_112010.csv
├── frontend/                        # Web user interface
│   ├── app.js                       # Client-side JavaScript API integration
│   ├── index.html                   # Medical CDSS Dashboard HTML
│   └── styles.css                   # Custom UI styling
├── images/                          # NIH ChestX-ray14 PNG images
├── results/                         # Evaluation artifacts & thresholds
│   ├── class_weights.json           # Train-only positive class weights
│   ├── thresholds.json              # Optimal F1 thresholds per class
│   └── metrics/                     # Test set performance metrics
├── scripts/                         # Pipeline execution scripts
│   ├── build_manifest_and_weights.py # Pre-compute split manifests & class weights
│   ├── verify_training_setup.py     # Pre-flight check before training
│   ├── smoke_test.py                # Pipeline end-to-end sanity test
│   ├── train.py                     # Full model training loop
│   ├── evaluate.py                  # Evaluation on the test set
│   ├── test_inference.py            # Standalone image inference test
│   └── test_api_client.py           # Backend API integration client
├── src/                             # Core Python source package
│   ├── data/                        # PyTorch dataset & image transforms
│   ├── models/                      # ResNet50 architecture definition
│   ├── explainability/              # Grad-CAM heatmap generator
│   ├── evaluation/                  # Metrics calculation routines
│   └── inference/                   # Inference predictor wrapper
├── fast_audit.py                    # Rapid image corruption & metadata auditor
├── strict_audit.py                  # Exhaustive SHA-256 image auditor
└── EXPLANATION_README.md            # Technical methodology documentation
```

---

## 4. Phase 1: Data Integrity & Verification Audit

Before initiating training, run the dataset auditor to verify zero corrupt files and confirm physical file availability.

### Execute Fast Audit
```bash
python fast_audit.py
```
**Expected Output Highlights:**
* Total images audited: `112,010`
* Missing / Corrupt files: `0`
* Patient split verification: Train (`88,892`), Validation (`11,704`), Test (`11,414`)

---

## 5. Phase 2: Pre-Training Verification & Weight Generation

### Step 5.1: Build Manifest & Train-Only Class Weights
Calculate positive class imbalance weights $\mathbf{w}_c$ strictly from the training set ($N_{train} = 88,892$) to avoid target leakage:
```bash
python scripts/build_manifest_and_weights.py
```
This updates `results/class_weights.json`.

### Step 5.2: Verify Setup & Hardware Readiness
Run the pre-flight verification test:
```bash
python scripts/verify_training_setup.py
```
**Expected Validation Checks:**
* [OK] Class weights verified (14 classes).
* [OK] Data loader split lengths verified (Train: 88,892, Val: 11,704, Test: 11,414).
* [OK] ResNet50 backbone outputs 14 logits.
* [OK] Grad-CAM targets `layer4` convolutional output.
* Hardware inspection summary (CUDA availability, system RAM, VRAM).

---

## 6. Phase 3: Model Training

### Step 6.1: Pipeline Sanity Check (Smoke Test)
Execute a fast 1-epoch mini-batch sanity check to verify memory consumption and gradient flow:
```bash
python scripts/smoke_test.py
```
This generates `checkpoints/smoke_checkpoint.pt`.

### Step 6.2: Full Training Run
Initiate full model training using hyperparameters defined in `configs/experiment2.yaml`:
```bash
python scripts/train.py
```
* **Loss Function**: `BCEWithLogitsLoss` with class weights $\mathbf{w}_c$.
* **Optimizer**: AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $1\times 10^{-4}$).
* **Learning Rate**: $1\times 10^{-4}$ with `ReduceLROnPlateau` scheduler.
* **Checkpoint Saved**: `checkpoints/best_model.pt` (triggered on best mean Validation AUC-ROC).
* **Thresholds Saved**: `results/thresholds.json` — per-class decision thresholds maximizing the F1 score on the validation set.

---

## 7. Phase 4: Model Evaluation & Threshold Calibration

### Execute Model Evaluation
Evaluate the trained model on the Test set, using the thresholds $\tau_c^*$ that training saved:
```bash
python scripts/evaluate.py
```

### Outputs Generated:
1. `results/metrics/test_metrics.json` — Averaged Test AUC-ROC, AUPRC, F1, Precision, and Recall.
2. `results/metrics/test_metrics.csv` — The same per class, with the confusion matrix counts.
3. `results/error_analysis/` — Every prediction with its error type, and Grad-CAM images of the worst errors.

---

## 8. Phase 5: Standalone Inference & Grad-CAM Verification

Test model inference and class-specific visual explainability on a local test image directly via CLI:
```bash
python scripts/test_inference.py
```

**Workflow Verified:**
1. Loads `checkpoints/best_model.pt` (or `smoke_checkpoint.pt`).
2. Applies `results/thresholds.json`.
3. Performs single-pass inference on `images/00000001_000.png`.
4. Computes Grad-CAM heatmap w.r.t target class (e.g., `Cardiomegaly` or `Pneumonia`).
5. Saves visual output overlays to `results/standalone_inference_output.png`.

---

## 9. Phase 6: Backend API Deployment

The REST API serves the model inference and Grad-CAM generation pipeline using FastAPI.

### Step 9.1: Launch API Server
Start the Uvicorn ASGI web server:
```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```
Server running at: `http://localhost:8000`  
Swagger API Docs available at: `http://localhost:8000/docs`

### Step 9.2: Test API Server via Client Script
In a separate terminal, test the endpoints:
```bash
python scripts/test_api_client.py
```

### Key API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health status check, GPU info, and loaded checkpoint details |
| `POST` | `/api/predict` | Upload Chest X-Ray image $\rightarrow$ returns 14 finding probabilities |
| `POST` | `/api/predict-and-explain` | Upload image + target finding $\rightarrow$ returns probabilities, thresholds, and Base64 Grad-CAM heatmap & overlay |

---

## 10. Phase 7: Frontend Web Dashboard Execution

The CDSS frontend is a lightweight, responsive medical dashboard designed for clinical decision support.

### Step 10.1: Serve Frontend
You can launch the frontend using any static web server:

**Option A: Node `serve` (Recommended)**
```bash
npx serve frontend -p 3000
```

**Option B: Python HTTP Server**
```bash
python -m http.server 3000 --directory frontend
```

**Option C: Direct Browser Launch**
Open `frontend/index.html` directly in Google Chrome or Microsoft Edge.

### Step 10.2: Interface Walkthrough
1. **Upload X-Ray Image**: Drag and drop a PNG chest X-ray image into the dropzone (or select from `images/`).
2. **Select Target Finding**: Select a specific target disease (e.g., `Pneumonia`, `Effusion`, `Cardiomegaly`) from the dropdown.
3. **Execute Analysis**: Click **"Analyze Image & Generate Explanation"**.
4. **Review Results**:
   * **Multi-Label Findings**: Review predicted positive findings against validation-optimized thresholds.
   * **Grad-CAM Visualization**: View raw heatmap and transparent image overlay highlighting anatomical region of focus.
   * **Interactive Controls**: Adjust heatmap opacity using the live range slider.
   * **Attribution Interpretation**: Read human-understandable clinical attribution explanation.

---

## 11. Troubleshooting & FAQs

### Q1: `RuntimeError: Model checkpoint not available`
* **Cause**: Backend started before running training or smoke test.
* **Fix**: Run `python scripts/smoke_test.py` to generate a temporary checkpoint or `python scripts/train.py` for full model weights.

### Q2: CUDA Out of Memory (OOM) Error during Training
* **Cause**: GPU VRAM limit exceeded.
* **Fix**: Open `configs/experiment2.yaml` and decrease `training.batch_size` (e.g., from `32` to `16` or `8`).

### Q3: Frontend fails to connect to backend (`Failed to fetch`)
* **Cause**: FastAPI backend is not running on port 8000 or CORS is blocked.
* **Fix**: Ensure `uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000` is active. CORS is pre-configured for `*` in `backend/main.py`.

---

## 12. Clinical Safety Disclaimer

> [!IMPORTANT]
> **RESEARCH PROTOTYPE ONLY**: This Explainable AI Clinical Decision Support System (XAI-CDSS) is developed as part of a PhD research study for clinical validation and academic evaluation. **It is not an autonomous diagnostic system and is NOT approved for independent medical diagnosis or clinical treatment.** All outputs, probability scores, and visual heatmaps MUST be reviewed by a certified healthcare professional.
