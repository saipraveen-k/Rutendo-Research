# Explainable AI Clinical Decision Support System

Research prototype for multi-label chest X-ray classification using ResNet50 and
Grad-CAM. It is intended for research and evaluation only, not for diagnosis or
treatment decisions.

## Dataset

The NIH ChestX-ray14 images are not included in this repository. Obtain them
directly from the dataset provider and follow its terms. Extract the PNG files
into an `images/` directory at the repository root, preserving their filenames.
The curated metadata and patient-level splits used by this experiment are
included.

The smoke-test checkpoint is stored with Git LFS. Install Git LFS before
cloning, then run `git lfs pull` if the checkpoint was not downloaded
automatically.

## Setup

Use Python 3.9 or 3.10. Install a PyTorch build suitable for your CPU/CUDA
platform first, then install the other dependencies:

```shell
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` in PowerShell, or
`source .venv/bin/activate` on Linux/macOS), then:

```shell
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r requirements.txt
```

## Run

After placing the NIH images under `images/`:

```shell
python scripts/build_manifest_and_weights.py
python scripts/verify_training_setup.py
python scripts/smoke_test.py
python scripts/train.py
python scripts/evaluate.py
```

Start the API with `uvicorn backend.main:app --host 0.0.0.0 --port 8000`.
Serve the frontend in `frontend/` using a static web server; configure its API
URL for the host where the backend is running.

See [EXECUTION_GUIDE.md](EXECUTION_GUIDE.md) for the full workflow and
[EXPLANATION_README.md](EXPLANATION_README.md) for methodology details.
