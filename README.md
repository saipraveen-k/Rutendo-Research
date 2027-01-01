# Explainable AI Clinical Decision Support System

Research prototype for multi-label chest X-ray classification using ResNet50 and
Grad-CAM. It is intended for research and evaluation only, not for diagnosis or
treatment decisions.

## Dataset

The NIH ChestX-ray14 images are not included in this repository. Obtain them
directly from the dataset provider and follow its terms. Extract the PNG files
into an `images/` directory at the repository root, preserving their filenames.
The curated metadata, the patient-level splits and the trained model are not
included either. You need these two files:

| File | Columns |
|---|---|
| `experiment2_dataset/Experiment2_metadata_112010.csv` | `Image Index`, `Finding Labels` (separated by `|`), `Patient ID` |
| `01_Splits/Experiment2_image_level_split.csv` | `Image Index`, `Split` (`train`, `validation` or `test`) |

`scripts/verify_training_setup.py` expects exactly the split sizes of this
experiment: 88,892 / 11,704 / 11,414 images.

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

`train.py` saves the best model as `checkpoints/best_model.pt` and its decision
thresholds as `results/thresholds.json`. Evaluation and the API use both. Until
they exist, the API falls back to the smoke-test model and says so in every
answer.

Start the API with `uvicorn backend.main:app --host 0.0.0.0 --port 8000`.
Serve the frontend in `frontend/` using a static web server; configure its API
URL for the host where the backend is running.

Run `pip install pytest httpx` and `pytest` to try the whole workflow on made-up
images. It needs none of the files above.

See [EXECUTION_GUIDE.md](EXECUTION_GUIDE.md) for the full workflow and
[EXPLANATION_README.md](EXPLANATION_README.md) for methodology details.
