"""Runs the whole workflow on made-up noise images: does a trained model reach the evaluation and the API?"""
import csv
import io
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis", "Infiltration",
          "Mass", "No Finding", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"]


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as file:
        csv.writer(file).writerows(rows)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    copy = tmp_path_factory.mktemp("project")
    for name in ("backend", "configs", "scripts", "src"):
        shutil.copytree(ROOT / name, copy / name)
    config = copy / "configs" / "experiment2.yaml"
    text = config.read_text().replace("pretrained: true", "pretrained: false").replace("epochs: 10", "epochs: 1").replace("batch_size: 32", "batch_size: 14")
    config.write_text(text)

    (copy / "images").mkdir()
    noise = np.random.default_rng(1)
    records, split = [["Image Index", "Finding Labels", "Patient ID"]], [["Image Index", "Split"]]
    for i in range(84):
        name = f"{i:08d}_000.png"
        Image.fromarray(noise.integers(0, 255, (64, 64), dtype=np.uint8)).save(copy / "images" / name)
        records.append([name, "|".join(sorted({LABELS[i % 14], LABELS[(i * 5 + 3) % 14]})), i])
        split.append([name, ("train", "validation", "test")[i // 28]])
    write_csv(copy / "experiment2_dataset" / "Experiment2_metadata_112010.csv", records)
    write_csv(copy / "01_Splits" / "Experiment2_image_level_split.csv", split)
    return copy


def run(project, script):
    result = subprocess.run([sys.executable, f"scripts/{script}"], cwd=project, capture_output=True, text=True,
                            encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"})
    assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-3000:]


def ask(project, monkeypatch):
    import backend.main as api
    monkeypatch.setattr(api, "root_dir", project)
    monkeypatch.setattr(api, "predictor", None)
    image = (project / "images" / "00000000_000.png").read_bytes()
    reply = TestClient(api.app).post("/api/predict-and-explain", files={"file": ("x.png", io.BytesIO(image), "image/png")})
    assert reply.status_code == 200, reply.text
    return reply.json()


def test_workflow(project, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    run(project, "build_manifest_and_weights.py")

    run(project, "smoke_test.py")
    assert ask(project, monkeypatch)["disclaimer"].startswith("TEST MODEL")

    run(project, "train.py")
    thresholds = json.loads((project / "results" / "thresholds.json").read_text())
    run(project, "evaluate.py")
    assert (project / "results" / "metrics" / "test_metrics.json").exists()

    answer = ask(project, monkeypatch)
    assert not answer["disclaimer"].startswith("TEST MODEL")
    assert {p["class"]: p["threshold"] for p in answer["all_predictions"]} == thresholds
    assert answer["explanation"]["overlay_url"].startswith("data:image/png;base64,")
