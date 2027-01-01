import os
import sys
import io
import base64
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image
import cv2
import numpy as np
import yaml
import json

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from src.inference.predictor import CDSSPredictor
from src.data.dataset import FIXED_CLASSES

app = FastAPI(
    title="XAI Chest X-Ray Clinical Decision Support System API",
    description="PhD Research Prototype API for Multi-Label Chest X-Ray Finding Prediction and Class-Specific Grad-CAM Explainability.",
    version="2.0.0"
)

# Enable CORS for Next.js / React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SMOKE_MODEL_WARNING = "TEST MODEL: trained on a handful of images only to check that the software runs. These findings mean nothing. "

# Global Predictor Instance
predictor: Optional[CDSSPredictor] = None

def get_predictor():
    global predictor
    if predictor is None:
        best_ckpt = root_dir / 'checkpoints' / 'best_model.pt'
        smoke_ckpt = root_dir / 'checkpoints' / 'smoke_checkpoint.pt'
        thresh_path = root_dir / 'results' / 'thresholds.json'
        
        ckpt_path = None
        if best_ckpt.exists():
            ckpt_path = str(best_ckpt)
        elif smoke_ckpt.exists():
            ckpt_path = str(smoke_ckpt)
            
        if ckpt_path is None:
            raise RuntimeError("Model checkpoint not available. Training must be completed before clinical prediction can be performed.")
            
        t_path = str(thresh_path) if thresh_path.exists() else None
        predictor = CDSSPredictor(checkpoint_path=ckpt_path, threshold_path=t_path)
        predictor.is_smoke_model = ckpt_path == str(smoke_ckpt)
    return predictor

def ndarray_to_base64(img_np, format_ext=".png"):
    if len(img_np.shape) == 3 and img_np.shape[2] == 3:
        bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    else:
        bgr = img_np
    _, buffer = cv2.imencode(format_ext, bgr)
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/png;base64,{b64_str}"

@app.get("/api/health")
def health_check():
    ckpt_exists = (root_dir / 'checkpoints' / 'best_model.pt').exists() or (root_dir / 'checkpoints' / 'smoke_checkpoint.pt').exists()
    return {
        "status": "healthy",
        "checkpoint_available": ckpt_exists,
        "classes_count": len(FIXED_CLASSES)
    }

@app.get("/api/classes")
def get_classes():
    return {
        "classes": FIXED_CLASSES,
        "count": len(FIXED_CLASSES)
    }

@app.get("/api/model-info")
def get_model_info():
    try:
        pred = get_predictor()
        return {
            "model_name": pred.model_name,
            "experiment_id": pred.config.get("experiment_id", "EXP2_RESNET50_001"),
            "num_classes": pred.num_classes,
            "classes": pred.class_names,
            "thresholds": pred.thresholds,
            "status": "LOADED"
        }
    except Exception as exc:
        return {
            "status": "NOT_LOADED",
            "message": str(exc)
        }

@app.get("/api/metrics")
def get_metrics():
    test_m_path = root_dir / 'results' / 'metrics' / 'test_metrics.json'
    test_c_path = root_dir / 'results' / 'metrics' / 'test_metrics.csv'
    
    summary = {}
    per_class = []
    
    if test_m_path.exists():
        with open(test_m_path, 'r') as f:
            summary = json.load(f)
            
    if test_c_path.exists():
        import pandas as pd
        df = pd.read_csv(test_c_path)
        per_class = df.to_dict(orient="records")
        
    return {
        "summary": summary,
        "per_class": per_class
    }

@app.post("/api/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    try:
        pred_engine = get_predictor()
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        
        results = pred_engine.predict_image(pil_img)
        return results
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/api/explain")
async def explain_endpoint(
    file: UploadFile = File(...),
    target_class: str = Form("Pneumonia"),
    opacity: float = Form(0.5)
):
    try:
        pred_engine = get_predictor()
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        
        explanation = pred_engine.explain_target(pil_img, target_class_name=target_class, opacity=opacity)
        
        heatmap_b64 = ndarray_to_base64(explanation["heatmap_colored"])
        overlay_b64 = ndarray_to_base64(explanation["overlay"])
        
        return {
            "target_class": target_class,
            "probability": explanation["probability"],
            "probability_percentage": explanation["probability_percentage"],
            "threshold": explanation["threshold"],
            "predicted": explanation["predicted"],
            "confidence_category": explanation["confidence_category"],
            "heatmap_url": heatmap_b64,
            "overlay_url": overlay_b64
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/api/predict-and-explain")
async def predict_and_explain_endpoint(
    file: UploadFile = File(...),
    target_class: Optional[str] = Form(None),
    opacity: float = Form(0.5)
):
    try:
        pred_engine = get_predictor()
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # 1. Multi-finding prediction
        pred_res = pred_engine.predict_image(pil_img)
        primary = pred_res["primary_finding"]
        
        # 2. Selected target class for Grad-CAM
        selected_target = target_class if target_class and target_class in FIXED_CLASSES else primary["class"]
        
        # 3. Class-specific Grad-CAM visual explanation
        explanation = pred_engine.explain_target(pil_img, target_class_name=selected_target, opacity=opacity)
        
        heatmap_b64 = ndarray_to_base64(explanation["heatmap_colored"])
        overlay_b64 = ndarray_to_base64(explanation["overlay"])
        
        # 4. Human-readable attribution explanation
        prob_pct = explanation["probability_percentage"]
        interpretation = (
            f"The model assigned a {selected_target} probability of {prob_pct}. "
            f"The highlighted regions in the Grad-CAM visualization represent image areas that contributed "
            f"most strongly to the model's {selected_target} output."
        )
        
        return {
            "model_info": {
                "name": pred_engine.model_name,
                "version": pred_engine.config.get("experiment_id", "EXP2_RESNET50_001")
            },
            "primary_finding": primary,
            "positive_findings": pred_res["positive_findings"],
            "all_predictions": pred_res["all_predictions"],
            "explanation": {
                "method": "Grad-CAM",
                "target_class": selected_target,
                "probability": explanation["probability"],
                "probability_percentage": prob_pct,
                "threshold": explanation["threshold"],
                "predicted": explanation["predicted"],
                "confidence_category": explanation["confidence_category"],
                "heatmap_url": heatmap_b64,
                "overlay_url": overlay_b64
            },
            "human_readable_explanation": interpretation,
            "disclaimer": (SMOKE_MODEL_WARNING if pred_engine.is_smoke_model else "") + "This output is generated by an AI clinical decision-support research prototype and is not a medical diagnosis. A qualified healthcare professional must review the image and clinical context."
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
