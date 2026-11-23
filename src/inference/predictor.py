import os
import json
import torch
import numpy as np
from PIL import Image
import cv2

from src.models.factory import create_model
from src.data.transforms import get_transforms
from src.data.dataset import FIXED_CLASSES
from src.explainability.gradcam import GradCAM

class CDSSPredictor:
    """
    Inference & Decision Support Predictor loading the actual trained PyTorch checkpoint.
    Evaluates 14 multi-label findings, applies validation-driven thresholds,
    formats primary/secondary model-supported findings, and generates class-specific Grad-CAM heatmaps.
    """
    def __init__(self, checkpoint_path, threshold_path=None, device=None):
        self.device = device if device else (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}. Training must be completed before clinical prediction can be performed.")
            
        print(f"Loading trained model checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Validate checkpoint metadata
        self.config = checkpoint.get('config', {})
        self.class_names = checkpoint.get('class_names', FIXED_CLASSES)
        self.num_classes = len(self.class_names)
        self.model_name = checkpoint.get('model_name', 'resnet50')
        
        # Instantiate model
        self.model = create_model(name=self.model_name, num_classes=self.num_classes, pretrained=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Preprocessing transform
        image_size = self.config.get('image', {}).get('size', 224)
        self.transform = get_transforms(image_size=image_size, is_training=False)
        
        # Grad-CAM explainer
        target_layer = self.config.get('xai', {}).get('target_layer', 'layer4')
        self.gradcam = GradCAM(self.model, target_layer_name=target_layer)
        
        # Load thresholds
        self.thresholds = {cls: 0.5 for cls in self.class_names}
        if threshold_path and os.path.exists(threshold_path):
            with open(threshold_path, 'r') as f:
                loaded_t = json.load(f)
                for k, v in loaded_t.items():
                    if k in self.thresholds:
                        self.thresholds[k] = float(v)
            print(f"Loaded validation-optimized thresholds from {threshold_path}.")
            
    def categorize_confidence(self, prob):
        """
        Categorizes probability score into clear Model Support categories.
        0.00 - 0.39: Low model support
        0.40 - 0.69: Intermediate model support
        0.70 - 1.00: High model support
        """
        if prob >= 0.70:
            return "High model support"
        elif prob >= 0.40:
            return "Intermediate model support"
        else:
            return "Low model support"

    def predict_image(self, pil_image):
        """
        Runs deterministic inference on PIL Image.
        Returns detailed predictions dictionary for all 14 findings.
        """
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.sigmoid(logits)[0].cpu().numpy()
            
        predictions = []
        for i, cls_name in enumerate(self.class_names):
            prob = float(probs[i])
            thresh = float(self.thresholds.get(cls_name, 0.5))
            is_predicted = prob >= thresh
            
            predictions.append({
                "class": cls_name,
                "probability": round(prob, 4),
                "probability_percentage": f"{prob*100:.1f}%",
                "threshold": round(thresh, 4),
                "predicted": bool(is_predicted),
                "confidence_category": self.categorize_confidence(prob)
            })
            
        # Sort by probability descending
        predictions_sorted = sorted(predictions, key=lambda x: x["probability"], reverse=True)
        
        # Identify positive findings
        positive_findings = [p for p in predictions_sorted if p["predicted"]]
        
        if positive_findings:
            primary_finding = positive_findings[0]
        else:
            primary_finding = predictions_sorted[0]
            
        return {
            "model_id": self.config.get("experiment_id", "EXP2_RESNET50_001"),
            "primary_finding": primary_finding,
            "positive_findings": positive_findings,
            "all_predictions": predictions_sorted
        }

    def explain_target(self, pil_image, target_class_name, opacity=0.5):
        """
        Generates class-specific Grad-CAM visual explanation for target_class_name.
        """
        if target_class_name not in self.class_names:
            raise ValueError(f"Unknown target class '{target_class_name}'. Must be one of {self.class_names}.")
            
        target_idx = self.class_names.index(target_class_name)
        
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        
        # Prepare original image as RGB numpy array
        orig_rgb = np.array(pil_image.convert("RGB"))
        
        explanation = self.gradcam.explain_image(
            input_tensor=tensor,
            target_class_idx=target_idx,
            orig_image_np=orig_rgb,
            opacity=opacity
        )
        
        thresh = float(self.thresholds.get(target_class_name, 0.5))
        prob = float(explanation["probability"])
        is_predicted = prob >= thresh
        
        return {
            "target_class": target_class_name,
            "probability": round(prob, 4),
            "probability_percentage": f"{prob*100:.1f}%",
            "threshold": round(thresh, 4),
            "predicted": bool(is_predicted),
            "confidence_category": self.categorize_confidence(prob),
            "heatmap_raw": explanation["heatmap_raw"],
            "heatmap_colored": explanation["heatmap_colored"],
            "overlay": explanation["overlay"]
        }
