import os
import json
import numpy as np
import pandas as pd
import torch
import cv2
from PIL import Image

def perform_error_analysis(predictor, test_loader, class_names, output_dir, max_examples_per_type=5):
    """
    Performs comprehensive error analysis on test dataset.
    Categorizes predictions into TP, FP, TN, FN per class.
    Generates class-specific Grad-CAM explanations for high-confidence false positives and false negatives.
    """
    out_path = os.path.join(output_dir, 'error_analysis')
    os.makedirs(out_path, exist_ok=True)
    os.makedirs(os.path.join(out_path, 'explanations'), exist_ok=True)
    
    error_records = []
    
    # Iterate over test loader samples
    for step, (images, targets, metadatas) in enumerate(test_loader):
        batch_size = images.size(0)
        
        with torch.no_grad():
            logits = predictor.model(images.to(predictor.device))
            probs = torch.sigmoid(logits).cpu().numpy()
            
        targets_np = targets.numpy()
        
        for b in range(batch_size):
            img_name = metadatas['image_index'][b]
            patient_id = int(metadatas['patient_id'][b])
            
            for c, cls_name in enumerate(class_names):
                y_true = int(targets_np[b, c])
                prob = float(probs[b, c])
                thresh = float(predictor.thresholds.get(cls_name, 0.5))
                y_pred = int(prob >= thresh)
                
                if y_true == 1 and y_pred == 1:
                    error_type = "TP"
                elif y_true == 0 and y_pred == 1:
                    error_type = "FP"
                elif y_true == 0 and y_pred == 0:
                    error_type = "TN"
                else: # y_true == 1 and y_pred == 0
                    error_type = "FN"
                    
                error_records.append({
                    "Image Index": img_name,
                    "Patient ID": patient_id,
                    "Class": cls_name,
                    "Ground Truth": y_true,
                    "Probability": round(prob, 4),
                    "Threshold": round(thresh, 4),
                    "Prediction": y_pred,
                    "Error Type": error_type
                })
                
    df_errors = pd.DataFrame(error_records)
    csv_file = os.path.join(out_path, 'error_records.csv')
    df_errors.to_csv(csv_file, index=False)
    print(f"Error records exported to {csv_file}. Total evaluated predictions: {len(df_errors)}.")
    
    # Generate XAI visual explanations for high confidence FP and FN cases
    print("Generating class-specific Grad-CAM explanations for error cases...")
    explanation_count = 0
    for cls_name in class_names:
        for err_type in ["FP", "FN"]:
            subset = df_errors[(df_errors["Class"] == cls_name) & (df_errors["Error Type"] == err_type)]
            if subset.empty:
                continue
                
            # For FP, highest probability is most severe error
            # For FN, lowest probability is most severe error
            if err_type == "FP":
                top_cases = subset.sort_values(by="Probability", ascending=False).head(max_examples_per_type)
            else:
                top_cases = subset.sort_values(by="Probability", ascending=True).head(max_examples_per_type)
                
            for _, row in top_cases.iterrows():
                img_name = row["Image Index"]
                img_path = os.path.join(predictor.config["dataset"]["image_root"], img_name)
                if not os.path.exists(img_path):
                    continue
                    
                pil_img = Image.open(img_path).convert("RGB")
                exp_res = predictor.explain_target(pil_img, target_class_name=cls_name, opacity=0.5)
                
                exp_filename = f"{cls_name}_{err_type}_{img_name}"
                cv2.imwrite(os.path.join(out_path, 'explanations', f"{exp_filename}_overlay.png"), cv2.cvtColor(exp_res['overlay'], cv2.COLOR_RGB2BGR))
                explanation_count += 1
                
    print(f"Generated {explanation_count} XAI error attribution visual overlays.")
    return df_errors
