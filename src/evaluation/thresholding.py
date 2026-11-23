import numpy as np
import json
from sklearn.metrics import f1_score, precision_score, recall_score

def optimize_thresholds(val_targets, val_probs, class_names, num_steps=99):
    """
    Optimizes per-class decision thresholds on VALIDATION predictions.
    Maximizes F1-score for each class independently.
    val_targets: np.ndarray [N, 14] binary ground truth
    val_probs: np.ndarray [N, 14] predicted probabilities
    """
    threshold_grid = np.linspace(0.01, 0.99, num_steps)
    optimal_thresholds = {}
    threshold_details = {}
    
    for c, cls_name in enumerate(class_names):
        y_true = val_targets[:, c]
        y_score = val_probs[:, c]
        
        best_f1 = -1.0
        best_thresh = 0.5
        best_prec = 0.0
        best_rec = 0.0
        
        for thresh in threshold_grid:
            y_pred = (y_score >= thresh).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            if f1 > best_f1:
                best_f1 = float(f1)
                best_thresh = float(thresh)
                best_prec = float(precision_score(y_true, y_pred, zero_division=0))
                best_rec = float(recall_score(y_true, y_pred, zero_division=0))
                
        # If no positive predictions occurred or best F1 is zero, fallback to default 0.5 or prevalence
        if best_f1 == 0.0:
            best_thresh = 0.5
            
        optimal_thresholds[cls_name] = round(best_thresh, 4)
        threshold_details[cls_name] = {
            "optimal_threshold": round(best_thresh, 4),
            "validation_f1": round(best_f1, 4),
            "validation_precision": round(best_prec, 4),
            "validation_recall": round(best_rec, 4)
        }
        
    return optimal_thresholds, threshold_details
