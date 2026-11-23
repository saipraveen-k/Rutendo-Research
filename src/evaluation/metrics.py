import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc,
    confusion_matrix, f1_score, precision_score, recall_score
)

def compute_all_metrics(targets, probs, thresholds, class_names):
    """
    Computes comprehensive per-class and macro/micro metrics.
    targets: np.ndarray [N, 14] binary ground truth
    probs: np.ndarray [N, 14] predicted probabilities
    thresholds: dict mapping class_name -> threshold_float or array of thresholds
    class_names: list of 14 target class strings
    """
    n_classes = len(class_names)
    per_class_results = []
    
    for i, cls_name in enumerate(class_names):
        y_true = targets[:, i]
        y_score = probs[:, i]
        
        thresh = thresholds.get(cls_name, 0.5) if isinstance(thresholds, dict) else thresholds[i]
        y_pred = (y_score >= thresh).astype(int)
        
        # AUROC
        try:
            if len(np.unique(y_true)) > 1:
                auroc = float(roc_auc_score(y_true, y_score))
            else:
                auroc = 0.5
        except Exception:
            auroc = 0.5
            
        # AUPRC
        try:
            prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_score)
            auprc = float(auc(rec_arr, prec_arr))
        except Exception:
            auprc = 0.0
            
        # Confusion Matrix (TN, FP, FN, TP)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0  # Recall
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        
        per_class_results.append({
            "Class": cls_name,
            "AUROC": round(auroc, 4),
            "AUPRC": round(auprc, 4),
            "Sensitivity": round(sens, 4),
            "Specificity": round(spec, 4),
            "Precision": round(prec, 4),
            "F1": round(f1, 4),
            "Threshold": round(float(thresh), 4),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn)
        })
        
    df_per_class = pd.DataFrame(per_class_results)
    
    # Overall summary metrics
    macro_auroc = float(df_per_class["AUROC"].mean())
    macro_auprc = float(df_per_class["AUPRC"].mean())
    macro_f1 = float(df_per_class["F1"].mean())
    macro_sens = float(df_per_class["Sensitivity"].mean())
    macro_spec = float(df_per_class["Specificity"].mean())
    macro_prec = float(df_per_class["Precision"].mean())
    
    # Micro metrics
    flat_targets = targets.ravel()
    flat_probs = probs.ravel()
    flat_preds = (flat_probs >= 0.5).astype(int)
    
    try:
        micro_auroc = float(roc_auc_score(flat_targets, flat_probs))
    except Exception:
        micro_auroc = 0.5
        
    try:
        prec_m, rec_m, _ = precision_recall_curve(flat_targets, flat_probs)
        micro_auprc = float(auc(rec_m, prec_m))
    except Exception:
        micro_auprc = 0.0
        
    micro_f1 = float(f1_score(flat_targets, flat_preds, zero_division=0))
    
    overall_summary = {
        "macro_auroc": round(macro_auroc, 4),
        "micro_auroc": round(micro_auroc, 4),
        "macro_auprc": round(macro_auprc, 4),
        "micro_auprc": round(micro_auprc, 4),
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_sensitivity": round(macro_sens, 4),
        "macro_specificity": round(macro_spec, 4),
        "macro_precision": round(macro_prec, 4)
    }
    
    return df_per_class, overall_summary
