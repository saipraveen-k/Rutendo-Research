import os
import sys
from pathlib import Path
import yaml
import json
import torch
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from src.data.dataset import ChestXray14Dataset, FIXED_CLASSES
from src.data.transforms import get_transforms
from src.inference.predictor import CDSSPredictor
from src.evaluation.metrics import compute_all_metrics
from src.analysis.error_analysis import perform_error_analysis

def main():
    print("==========================================")
    print("    EVALUATING MODEL ON HELD-OUT TEST SET ")
    print("==========================================")
    
    config_path = root_dir / 'configs' / 'experiment2.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluation device: {device}")
    
    ckpt_path = root_dir / 'checkpoints' / 'best_model.pt'
    thresh_path = root_dir / 'results' / 'thresholds.json'
    
    predictor = CDSSPredictor(checkpoint_path=str(ckpt_path), threshold_path=str(thresh_path), device=device)
    
    test_transform = get_transforms(image_size=config['image']['size'], is_training=False)
    test_dataset = ChestXray14Dataset(
        metadata_path=root_dir / config['dataset']['metadata_path'],
        split_path=root_dir / config['dataset']['split_path'],
        image_dir=root_dir / config['dataset']['image_root'],
        split_name='test',
        transform=test_transform
    )
    
    batch_size = config['training']['batch_size']
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    print(f"Loaded held-out test set ({len(test_dataset)} images).")
    
    # Forward pass over test set
    all_probs = []
    all_targets = []
    
    for images, targets, _ in test_loader:
        images = images.to(device)
        with torch.no_grad():
            logits = predictor.model(images)
            probs = torch.sigmoid(logits)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(targets.numpy())
        
    all_probs = np.vstack(all_probs)
    all_targets = np.vstack(all_targets)
    
    # Compute metrics
    df_per_class, summary = compute_all_metrics(
        targets=all_targets,
        probs=all_probs,
        thresholds=predictor.thresholds,
        class_names=FIXED_CLASSES
    )
    
    out_dir = root_dir / 'results' / 'metrics'
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df_per_class.to_csv(out_dir / 'test_metrics.csv', index=False)
    with open(out_dir / 'test_metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)
        
    print("\n=== OVERALL TEST SUMMARY METRICS ===")
    for k, v in summary.items():
        print(f"  {k:<20s}: {v:.4f}")
        
    print("\n=== PER-CLASS TEST PERFORMANCE ===")
    print(df_per_class[["Class", "AUROC", "AUPRC", "Sensitivity", "Specificity", "Precision", "F1", "Threshold"]].to_string(index=False))
    
    # Run Error Analysis
    print("\nRunning Error Analysis on test set...")
    perform_error_analysis(predictor, test_loader, FIXED_CLASSES, str(root_dir / 'results'))

if __name__ == '__main__':
    main()
