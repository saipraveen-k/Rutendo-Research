import os
import sys
from pathlib import Path
import yaml
import json
import torch
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import time

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from src.data.dataset import ChestXray14Dataset, FIXED_CLASSES
from src.data.transforms import get_transforms
from src.models.factory import create_model
from src.training.trainer import Trainer
from src.evaluation.thresholding import optimize_thresholds
from src.evaluation.metrics import compute_all_metrics

def main():
    print("==========================================================", flush=True)
    print("      STARTING EXPERIMENT 2 BASELINE TRAINING             ", flush=True)
    print("      EXPERIMENT ID: EXP2_RESNET50_001                   ", flush=True)
    print("==========================================================", flush=True)
    
    config_path = root_dir / 'configs' / 'experiment2.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Execution device: {device}", flush=True)
    
    # 1. Datasets and Loaders
    train_transform = get_transforms(image_size=config['image']['size'], is_training=True)
    val_transform = get_transforms(image_size=config['image']['size'], is_training=False)
    
    train_dataset = ChestXray14Dataset(
        metadata_path=root_dir / config['dataset']['metadata_path'],
        split_path=root_dir / config['dataset']['split_path'],
        image_dir=root_dir / config['dataset']['image_root'],
        split_name='train',
        transform=train_transform
    )
    val_dataset = ChestXray14Dataset(
        metadata_path=root_dir / config['dataset']['metadata_path'],
        split_path=root_dir / config['dataset']['split_path'],
        image_dir=root_dir / config['dataset']['image_root'],
        split_name='validation',
        transform=val_transform
    )
    
    batch_size = config['training']['batch_size']
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"Train Partition Samples : {len(train_dataset)}", flush=True)
    print(f"Val Partition Samples   : {len(val_dataset)}", flush=True)
    
    # 2. Model & Trainer
    model = create_model(
        name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        pretrained=config['model']['pretrained'],
        dropout=config['model']['dropout']
    )
    
    class_weights_path = root_dir / config['dataset']['class_weights_path']
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        class_weights_path=str(class_weights_path),
        device=device
    )
    
    epochs = config['training']['epochs']
    checkpoint_dir = root_dir / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    train_results_dir = root_dir / 'results' / 'training'
    train_results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[+] Starting training for {epochs} epochs (Primary metric: Validation Macro AUROC)...", flush=True)
    best_val_auroc = 0.0
    best_epoch = 0
    history = []
    
    total_batches = len(train_loader)
    
    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch:02d}/{epochs:02d} ---", flush=True)
        start_time = time.time()
        
        # Batch-level progress training loop
        trainer.model.train()
        running_loss = 0.0
        
        for batch_idx, (images, labels, _) in enumerate(train_loader, 1):
            images = images.to(device)
            labels = labels.to(device)
            
            trainer.optimizer.zero_grad()
            logits = trainer.model(images)
            loss = trainer.criterion(logits, labels)
            loss.backward()
            trainer.optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
            if batch_idx % 200 == 0 or batch_idx == total_batches:
                batch_loss = running_loss / (batch_idx * batch_size)
                print(f"  [Epoch {epoch:02d}/{epochs:02d}] Batch {batch_idx}/{total_batches} - Loss: {batch_loss:.4f}", flush=True)
                
        train_loss = running_loss / len(train_dataset)
        val_loss, val_macro_auroc, val_aurocs, val_probs, val_targets = trainer.evaluate(val_loader)
        
        # Calculate full metrics on validation set
        df_val_metrics, val_summary = compute_all_metrics(val_targets, val_probs, {cls: 0.5 for cls in FIXED_CLASSES}, FIXED_CLASSES)
        
        val_micro_auroc = val_summary["micro_auroc"]
        val_macro_auprc = val_summary["macro_auprc"]
        val_micro_auprc = val_summary["micro_auprc"]
        
        pneu_val_auroc = df_val_metrics.loc[df_val_metrics["Class"] == "Pneumonia", "AUROC"].values[0]
        pneu_val_auprc = df_val_metrics.loc[df_val_metrics["Class"] == "Pneumonia", "AUPRC"].values[0]
        
        current_lr = trainer.optimizer.param_groups[0]['lr']
        trainer.scheduler.step(val_macro_auroc)
        
        is_best = val_macro_auroc > best_val_auroc
        if is_best:
            best_val_auroc = val_macro_auroc
            best_epoch = epoch
            
        elapsed_sec = time.time() - start_time
        print(f"\nEpoch {epoch:02d} Summary (Time: {elapsed_sec/60:.2f} min):", flush=True)
        print(f"  Train Loss          : {train_loss:.4f}", flush=True)
        print(f"  Val Loss            : {val_loss:.4f}", flush=True)
        print(f"  Val Macro AUROC     : {val_macro_auroc:.4f} {'[BEST]' if is_best else ''}", flush=True)
        print(f"  Val Micro AUROC     : {val_micro_auroc:.4f}", flush=True)
        print(f"  Val Macro AUPRC     : {val_macro_auprc:.4f}", flush=True)
        print(f"  Pneumonia Val AUROC : {pneu_val_auroc:.4f}", flush=True)
        print(f"  Pneumonia Val AUPRC : {pneu_val_auprc:.4f}", flush=True)
        
        # Save checkpoints with explicit names
        ckpt_payload = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'scheduler_state_dict': trainer.scheduler.state_dict(),
            'best_metric': val_macro_auroc,
            'class_names': FIXED_CLASSES,
            'num_classes': 14,
            'model_name': 'resnet50',
            'config': config,
            'random_seed': config['reproducibility']['seed'],
            'dataset_manifest_hash': 'Experiment2_v1.0',
            'preprocessing_version': 'v1.0_deterministic'
        }
        
        torch.save(ckpt_payload, checkpoint_dir / 'EXP2_RESNET50_001_last.pt')
        if is_best:
            torch.save(ckpt_payload, checkpoint_dir / 'best_model.pt')
            thresholds, _ = optimize_thresholds(val_targets, val_probs, FIXED_CLASSES)
            with open(root_dir / 'results' / 'thresholds.json', 'w') as f:
                json.dump(thresholds, f, indent=2)
            print(f"  --> Saved new BEST checkpoint to checkpoints/best_model.pt and its thresholds to results/thresholds.json", flush=True)
            
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "validation_loss": round(val_loss, 4),
            "learning_rate": current_lr,
            "macro_auroc": round(val_macro_auroc, 4),
            "micro_auroc": round(val_micro_auroc, 4),
            "macro_auprc": round(val_macro_auprc, 4),
            "micro_auprc": round(val_micro_auprc, 4),
            "pneumonia_val_auroc": round(pneu_val_auroc, 4),
            "pneumonia_val_auprc": round(pneu_val_auprc, 4),
            "is_best": is_best
        })
        
        df_hist = pd.DataFrame(history)
        df_hist.to_csv(train_results_dir / 'EXP2_RESNET50_001_history.csv', index=False)
        
    print("\n==========================================================", flush=True)
    print("      EXP2_RESNET50_001 BASELINE TRAINING COMPLETED      ", flush=True)
    print("==========================================================", flush=True)
    print(f"Total Epochs Completed : {epochs}", flush=True)
    print(f"Best Epoch             : Epoch {best_epoch}", flush=True)
    print(f"Best Val Macro AUROC   : {best_val_auroc:.4f}", flush=True)
    print(f"Best Checkpoint Path   : checkpoints/best_model.pt", flush=True)
    print("==========================================================", flush=True)

if __name__ == '__main__':
    main()
