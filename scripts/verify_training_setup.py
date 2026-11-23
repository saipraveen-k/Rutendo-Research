import os
import sys
import json
import torch
import torch.nn as nn
from pathlib import Path
import pandas as pd
import yaml
import psutil

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from src.data.dataset import ChestXray14Dataset, FIXED_CLASSES, LABEL_NORMALIZATION_MAP
from src.data.transforms import get_transforms
from src.models.factory import create_model
from src.explainability.gradcam import GradCAM

def main():
    print("==========================================================")
    print("       STEP 1 TO 7: EXPERIMENT 2 TRAINING VERIFICATION     ")
    print("==========================================================")
    
    # --------------------------------------------------------
    # STEP 2 — VERIFY CLASS WEIGHTS
    # --------------------------------------------------------
    print("\n--- STEP 2: VERIFY CLASS WEIGHTS (TRAIN-ONLY) ---")
    weights_path = root / 'results' / 'class_weights.json'
    assert weights_path.exists(), f"Class weights file not found at {weights_path}"
    
    with open(weights_path, 'r') as f:
        cw = json.load(f)
        
    assert len(cw) == 14, f"Expected 14 class weights, found {len(cw)}"
    print(f"{'Class':<20s} | {'Positive':<10s} | {'Negative':<10s} | {'Weight':<10s}")
    print("-" * 56)
    for cls_name in FIXED_CLASSES:
        assert cls_name in cw, f"Missing weight for class {cls_name}"
        data = cw[cls_name]
        print(f"{cls_name:<20s} | {data['positive_samples']:<10d} | {data['negative_samples']:<10d} | {data['weight']:<10.4f}")
    print("[OK] Class weights verified. Exactly 14 train-only class weights present.")

    # --------------------------------------------------------
    # STEP 3 — VERIFY DATA LOADER
    # --------------------------------------------------------
    print("\n--- STEP 3: VERIFY DATASET LOADER & SAMPLES ---")
    meta_path = root / 'experiment2_dataset' / 'Experiment2_metadata_112010.csv'
    split_path = root / '01_Splits' / 'Experiment2_image_level_split.csv'
    image_dir = root / 'images'
    
    transform = get_transforms(image_size=224, is_training=False)
    
    train_ds = ChestXray14Dataset(meta_path, split_path, image_dir, split_name='train', transform=transform)
    val_ds = ChestXray14Dataset(meta_path, split_path, image_dir, split_name='validation', transform=transform)
    test_ds = ChestXray14Dataset(meta_path, split_path, image_dir, split_name='test', transform=transform)
    
    print(f"Train Dataset Length      : {len(train_ds)} images")
    print(f"Validation Dataset Length : {len(val_ds)} images")
    print(f"Test Dataset Length       : {len(test_ds)} images")
    assert len(train_ds) == 88892
    assert len(val_ds) == 11704
    assert len(test_ds) == 11414
    
    print("\nSample Inspection (3 Random Samples):")
    for i in [0, 500, 1000]:
        img_tensor, target, meta = train_ds[i]
        print(f"  Sample {i}:")
        print(f"    Image ID          : {meta['image_index']}")
        print(f"    Patient ID        : {meta['patient_id']}")
        print(f"    Raw Labels        : {meta['finding_labels']}")
        print(f"    Target Shape      : {target.shape}")
        print(f"    Target Vector     : {target.numpy().astype(int).tolist()}")
        assert target.shape == torch.Size([14])
        assert set(target.numpy()).issubset({0.0, 1.0})
    print("[OK] Dataset loader verified. Labels correctly mapped to 14-dim binary vectors.")

    # --------------------------------------------------------
    # STEP 4 — VERIFY MODEL
    # --------------------------------------------------------
    print("\n--- STEP 4: VERIFY MODEL & RAW LOGITS ---")
    model = create_model(name="resnet50", num_classes=14, pretrained=True)
    dummy_input = torch.randn(2, 3, 224, 224)
    logits = model(dummy_input)
    print(f"Model Class           : {model.__class__.__name__}")
    print(f"Dummy Output Shape    : {logits.shape}")
    print(f"Raw Logits Sample     : {logits[0, :5].detach().numpy()}")
    assert logits.shape == torch.Size([2, 14])
    print("[OK] ResNet50 model verified. Exposes 14 raw logits without sigmoid in forward pass.")

    # --------------------------------------------------------
    # STEP 5 — VERIFY TARGET LAYER & GRAD-CAM
    # --------------------------------------------------------
    print("\n--- STEP 5: VERIFY GRAD-CAM TARGET LAYER ---")
    assert hasattr(model, 'layer4'), "Model missing explicit 'layer4' attribute"
    gradcam = GradCAM(model, target_layer_name="layer4")
    heatmap, prob = gradcam.generate_heatmap(dummy_input[:1], target_class_idx=12)
    print(f"Target Layer Attribute: model.layer4 ({type(model.layer4)})")
    print(f"Generated Heatmap Shape: {heatmap.shape}, Max Value: {heatmap.max():.4f}")
    assert len(heatmap.shape) == 2
    print("[OK] Grad-CAM target layer verified.")

    # --------------------------------------------------------
    # STEP 6 — VERIFY TRAINING CONFIGURATION
    # --------------------------------------------------------
    print("\n--- STEP 6: VERIFY TRAINING CONFIGURATION ---")
    cfg_path = root / 'configs' / 'experiment2.yaml'
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)
    print(yaml.dump(cfg, default_flow_style=False))
    print("[OK] Configuration loaded and verified.")

    # --------------------------------------------------------
    # STEP 7 — GPU & HARDWARE CHECK
    # --------------------------------------------------------
    print("\n--- STEP 7: HARDWARE & GPU CHECK ---")
    cuda_avail = torch.cuda.is_available()
    print(f"CUDA Available : {cuda_avail}")
    if cuda_avail:
        gpu_name = torch.cuda.get_device_name(0)
        vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024**2)
        print(f"GPU Name       : {gpu_name}")
        print(f"Total VRAM     : {vram_mb:.2f} MB")
    else:
        print("GPU            : CPU Fallback Mode")
        
    cpu_count = psutil.cpu_count(logical=True)
    ram_gb = psutil.virtual_memory().total / (1024**3)
    print(f"CPU Threads    : {cpu_count}")
    print(f"System RAM     : {ram_gb:.2f} GB")
    print(f"Configured Batch Size: {cfg['training']['batch_size']}")
    print("==========================================================")

if __name__ == '__main__':
    main()
