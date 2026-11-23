import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import numpy as np
import yaml
import cv2

# Add root directory to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from src.data.dataset import ChestXray14Dataset, FIXED_CLASSES
from src.data.transforms import get_transforms
from src.models.factory import create_model
from src.explainability.gradcam import GradCAM

def run_smoke_test():
    print("==========================================")
    print("      RUNNING PHASE 9.5 SMOKE TEST        ")
    print("==========================================")
    
    config_path = root_dir / 'configs' / 'experiment2.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[1] Execution device: {device}")
    
    # 1. Dataset loading & transforms
    transform = get_transforms(image_size=config['image']['size'], is_training=True)
    val_transform = get_transforms(image_size=config['image']['size'], is_training=False)
    
    dataset = ChestXray14Dataset(
        metadata_path=root_dir / config['dataset']['metadata_path'],
        split_path=root_dir / config['dataset']['split_path'],
        image_dir=root_dir / config['dataset']['image_root'],
        split_name='train',
        transform=transform
    )
    print(f"[2] Dataset initialized. Total train images available: {len(dataset)}")
    
    # Subset of 100 images
    subset_indices = list(range(min(100, len(dataset))))
    smoke_dataset = Subset(dataset, subset_indices)
    smoke_loader = DataLoader(smoke_dataset, batch_size=8, shuffle=True)
    print(f"[3] Smoke dataset subset created (size: {len(smoke_dataset)}).")
    
    # 2. Inspect single sample
    sample_img, sample_target, sample_meta = dataset[0]
    print(f"[4] Sample tensor shape: {sample_img.shape}, Label tensor shape: {sample_target.shape}")
    assert sample_img.shape == (3, 224, 224), f"Unexpected image shape: {sample_img.shape}"
    assert sample_target.shape == (14,), f"Unexpected target shape: {sample_target.shape}"
    
    # 3. Model creation
    model = create_model(
        name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        pretrained=config['model']['pretrained'],
        dropout=config['model']['dropout']
    ).to(device)
    print(f"[5] ResNet50 model instantiated via model factory. Target layer 'layer4' exposed: {hasattr(model, 'layer4')}")
    
    # 4. Forward pass
    images_b, labels_b, _ = next(iter(smoke_loader))
    images_b = images_b.to(device)
    labels_b = labels_b.to(device)
    
    logits = model(images_b)
    probs = torch.sigmoid(logits)
    print(f"[6] Forward pass completed. Logits shape: {logits.shape}, Probs min/max: {probs.min().item():.4f}/{probs.max().item():.4f}")
    assert logits.shape == (images_b.size(0), 14)
    assert 0.0 <= probs.min().item() and probs.max().item() <= 1.0
    
    # 5. Loss & backward pass
    criterion = nn.BCEWithLogitsLoss()
    loss = criterion(logits, labels_b)
    print(f"[7] Loss computed: {loss.item():.4f}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"[8] Backward pass & optimizer step completed successfully.")
    
    # 6. Checkpoint save & reload
    checkpoint_dir = root_dir / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    smoke_ckpt_path = checkpoint_dir / 'smoke_checkpoint.pt'
    
    checkpoint_data = {
        'epoch': 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_metric': 0.85,
        'class_names': FIXED_CLASSES,
        'config': config
    }
    torch.save(checkpoint_data, smoke_ckpt_path)
    print(f"[9] Smoke checkpoint saved to {smoke_ckpt_path}.")
    
    # Reload model
    reloaded_model = create_model(name=config['model']['name'], num_classes=14, pretrained=False).to(device)
    reloaded_ckpt = torch.load(smoke_ckpt_path, map_location=device)
    reloaded_model.load_state_dict(reloaded_ckpt['model_state_dict'])
    reloaded_model.eval()
    print(f"[10] Checkpoint reloaded & weights verified.")
    
    # 7. Class-specific Grad-CAM & explanation generation
    gradcam = GradCAM(reloaded_model, target_layer_name="layer4")
    
    # Test on single sample image
    test_val_dataset = ChestXray14Dataset(
        metadata_path=root_dir / config['dataset']['metadata_path'],
        split_path=root_dir / config['dataset']['split_path'],
        image_dir=root_dir / config['dataset']['image_root'],
        split_name='validation',
        transform=val_transform
    )
    val_img_tensor, val_label, val_meta = test_val_dataset[0]
    input_b = val_img_tensor.unsqueeze(0).to(device)
    
    # Load raw PIL image for visual overlay
    raw_img_path = root_dir / config['dataset']['image_root'] / val_meta['image_index']
    raw_pil = cv2.imread(str(raw_img_path))
    raw_rgb = cv2.cvtColor(raw_pil, cv2.COLOR_BGR2RGB)
    
    # Class index for Pneumonia is 12
    pneumonia_idx = FIXED_CLASSES.index("Pneumonia")
    explanation = gradcam.explain_image(input_b, target_class_idx=pneumonia_idx, orig_image_np=raw_rgb, opacity=0.5)
    
    print(f"[11] Grad-CAM explanation generated for target class 'Pneumonia' (idx: {pneumonia_idx}).")
    print(f"     Target probability: {explanation['probability']*100:.2f}%")
    print(f"     Heatmap shape: {explanation['heatmap_raw'].shape}, Overlay shape: {explanation['overlay'].shape}")
    
    # Save visual outputs
    out_exp_dir = root_dir / 'results' / 'explanations'
    out_exp_dir.mkdir(parents=True, exist_ok=True)
    
    cv2.imwrite(str(out_exp_dir / 'smoke_heatmap.png'), cv2.cvtColor(explanation['heatmap_colored'], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_exp_dir / 'smoke_overlay.png'), cv2.cvtColor(explanation['overlay'], cv2.COLOR_RGB2BGR))
    print(f"[12] Heatmap and overlay saved to results/explanations/")
    
    print("\n==========================================")
    print("      SMOKE TEST PASSED SUCCESSFULLY!     ")
    print("==========================================")
    return True

if __name__ == '__main__':
    run_smoke_test()
