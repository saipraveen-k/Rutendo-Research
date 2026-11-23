# Experiment 2 Results

**Experiment ID:** `EXP2_RESNET50_001`  
**Model:** ResNet50 multi-label classifier  
**XAI method:** Grad-CAM targeting `layer4`  
**Date:** 2026-11-23

## Status

| Check | Result |
|---|---|
| Pre-flight verification | Passed |
| Dataset split sizes | Passed |
| 14-class mapping | Passed |
| Class weights | Passed |
| ResNet50 forward pass | Passed |
| Grad-CAM target layer | Passed |
| Smoke training pipeline | Passed |
| Grad-CAM explanation generation | Passed |
| Checkpoint save/reload | Passed |
| Full 10-epoch training | Not run |

## Execution Environment

- Python: 3.10.11
- Execution device: CPU fallback
- CUDA available: No
- System RAM: 15.26 GB
- CPU threads: 16
- Configured batch size: 32
- The NVIDIA GPU is visible to the system, but PyTorch was installed in CPU-only mode because the CUDA package download timed out.

## Dataset Verification

| Partition | Images |
|---|---:|
| Train | 88,892 |
| Validation | 11,704 |
| Test | 11,414 |

Three sample tensors were inspected successfully:

- Image `00000001_000.png`: Cardiomegaly
- Image `00000132_004.png`: Effusion, Fibrosis, Nodule, and Pleural Thickening
- Image `00000319_000.png`: No Finding

All inspected target tensors had shape `[14]` and contained only binary values.

## Model Verification

- Model class: `ResNet50MultiLabel`
- Dummy input output shape: `[2, 14]`
- Target layer: `model.layer4`
- Grad-CAM heatmap shape: `[7, 7]`
- Maximum normalized heatmap value: `1.0000`

This confirms that the model exposes 14 raw logits and that Grad-CAM can be generated on the configured target layer.

## Smoke Test

The smoke test initialized all 88,892 training records, selected a 100-image subset, and completed:

| Step | Result |
|---|---|
| Forward pass logits | Shape `[8, 14]` |
| Sigmoid probability range | `0.4072` to `0.5800` |
| BCE loss | `0.6929` |
| Backward pass and optimizer step | Successful |
| Checkpoint save | Successful |
| Checkpoint reload | Successful |
| Pneumonia Grad-CAM probability | `49.81%` |
| Heatmap shape | `[1024, 1024]` |
| Overlay shape | `[1024, 1024, 3]` |

## Generated Artifacts

- Raw verification log: [experiment2_verification.log](./experiment2_verification.log)
- Raw smoke-test log: [experiment2_smoke_test.log](./experiment2_smoke_test.log)
- Smoke checkpoint: [smoke_checkpoint.pt](../checkpoints/smoke_checkpoint.pt)
- Grad-CAM heatmap: [smoke_heatmap.png](./explanations/smoke_heatmap.png)
- Grad-CAM overlay: [smoke_overlay.png](./explanations/smoke_overlay.png)

## Reproducibility Configuration

| Setting | Value |
|---|---|
| Epochs | 10 |
| Batch size | 32 |
| Learning rate | 0.0001 |
| Weight decay | 0.00001 |
| Optimizer | AdamW |
| Scheduler | ReduceLROnPlateau |
| Mixed precision | Enabled in configuration |
| Early stopping patience | 3 |
| Seed | 42 |

## Conclusion

The Experiment 2 pipeline passed pre-flight and smoke validation. Dataset loading, 14-label encoding, ResNet50 forward/backward execution, checkpoint persistence, and Grad-CAM generation are operational.

No trained experiment metrics are reported because full training was not executed in this run.
