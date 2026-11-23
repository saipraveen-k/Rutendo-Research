# PhD Research Prototype: Explainable AI Clinical Decision Support System (XAI-CDSS) for Chest X-Ray Interpretation (Experiment 2)

## Executive Summary

This project forms Experiment 2 of a PhD research study titled **"Development and Clinical Validation of an Explainable Artificial Intelligence Clinical Decision Support System Model for the Interpretation of Radiological Images"**.

The primary goal of Experiment 2 is to design, implement, train, evaluate, and clinically audit an Explainable AI (XAI) multi-label chest X-ray clinical decision-support pipeline trained on the NIH ChestX-ray14 dataset. The system integrates a deep transfer learning model (ResNet50), class-specific gradient-weighted class activation mapping (Grad-CAM), validation-optimized thresholding, error attribution analysis, and a modern medical CDSS interface.

---

## Technical & Machine Learning Architecture

```
                                  [ Input Chest X-Ray Image ]
                                                │
                                                ▼
                                    [ Image Preprocessing ]
                                (Grayscale 3-Ch, Normalization)
                                                │
                                                ▼
                                    [ ResNet50 Backbone ]
                             (Feature Map Extraction via layer4)
                                                │
                                                ▼
                                    [ Global Average Pooling ]
                                                │
                                                ▼
                                        [ Dropout Layer ]
                                                │
                                                ▼
                                 [ FC Classifier (14 Logits) ]
                                                │
                          ┌─────────────────────┴─────────────────────┐
                          ▼                                           ▼
             [ Training Path: BCEWithLogitsLoss ]         [ Inference Path: Sigmoid ]
              (Class-Weighted on Train Split Only)                    │
                                                                      ▼
                                                          [ 14 Class Probabilities ]
                                                                      │
                                                                      ▼
                                                         [ Calibrated Thresholding ]
                                                            (Optimal F1 on Val Set)
                                                                      │
                                                                      ▼
                                                        [ Predicted Finding Selection ]
                                                                      │
                                                                      ▼
                                                      [ Target Class-Specific Grad-CAM ]
                                                       (Gradients w.r.t Selected Class)
                                                                      │
                                                                      ▼
                                                     [ Heatmap & Overlay Generation ]
                                                                      │
                                                                      ▼
                                                    [ CDSS UI & Clinical Explanation ]
```

---

## Key Components

### 1. Dataset & Split Design (Leakage Prevention)
- **Metadata**: 112,010 records from 30,784 unique patients across 14 radiological findings.
- **Physical Files**: 112,120 PNG images (includes 110 excluded Hernia-only physical files).
- **Patient-Level Split**:
  - **Train**: 88,892 images (24,641 unique patients)
  - **Validation**: 11,704 images (3,067 unique patients)
  - **Test**: 11,414 images (3,076 unique patients)
  - **Hard Leakage Constraint**: Strict zero patient overlap verified:
    $$\text{Patients}(Train) \cap \text{Patients}(Val) = \emptyset$$
    $$\text{Patients}(Train) \cap \text{Patients}(Test) = \emptyset$$
    $$\text{Patients}(Val) \cap \text{Patients}(Test) = \emptyset$$

### 2. Multi-Label Classification & Loss Function
Chest X-rays frequently present with concurrent pathologies (e.g., Pneumonia + Effusion + Consolidation).
- **Loss**: Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`).
- **Class Imbalance Handling**: Positive class weights $\mathbf{w}_c$ computed strictly from the **training set only**:
  $$w_c = \frac{N_{train} - N_{train, c}^+}{N_{train, c}^+}$$

### 3. Explainable AI (Grad-CAM) Implementation
- **Target Layer**: Final convolutional layer of ResNet50 (`layer4`).
- **Gradient Backpropagation**: For selected target disease class $k$, compute gradients of output logit $Y_k$ with respect to feature activation maps $A^c$:
  $$\alpha_c^k = \frac{1}{H \times W} \sum_{i=1}^H \sum_{j=1}^W \frac{\partial Y_k}{\partial A_{i, j}^c}$$
- **Heatmap Generation**:
  $$L_{\text{Grad-CAM}}^k = \text{ReLU}\left(\sum_c \alpha_c^k A^c\right)$$
  The heatmap is normalized to $[0, 1]$, upsampled to image resolution, and overlayed using color-mapped transparency.

### 4. Decision Thresholds & Calibration
- Default threshold of $0.5$ is often suboptimal for imbalanced medical multi-label tasks.
- Optimal per-class thresholds $\tau_c$ are calculated on the **validation set** by maximizing F1-score:
  $$\tau_c^* = \arg\max_{\tau \in (0, 1)} F1_c(\tau)$$
- Validation-derived thresholds are saved in `thresholds.json` and applied to the test set and live inference.

### 5. Error Analysis & Failure Attribution
- Test predictions are categorized into TP, FP, TN, and FN.
- Class-specific Grad-CAM visual explanations are generated for false positives and false negatives to analyze model focus (e.g., identifying whether false positives arise from artifacts or anatomy).

---

## Target 14 Radiological Findings
1. Atelectasis
2. Cardiomegaly
3. Consolidation
4. Edema
5. Effusion
6. Emphysema
7. Fibrosis
8. Infiltration
9. Mass
10. No Finding
11. Nodule
12. Pleural Thickening
13. Pneumonia
14. Pneumothorax

---

## Clinical Safety Disclaimer
This system is an **Explainable AI Clinical Decision Support Research Prototype**. It is designed to assist qualified healthcare professionals by highlighting contributing visual features and providing decision support. **It is not an autonomous diagnostic system and does not replace qualified radiological interpretation or clinical diagnosis.**
