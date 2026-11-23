import os
import sys
import argparse
from pathlib import Path
from PIL import Image
import cv2

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from src.inference.predictor import CDSSPredictor
from src.data.dataset import FIXED_CLASSES

def main():
    parser = argparse.ArgumentParser(description="XAI Chest X-Ray Clinical Decision Support Inference Test")
    parser.add_argument("--image", type=str, required=True, help="Path to input X-ray image file")
    parser.add_argument("--target_class", type=str, default="Pneumonia", help="Target finding class to explain via Grad-CAM")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to PyTorch model checkpoint (.pt)")
    parser.add_argument("--thresholds", type=str, default=None, help="Path to thresholds.json file")
    parser.add_argument("--opacity", type=float, default=0.5, help="Heatmap overlay opacity (0.0 to 1.0)")
    
    args = parser.parse_args()
    
    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: Input image file '{args.image}' does not exist.")
        sys.exit(1)
        
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        best_ckpt = root_dir / 'checkpoints' / 'best_model.pt'
        smoke_ckpt = root_dir / 'checkpoints' / 'smoke_checkpoint.pt'
        if best_ckpt.exists():
            ckpt_path = str(best_ckpt)
        elif smoke_ckpt.exists():
            ckpt_path = str(smoke_ckpt)
        else:
            print("Model checkpoint not available. Training must be completed before clinical prediction can be performed.")
            sys.exit(1)
            
    thresh_path = args.thresholds
    if thresh_path is None:
        t_json = root_dir / 'results' / 'thresholds.json'
        if t_json.exists():
            thresh_path = str(t_json)
            
    print("==========================================")
    print("      AI CHEST X-RAY DECISION SUPPORT     ")
    print("==========================================")
    print(f"Input Image : {img_path.name}")
    print(f"Checkpoint  : {Path(ckpt_path).name}")
    print(f"Target Class: {args.target_class}")
    
    # Initialize predictor
    predictor = CDSSPredictor(checkpoint_path=ckpt_path, threshold_path=thresh_path)
    
    # Load PIL Image
    pil_image = Image.open(img_path).convert("RGB")
    
    # Run multi-finding prediction
    pred_res = predictor.predict_image(pil_image)
    primary = pred_res["primary_finding"]
    
    print("\n------------------------------------------")
    print("              AI PREDICTION               ")
    print("------------------------------------------")
    print(f"Primary Finding: {primary['class']}")
    print(f"Probability    : {primary['probability_percentage']} ({primary['probability']:.4f})")
    print(f"Threshold      : {primary['threshold']:.4f}")
    print(f"Status         : {'POSITIVE' if primary['predicted'] else 'NEGATIVE'}")
    print(f"Support        : {primary['confidence_category']}")
    print("------------------------------------------")
    
    print("\nALL 14 MODEL FINDINGS:")
    print(f"{'Finding':<20s} | {'Probability':<12s} | {'Threshold':<10s} | {'Predicted':<10s} | {'Support':<22s}")
    print("-" * 80)
    for p in pred_res["all_predictions"]:
        pred_str = "POSITIVE" if p['predicted'] else "NEGATIVE"
        print(f"{p['class']:<20s} | {p['probability_percentage']:<12s} | {p['threshold']:<10.4f} | {pred_str:<10s} | {p['confidence_category']:<22s}")
        
    # Generate class-specific Grad-CAM
    target_cls = args.target_class
    if target_cls not in FIXED_CLASSES:
        target_cls = primary["class"]
        
    exp_res = predictor.explain_target(pil_image, target_class_name=target_cls, opacity=args.opacity)
    
    print("\n------------------------------------------")
    print("         EXPLANATION & ATTRIBUTION        ")
    print("------------------------------------------")
    print(f"Target Finding Explaining: {target_cls}")
    print(f"Target Model Probability : {exp_res['probability_percentage']}")
    print(f"Target Class Threshold   : {exp_res['threshold']:.4f}")
    print(f"Target Decision Status   : {'POSITIVE' if exp_res['predicted'] else 'NEGATIVE'}")
    print("\nEXPLANATION DESCRIPTION:")
    print(f"  The model assigned a {exp_res['target_class']} probability of {exp_res['probability_percentage']}.")
    print(f"  The highlighted regions in the Grad-CAM visualization represent areas")
    print(f"  that contributed most strongly to the model's {exp_res['target_class']} output.")
    print("  This output explains model feature attribution; it is not a clinical diagnosis.")
    
    # Save visualizations
    out_dir = root_dir / 'results' / 'explanations'
    out_dir.mkdir(parents=True, exist_ok=True)
    
    base_name = img_path.stem
    heat_path = out_dir / f"{base_name}_{target_cls}_heatmap.png"
    over_path = out_dir / f"{base_name}_{target_cls}_overlay.png"
    
    cv2.imwrite(str(heat_path), cv2.cvtColor(exp_res['heatmap_colored'], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(over_path), cv2.cvtColor(exp_res['overlay'], cv2.COLOR_RGB2BGR))
    
    print(f"\nVisual outputs saved:")
    print(f"  Heatmap : {heat_path}")
    print(f"  Overlay : {over_path}")
    
    print("\n------------------------------------------")
    print("           CLINICAL DISCLAIMER            ")
    print("------------------------------------------")
    print("This output is generated by an AI clinical decision-support model")
    print("and is not a medical diagnosis. A qualified healthcare professional")
    print("must review the image and clinical context.")
    print("==========================================")

if __name__ == '__main__':
    main()
