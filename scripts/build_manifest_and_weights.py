import os
import json
import hashlib
from datetime import datetime
from pathlib import Path
import pandas as pd

def compute_file_hash(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    root = Path(__file__).resolve().parents[1]
    meta_path = root / 'experiment2_dataset' / 'Experiment2_metadata_112010.csv'
    split_path = root / '01_Splits' / 'Experiment2_image_level_split.csv'
    image_dir = root / 'images'

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"NIH image directory not found at {image_dir}. "
            "Download the dataset and extract its PNG files there."
        )
    
    # Target 14 classes in exact fixed order
    fixed_classes = [
        "Atelectasis",
        "Cardiomegaly",
        "Consolidation",
        "Edema",
        "Effusion",
        "Emphysema",
        "Fibrosis",
        "Infiltration",
        "Mass",
        "No Finding",
        "Nodule",
        "Pleural Thickening",
        "Pneumonia",
        "Pneumothorax"
    ]
    
    label_normalization_map = {
        "Pleural_Thickening": "Pleural Thickening"
    }
    
    meta_df = pd.read_csv(meta_path)
    split_df = pd.read_csv(split_path)
    
    # Merge split info into metadata
    merged_df = pd.merge(meta_df, split_df[['Image Index', 'Split']], on='Image Index')
    
    # Process labels
    parsed_labels = []
    for labels_str in merged_df['Finding Labels'].fillna(''):
        raw_list = [v.strip() for v in str(labels_str).split('|') if v.strip()]
        norm_list = [label_normalization_map.get(lbl, lbl) for lbl in raw_list]
        parsed_labels.append(norm_list)
    merged_df['parsed_labels'] = parsed_labels
    
    # ----------------------------------------------------
    # Phase 8.2 — Hernia Safety Audit
    # ----------------------------------------------------
    hernia_records = [lbls for lbls in parsed_labels if 'Hernia' in lbls]
    hernia_only = [lbls for lbls in parsed_labels if lbls == ['Hernia']]
    hernia_multi = [lbls for lbls in parsed_labels if 'Hernia' in lbls and len(lbls) > 1]
    
    print("=== PHASE 8.2: HERNIA SAFETY AUDIT ===")
    print(f"Total metadata records containing 'Hernia': {len(hernia_records)}")
    print(f"Hernia-only records in metadata: {len(hernia_only)}")
    print(f"Hernia multi-label records in metadata: {len(hernia_multi)}")
    print("Hernia is NOT in the 14 target classes. During multi-hot encoding, 'Hernia' labels are safely omitted.")
    
    # ----------------------------------------------------
    # Phase 8.1 — Dataset Manifest Creation
    # ----------------------------------------------------
    train_df = merged_df[merged_df['Split'] == 'train']
    val_df = merged_df[merged_df['Split'] == 'validation']
    test_df = merged_df[merged_df['Split'] == 'test']
    
    all_png_files = set(os.listdir(image_dir)) if image_dir.exists() else set()
    meta_images = set(merged_df['Image Index'])
    excluded_physical_files = sorted(list(all_png_files - meta_images))
    
    meta_hash = compute_file_hash(meta_path)
    split_hash = compute_file_hash(split_path)
    combined_hash = hashlib.sha256((meta_hash + split_hash).encode('utf-8')).hexdigest()
    
    manifest = {
        "dataset_name": "NIH ChestX-ray14 (Experiment 2 Curated Subset)",
        "dataset_version": "Experiment2_v1.0",
        "metadata_path": meta_path.relative_to(root).as_posix(),
        "split_path": split_path.relative_to(root).as_posix(),
        "image_root": image_dir.relative_to(root).as_posix(),
        "num_records": len(merged_df),
        "num_patients": int(merged_df['Patient ID'].nunique()),
        "num_classes": len(fixed_classes),
        "class_names": fixed_classes,
        "label_normalization_map": label_normalization_map,
        "train_images": len(train_df),
        "validation_images": len(val_df),
        "test_images": len(test_df),
        "train_patients": int(train_df['Patient ID'].nunique()),
        "validation_patients": int(val_df['Patient ID'].nunique()),
        "test_patients": int(test_df['Patient ID'].nunique()),
        "patient_overlap": {
            "train_val": len(set(train_df['Patient ID']) & set(val_df['Patient ID'])),
            "train_test": len(set(train_df['Patient ID']) & set(test_df['Patient ID'])),
            "val_test": len(set(val_df['Patient ID']) & set(test_df['Patient ID']))
        },
        "excluded_records": len(excluded_physical_files),
        "excluded_physical_files_sample": excluded_physical_files[:5],
        "excluded_classes": ["Hernia"],
        "hernia_statistics": {
            "hernia_total_in_metadata": len(hernia_records),
            "hernia_only_in_metadata": len(hernia_only),
            "hernia_multilabel_in_metadata": len(hernia_multi)
        },
        "metadata_hash": meta_hash,
        "split_hash": split_hash,
        "dataset_hash": combined_hash,
        "creation_timestamp": datetime.now().isoformat()
    }
    
    # Create directories for manifests and results
    os.makedirs(root / 'data' / 'manifests', exist_ok=True)
    os.makedirs(root / 'results', exist_ok=True)
    
    with open(root / 'data' / 'manifests' / 'experiment2_manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)
    print("\nSaved dataset manifest to data/manifests/experiment2_manifest.json!")

    # ----------------------------------------------------
    # Phase 8.5 — Class Weights Calculation (TRAINING ONLY)
    # ----------------------------------------------------
    n_train = len(train_df)
    class_weights_dict = {}
    
    print("\n=== PHASE 8.5: CLASS WEIGHTS (CALCULATED FROM TRAIN SPLIT ONLY) ===")
    print(f"Total training samples: {n_train}")
    print(f"{'Class':<20s} | {'Positive':<10s} | {'Negative':<10s} | {'Prevalence':<12s} | {'Weight':<10s}")
    print("-" * 72)
    
    weights_vector = []
    for cls in fixed_classes:
        pos_count = sum(cls in lbls for lbls in train_df['parsed_labels'])
        neg_count = n_train - pos_count
        prev = pos_count / n_train
        weight = neg_count / pos_count if pos_count > 0 else 1.0
        
        class_weights_dict[cls] = {
            "positive_samples": int(pos_count),
            "negative_samples": int(neg_count),
            "prevalence": round(float(prev), 6),
            "weight": round(float(weight), 6)
        }
        weights_vector.append(round(float(weight), 6))
        print(f"{cls:<20s} | {pos_count:<10d} | {neg_count:<10d} | {prev*100:11.2f}% | {weight:<10.4f}")
    
    with open(root / 'results' / 'class_weights.json', 'w') as f:
        json.dump(class_weights_dict, f, indent=2)
    print("\nSaved class weights to results/class_weights.json!")

if __name__ == '__main__':
    main()
