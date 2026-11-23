import json
import hashlib
from pathlib import Path
from collections import defaultdict
import pandas as pd
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed

def check_single_image(args):
    img_name, patient_id, img_path_str = args
    img_path = Path(img_path_str)
    entry = {
        'Image Index': img_name,
        'Patient ID': patient_id,
        'Path': img_path_str,
        'Exists': img_path.exists(),
        'File Size Bytes': int(img_path.stat().st_size) if img_path.exists() else None,
        'Status': '',
        'Exception': '',
        'Width': None,
        'Height': None,
        'Mode': None,
        'Format': None,
    }
    if not img_path.exists():
        entry['Status'] = 'missing'
        return entry
    if entry['File Size Bytes'] == 0:
        entry['Status'] = 'zero_byte'
        return entry
    try:
        with Image.open(img_path) as im:
            entry['Width'] = im.size[0]
            entry['Height'] = im.size[1]
            entry['Mode'] = im.mode
            entry['Format'] = im.format
            if im.format is not None and im.format.upper() != 'PNG':
                entry['Status'] = 'unexpected_format'
            else:
                entry['Status'] = 'ok'
    except Exception as exc:
        entry['Status'] = 'corrupt'
        entry['Exception'] = str(exc)
    return entry

def main():
    root = Path(__file__).resolve().parent
    meta_path = root / 'experiment2_dataset' / 'Experiment2_metadata_112010.csv'
    split_path = root / '01_Splits' / 'Experiment2_image_level_split.csv'
    orig_path = root / 'Data_Entry_2017_v2020.csv'
    image_dir = root / 'images'
    out_dir = root / 'results' / 'audit'
    out_dir.mkdir(parents=True, exist_ok=True)

    official_classes = [
        'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion',
        'Emphysema', 'Fibrosis', 'Infiltration', 'Mass', 'No Finding',
        'Nodule', 'Pleural Thickening', 'Pneumonia', 'Pneumothorax'
    ]

    meta = pd.read_csv(meta_path)
    split = pd.read_csv(split_path)
    orig = pd.read_csv(orig_path)

    # Normalize Pleural_Thickening if needed
    meta['label_list'] = meta['Finding Labels'].fillna('').astype(str).str.split('|')
    meta['label_list'] = meta['label_list'].apply(lambda x: [v.strip().replace('Pleural_Thickening', 'Pleural Thickening') for v in x if v.strip()])
    meta['label_count'] = meta['label_list'].map(len)

    # Image checking in parallel
    print("Checking 112,010 images in parallel...")
    tasks = [(row['Image Index'], row['Patient ID'], str(image_dir / row['Image Index'])) for _, row in meta.iterrows()]
    results = []
    failures = []
    
    with ProcessPoolExecutor(max_workers=16) as executor:
        for res in executor.map(check_single_image, tasks, chunksize=1000):
            if res['Status'] not in ('ok', 'unexpected_format'):
                failures.append(res)
    
    image_failures_df = pd.DataFrame(failures)
    image_failures_df.to_csv(out_dir / 'image_integrity_failures.csv', index=False)
    print(f"Image integrity check complete. Failures: {len(failures)}")

    # Split validation
    train_split = split[split['Split'] == 'train']
    val_split = split[split['Split'] == 'validation']
    test_split = split[split['Split'] == 'test']
    train_patients = set(train_split['Patient ID'])
    val_patients = set(val_split['Patient ID'])
    test_patients = set(test_split['Patient ID'])

    split_verification = pd.DataFrame([
        {'partition': 'train', 'images': int(len(train_split)), 'patients': int(train_split['Patient ID'].nunique())},
        {'partition': 'validation', 'images': int(len(val_split)), 'patients': int(val_split['Patient ID'].nunique())},
        {'partition': 'test', 'images': int(len(test_split)), 'patients': int(test_split['Patient ID'].nunique())},
        {'partition': 'train_val_overlap_patients', 'images': 0, 'patients': len(train_patients & val_patients)},
        {'partition': 'train_test_overlap_patients', 'images': 0, 'patients': len(train_patients & test_patients)},
        {'partition': 'val_test_overlap_patients', 'images': 0, 'patients': len(val_patients & test_patients)},
    ])
    split_verification.to_csv(out_dir / 'split_verification.csv', index=False)

    # Class distribution by official classes
    class_rows = []
    for label in official_classes:
        mask = meta['label_list'].apply(lambda x: label in x)
        train_positive = int(train_split['Image Index'].isin(meta.loc[mask, 'Image Index']).sum())
        val_positive = int(val_split['Image Index'].isin(meta.loc[mask, 'Image Index']).sum())
        test_positive = int(test_split['Image Index'].isin(meta.loc[mask, 'Image Index']).sum())
        class_rows.append({
            'Class': label,
            'Positive Images': int(mask.sum()),
            'Positive Patients': int(meta.loc[mask, 'Patient ID'].nunique()),
            'Percentage of Dataset': float(mask.mean()),
            'Training Positive Images': train_positive,
            'Validation Positive Images': val_positive,
            'Test Positive Images': test_positive,
        })
    class_distribution_df = pd.DataFrame(class_rows)
    class_distribution_df.to_csv(out_dir / 'class_distribution.csv', index=False)

    # Physical image discrepancy check
    image_files = {p.name for p in image_dir.glob('*.png')}
    meta_image_names = set(meta['Image Index'])
    physical_extra = sorted(image_files - meta_image_names)
    print(f"Physical images total: {len(image_files)}, Metadata count: {len(meta_image_names)}, Extra physical files: {len(physical_extra)}")

    summary = {
        'metadata_rows': int(len(meta)),
        'unique_patients': int(meta['Patient ID'].nunique()),
        'physical_png_count': int(len(image_files)),
        'physical_extra_count': int(len(physical_extra)),
        'train_images': int(len(train_split)),
        'val_images': int(len(val_split)),
        'test_images': int(len(test_split)),
        'image_failures_count': len(failures),
        'patient_leakage_train_val': len(train_patients & val_patients),
        'patient_leakage_train_test': len(train_patients & test_patients),
        'patient_leakage_val_test': len(val_patients & test_patients),
    }
    with open(out_dir / 'audit_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("Audit complete! Summary saved to results/audit/audit_summary.json")

if __name__ == '__main__':
    main()
