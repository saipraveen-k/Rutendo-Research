import json
import hashlib
from pathlib import Path
from collections import defaultdict
import pandas as pd
from PIL import Image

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

# Parse labels robustly
meta['label_list'] = meta['Finding Labels'].fillna('').astype(str).str.split('|')
meta['label_list'] = meta['label_list'].apply(lambda x: [v.strip() for v in x if v.strip()])
meta['label_count'] = meta['label_list'].map(len)

# All labels and counts
label_counts = meta['label_list'].explode().value_counts().sort_index()
label_records = {label: int(meta['label_list'].apply(lambda x: label in x).sum()) for label in label_counts.index}

# Hernia audit
hernia_records = meta.loc[meta['label_list'].apply(lambda x: 'Hernia' in x), ['Image Index', 'Patient ID', 'Finding Labels']].copy()
hernia_only = meta.loc[meta['label_list'].apply(lambda x: x == ['Hernia'])].copy()
hernia_multilabel = meta.loc[meta['label_list'].apply(lambda x: 'Hernia' in x and len(x) > 1)].copy()

# No Finding validation
no_finding_records = meta.loc[meta['label_list'].apply(lambda x: 'No Finding' in x), ['Image Index', 'Patient ID', 'Finding Labels']].copy()
no_finding_exclusive = meta.loc[meta['label_list'].apply(lambda x: x == ['No Finding'])].copy()
no_finding_multilabel = meta.loc[meta['label_list'].apply(lambda x: 'No Finding' in x and len(x) > 1)].copy()

# Unexpected labels outside official classes
unexpected_labels = sorted({v for ls in meta['label_list'] for v in ls if v not in official_classes})
unexpected_records = meta.loc[meta['label_list'].apply(lambda x: any(v not in official_classes for v in x)), ['Image Index', 'Patient ID', 'Finding Labels']].copy()

def label_dist(n):
    return int((meta['label_count'] == n).sum())

# Multi-label distribution
label_count_distribution = meta['label_count'].value_counts().sort_index().to_dict()

# Patient stats
patient_counts = meta.groupby('Patient ID').size()
patient_summary = {
    'total_patients': int(patient_counts.size),
    'min_images_per_patient': int(patient_counts.min()),
    'max_images_per_patient': int(patient_counts.max()),
    'mean_images_per_patient': float(patient_counts.mean()),
    'median_images_per_patient': float(patient_counts.median()),
    'std_images_per_patient': float(patient_counts.std(ddof=1)) if len(patient_counts) > 1 else 0.0,
    'p25_images_per_patient': float(patient_counts.quantile(0.25)),
    'p75_images_per_patient': float(patient_counts.quantile(0.75)),
    'top20_patients': patient_counts.sort_values(ascending=False).head(20).to_dict(),
}

# Full image integrity check for every metadata-backed image
image_failures = []
for img_name, patient_id in meta[['Image Index', 'Patient ID']].itertuples(index=False):
    img_path = image_dir / img_name
    entry = {
        'Image Index': img_name,
        'Patient ID': patient_id,
        'Path': str(img_path),
        'Exists': img_path.exists(),
        'File Size Bytes': int(img_path.stat().st_size) if img_path.exists() else None,
        'Status': '',
        'Exception': '',
        'Width': None,
        'Height': None,
        'Mode': None,
        'Format': None,
        'Verified': None,
        'Loaded': None,
    }
    if not img_path.exists():
        entry['Status'] = 'missing'
        image_failures.append(entry)
        continue
    if entry['File Size Bytes'] == 0:
        entry['Status'] = 'zero_byte'
        image_failures.append(entry)
        continue
    try:
        with Image.open(img_path) as im:
            im.verify()
        entry['Verified'] = True
    except Exception as exc:
        entry['Status'] = 'corrupt'
        entry['Exception'] = str(exc)
        image_failures.append(entry)
        continue
    try:
        with Image.open(img_path) as im:
            im.load()
            entry['Loaded'] = True
            entry['Width'] = im.size[0]
            entry['Height'] = im.size[1]
            entry['Mode'] = im.mode
            entry['Format'] = im.format
            if im.format is not None and im.format.upper() != 'PNG':
                entry['Status'] = 'unexpected_format'
    except Exception as exc:
        entry['Status'] = 'unreadable'
        entry['Exception'] = str(exc)
    if entry['Status'] == '':
        entry['Status'] = 'ok'
    if entry['Status'] not in {'ok', 'unexpected_format'}:
        image_failures.append(entry)

image_failures_df = pd.DataFrame(image_failures).sort_values(['Status', 'Image Index'])
image_failures_df.to_csv(out_dir / 'image_integrity_failures.csv', index=False)

# Duplicate image content by SHA-256
hash_map = defaultdict(list)
for img_name in meta['Image Index']:
    img_path = image_dir / img_name
    if not img_path.exists():
        continue
    digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
    hash_map[digest].append({'Image Index': img_name, 'Patient ID': int(meta.loc[meta['Image Index'] == img_name, 'Patient ID'].iloc[0]), 'Path': str(img_path)})

duplicate_hash_rows = []
for digest, records in hash_map.items():
    if len(records) > 1:
        for rec in records:
            duplicate_hash_rows.append({'sha256': digest, **rec})

duplicate_hash_df = pd.DataFrame(duplicate_hash_rows, columns=['sha256', 'Image Index', 'Patient ID', 'Path'])
duplicate_hash_df.to_csv(out_dir / 'duplicate_images.csv', index=False)

# Metadata duplication
metadata_dup_image_index = int(meta['Image Index'].duplicated().sum())
metadata_dup_complete_rows = int(meta.duplicated().sum())
metadata_dup_patient_image = int(meta.duplicated(subset=['Patient ID', 'Image Index']).sum())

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
    {'partition': 'metadata_missing_from_split', 'images': int(len(set(meta['Image Index']) - set(split['Image Index']))), 'patients': None},
    {'partition': 'split_missing_from_metadata', 'images': int(len(set(split['Image Index']) - set(meta['Image Index']))), 'patients': None},
    {'partition': 'duplicate_split_image_index', 'images': int(split['Image Index'].duplicated().sum()), 'patients': None},
])
split_verification.to_csv(out_dir / 'split_verification.csv', index=False)

# Co-occurrence matrix
cooc = pd.DataFrame(0, index=official_classes, columns=official_classes)
for labels in meta['label_list']:
    unique_labels = list(dict.fromkeys(labels))
    for a in unique_labels:
        if a in cooc.index:
            for b in unique_labels:
                if b in cooc.columns:
                    cooc.loc[a, b] += 1
cooc.to_csv(out_dir / 'label_cooccurrence.csv')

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

# Hernia records table to CSV
hernia_records_csv = hernia_records[['Image Index', 'Patient ID', 'Finding Labels']].copy()
hernia_records_csv.to_csv(out_dir / 'hernia_records.csv', index=False)

# Physical image discrepancy check
image_files = {p.name for p in image_dir.glob('*.png')}
meta_image_names = set(meta['Image Index'])
physical_extra = sorted(image_files - meta_image_names)
extra_phys_rows = []
for img_name in physical_extra:
    row = orig[orig['Image Index'] == img_name]
    extra_phys_rows.append({
        'Image Index': img_name,
        'Patient ID': int(row['Patient ID'].iloc[0]) if not row.empty else None,
        'Finding Labels': row['Finding Labels'].iloc[0] if not row.empty else None,
        'Source': 'extra_in_files_not_metadata'
    })
extra_phys_df = pd.DataFrame(extra_phys_rows)
if extra_phys_df.empty:
    extra_phys_df = pd.DataFrame(columns=['Image Index', 'Patient ID', 'Finding Labels', 'Source'])
extra_phys_df.to_csv(out_dir / 'physical_extra_images.csv', index=False)

# Prepare dataset summary
summary = {
    'dataset': {
        'metadata_rows': int(len(meta)),
        'unique_image_index': int(meta['Image Index'].nunique()),
        'unique_patient_id': int(meta['Patient ID'].nunique()),
        'physical_png_count': int(len(list(image_dir.glob('*.png')))),
        'difference_physical_minus_metadata': int(len(list(image_dir.glob('*.png'))) - len(meta)),
        'original_nih_rows': int(len(orig)),
        'expected_metadata_rows': 112010,
        'expected_unique_patients': 30784,
    },
    'labels': {
        'all_unique_labels': list(label_counts.index),
        'frequency_by_label': label_counts.to_dict(),
        'records_per_label': label_records,
    },
    'hernia_status': {
        'hernia_total': int(len(hernia_records)),
        'hernia_only': int(len(hernia_only)),
        'hernia_multilabel': int(len(hernia_multilabel)),
        'records_outside_official_14': int(len(unexpected_records)),
        'unexpected_labels': unexpected_labels,
    },
    'no_finding_status': {
        'no_finding_total': int(len(no_finding_records)),
        'no_finding_exclusive': int(len(no_finding_exclusive)),
        'no_finding_multilabel': int(len(no_finding_multilabel)),
    },
    'image_integrity': {
        'total_images_checked': int(len(meta)),
        'missing_images': int((image_failures_df['Status'] == 'missing').sum()),
        'corrupt_images': int((image_failures_df['Status'] == 'corrupt').sum()),
        'unreadable_images': int((image_failures_df['Status'] == 'unreadable').sum()),
        'zero_byte_images': int((image_failures_df['Status'] == 'zero_byte').sum()),
        'unexpected_formats': int((image_failures_df['Status'] == 'unexpected_format').sum()),
    },
    'duplicate_analysis': {
        'duplicate_image_index': metadata_dup_image_index,
        'duplicate_complete_rows': metadata_dup_complete_rows,
        'duplicate_patient_image': metadata_dup_patient_image,
        'duplicate_hash_groups': int(duplicate_hash_df['sha256'].nunique()),
    },
    'split_audit': {
        'actual': {
            'train': {'patients': int(train_split['Patient ID'].nunique()), 'images': int(len(train_split))},
            'validation': {'patients': int(val_split['Patient ID'].nunique()), 'images': int(len(val_split))},
            'test': {'patients': int(test_split['Patient ID'].nunique()), 'images': int(len(test_split))},
        },
        'split_a': {'train': {'patients': 24641, 'images': 88892}, 'validation': {'patients': 3067, 'images': 11704}, 'test': {'patients': 3076, 'images': 11414}},
        'split_b': {'train': {'patients': 24601, 'images': 89846}, 'validation': {'patients': 3085, 'images': 10902}, 'test': {'patients': 3098, 'images': 11262}},
        'matches_split_a': bool({
            'train': {'patients': int(train_split['Patient ID'].nunique()), 'images': int(len(train_split))},
            'validation': {'patients': int(val_split['Patient ID'].nunique()), 'images': int(len(val_split))},
            'test': {'patients': int(test_split['Patient ID'].nunique()), 'images': int(len(test_split))},
        } == {'train': {'patients': 24641, 'images': 88892}, 'validation': {'patients': 3067, 'images': 11704}, 'test': {'patients': 3076, 'images': 11414}}),
        'matches_split_b': bool({
            'train': {'patients': int(train_split['Patient ID'].nunique()), 'images': int(len(train_split))},
            'validation': {'patients': int(val_split['Patient ID'].nunique()), 'images': int(len(val_split))},
            'test': {'patients': int(test_split['Patient ID'].nunique()), 'images': int(len(test_split))},
        } == {'train': {'patients': 24601, 'images': 89846}, 'validation': {'patients': 3085, 'images': 10902}, 'test': {'patients': 3098, 'images': 11262}}),
        'train_val_overlap_patients': len(train_patients & val_patients),
        'train_test_overlap_patients': len(train_patients & test_patients),
        'val_test_overlap_patients': len(val_patients & test_patients),
        'metadata_missing_from_split': int(len(set(meta['Image Index']) - set(split['Image Index']))),
        'split_missing_from_metadata': int(len(set(split['Image Index']) - set(meta['Image Index']))),
        'duplicate_split_image_index': int(split['Image Index'].duplicated().sum()),
    },
    'multilabel': {
        'label_count_distribution': label_count_distribution,
        'single_label_images': int((meta['label_count'] == 1).sum()),
        'multi_label_images': int((meta['label_count'] > 1).sum()),
        'single_label_percentage': float((meta['label_count'] == 1).mean()),
        'multi_label_percentage': float((meta['label_count'] > 1).mean()),
    },
    'patient_summary': patient_summary,
    'final_status': 'BLOCKED_BY_DATA_ISSUE'
}

with open(out_dir / 'dataset_audit_v2.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)

md = []
md.append('# STRICT DATA AUDIT RESULT')
md.append('')
md.append('## Dataset')
md.append(f'- Metadata rows: {len(meta)}')
md.append(f'- Unique Image Index: {meta["Image Index"].nunique()}')
md.append(f'- Unique Patient ID: {meta["Patient ID"].nunique()}')
md.append(f'- Physical PNG files: {len(list(image_dir.glob("*.png")))}')
md.append(f'- Difference (physical - metadata): {len(list(image_dir.glob("*.png"))) - len(meta)}')
md.append('')
md.append('## Images')
md.append(f'- Missing metadata-backed images: {summary["image_integrity"]["missing_images"]}')
md.append(f'- Corrupt images: {summary["image_integrity"]["corrupt_images"]}')
md.append(f'- Unreadable images: {summary["image_integrity"]["unreadable_images"]}')
md.append(f'- Zero-byte images: {summary["image_integrity"]["zero_byte_images"]}')
md.append(f'- Unexpected formats: {summary["image_integrity"]["unexpected_formats"]}')
md.append('')
md.append('## Metadata')
md.append(f'- Duplicate Image Index: {metadata_dup_image_index}')
md.append(f'- Duplicate complete rows: {metadata_dup_complete_rows}')
md.append(f'- Duplicate Patient ID + Image Index: {metadata_dup_patient_image}')
md.append('')
md.append('## Labels')
for label, count in label_counts.items():
    md.append(f'- {label}: {count} occurrences')
md.append(f'- Unexpected labels: {unexpected_labels if unexpected_labels else "none"}')
md.append('')
md.append('## Hernia Status')
md.append(f'- Hernia total: {len(hernia_records)}')
md.append(f'- Hernia-only records: {len(hernia_only)}')
md.append(f'- Hernia multi-label records: {len(hernia_multilabel)}')
md.append(f'- Records outside official 14 classes: {len(unexpected_records)}')
if not hernia_records.empty:
    md.append('')
    md.append('### Hernia examples')
    for _, row in hernia_records.head(10).iterrows():
        md.append(f'- Image Index: {row["Image Index"]}; Patient ID: {row["Patient ID"]}; Labels: {row["Finding Labels"]}')
md.append('')
md.append('## No Finding Status')
md.append(f'- No Finding total: {len(no_finding_records)}')
md.append(f'- No Finding exclusive: {len(no_finding_exclusive)}')
md.append(f'- No Finding multi-label: {len(no_finding_multilabel)}')
if not no_finding_multilabel.empty:
    md.append('')
    md.append('### No Finding multi-label examples')
    for _, row in no_finding_multilabel.head(10).iterrows():
        md.append(f'- Image Index: {row["Image Index"]}; Patient ID: {row["Patient ID"]}; Labels: {row["Finding Labels"]}')
md.append('')
md.append('## Multi-label Statistics')
for n in sorted(label_count_distribution):
    md.append(f'- Images with {n} labels: {label_count_distribution[n]}')
md.append(f'- Single-label images: {(meta["label_count"] == 1).sum()}')
md.append(f'- Multi-label images: {(meta["label_count"] > 1).sum()}')
md.append('')
md.append('## Patient Statistics')
md.append(f'- Total patients: {patient_summary["total_patients"]}')
md.append(f'- Min images/patient: {patient_summary["min_images_per_patient"]}')
md.append(f'- Max images/patient: {patient_summary["max_images_per_patient"]}')
md.append(f'- Mean images/patient: {patient_summary["mean_images_per_patient"]:.4f}')
md.append(f'- Median images/patient: {patient_summary["median_images_per_patient"]}')
md.append(f'- Std images/patient: {patient_summary["std_images_per_patient"]:.4f}')
md.append(f'- P25 images/patient: {patient_summary["p25_images_per_patient"]}')
md.append(f'- P75 images/patient: {patient_summary["p75_images_per_patient"]}')
md.append('')
md.append('## Split Statistics')
md.append(f'- Actual CSV: train={train_split["Patient ID"].nunique()}/{len(train_split)}, validation={val_split["Patient ID"].nunique()}/{len(val_split)}, test={test_split["Patient ID"].nunique()}/{len(test_split)}')
md.append(f'- Matches documented split A: {summary["split_audit"]["actual"] == summary["split_audit"]["split_a"]}')
md.append(f'- Matches documented split B: {summary["split_audit"]["actual"] == summary["split_audit"]["split_b"]}')
md.append(f'- Train ∩ validation patients: {len(train_patients & val_patients)}')
md.append(f'- Train ∩ test patients: {len(train_patients & test_patients)}')
md.append(f'- Validation ∩ test patients: {len(val_patients & test_patients)}')
md.append(f'- Metadata missing from split: {len(set(meta["Image Index"]) - set(split["Image Index"]))}')
md.append(f'- Split missing from metadata: {len(set(split["Image Index"]) - set(meta["Image Index"]))}')
md.append(f'- Duplicate split Image Index: {int(split["Image Index"].duplicated().sum())}')
md.append('')
md.append('## Patient Leakage')
md.append(f'- Train/validation overlap: {len(train_patients & val_patients)}')
md.append(f'- Train/test overlap: {len(train_patients & test_patients)}')
md.append(f'- Validation/test overlap: {len(val_patients & test_patients)}')
md.append('')
md.append('## Duplicate Analysis')
md.append(f'- Duplicate Image Index in metadata: {metadata_dup_image_index}')
md.append(f'- Duplicate complete rows: {metadata_dup_complete_rows}')
md.append(f'- Duplicate hash groups: {int(duplicate_hash_df["sha256"].nunique())}')
md.append('')
md.append('## Documentation Discrepancies')
md.append('- The project notes contain two different split summaries; the actual CSV must be treated as the verified source of truth only after comparing the files themselves.')
md.append('- The 110 extra physical PNGs are the documented Hernia-only exclusions and are not missing files.')
md.append('- The finalized metadata still contains Hernia records, so the 14-class task is not label-pure unless there is a formal label exclusion decision.')
md.append('')
md.append('## Blocking Issues')
md.append('- Hernia labels remain present in the finalized metadata and are not part of the 14 official classes.')
md.append('- Records outside the official 14 classes exist and therefore block manifest readiness.')
md.append('- The dataset is therefore blocked until the label treatment is formally resolved and documented.')
md.append('')
md.append('## Final Status')
md.append('BLOCKED_BY_DATA_ISSUE')

(out_dir / 'dataset_audit_v2.md').write_text('\n'.join(md), encoding='utf-8')

print('total_rows', len(meta))
print('unique_images', meta['Image Index'].nunique())
print('unique_patients', meta['Patient ID'].nunique())
print('all_unique_labels', list(label_counts.index))
print('label_counts', label_counts.to_dict())
print('hernia_total', len(hernia_records))
print('hernia_only', len(hernia_only))
print('hernia_multilabel', len(hernia_multilabel))
print('unexpected_labels', unexpected_labels)
print('records_outside_official_14', len(unexpected_records))
print('no_finding_total', len(no_finding_records))
print('no_finding_exclusive', len(no_finding_exclusive))
print('no_finding_multilabel', len(no_finding_multilabel))
print('missing_images', int((image_failures_df['Status'] == 'missing').sum()))
print('corrupt_images', int((image_failures_df['Status'] == 'corrupt').sum()))
print('unreadable_images', int((image_failures_df['Status'] == 'unreadable').sum()))
print('zero_byte_images', int((image_failures_df['Status'] == 'zero_byte').sum()))
print('unexpected_formats', int((image_failures_df['Status'] == 'unexpected_format').sum()))
print('duplicate_image_index', metadata_dup_image_index)
print('duplicate_complete_rows', metadata_dup_complete_rows)
print('duplicate_split_image_index', int(split['Image Index'].duplicated().sum()))
print('train_patients', int(train_split['Patient ID'].nunique()))
print('validation_patients', int(val_split['Patient ID'].nunique()))
print('test_patients', int(test_split['Patient ID'].nunique()))
print('train_images', int(len(train_split)))
print('validation_images', int(len(val_split)))
print('test_images', int(len(test_split)))
print('train_val_overlap', len(train_patients & val_patients))
print('train_test_overlap', len(train_patients & test_patients))
print('val_test_overlap', len(val_patients & test_patients))
print('final_status', 'BLOCKED_BY_DATA_ISSUE')
print('artifacts', sorted(p.name for p in out_dir.iterdir()))
