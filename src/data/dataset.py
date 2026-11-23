import os
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

FIXED_CLASSES = [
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

LABEL_NORMALIZATION_MAP = {
    "Pleural_Thickening": "Pleural Thickening"
}

class ChestXray14Dataset(Dataset):
    def __init__(self, metadata_path, split_path, image_dir, split_name='train', transform=None):
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.classes = FIXED_CLASSES
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        meta_df = pd.read_csv(metadata_path)
        split_df = pd.read_csv(split_path)
        
        # Merge on Image Index
        merged = pd.merge(meta_df, split_df[['Image Index', 'Split']], on='Image Index')
        
        if split_name in ('train', 'validation', 'test'):
            self.df = merged[merged['Split'] == split_name].copy().reset_index(drop=True)
        else:
            self.df = merged.copy().reset_index(drop=True)
            
        # Parse and encode labels
        self.labels_matrix = []
        for raw_str in self.df['Finding Labels'].fillna(''):
            tokens = [v.strip() for v in str(raw_str).split('|') if v.strip()]
            norm_tokens = [LABEL_NORMALIZATION_MAP.get(t, t) for t in tokens]
            
            multi_hot = [0.0] * len(self.classes)
            for token in norm_tokens:
                if token in self.class_to_idx:
                    multi_hot[self.class_to_idx[token]] = 1.0
            self.labels_matrix.append(multi_hot)
            
        self.labels_tensor = torch.tensor(self.labels_matrix, dtype=torch.float32)
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['Image Index']
        img_path = self.image_dir / img_name
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as exc:
            print(f"Warning: Error opening image {img_path}: {exc}. Using zero tensor fallback.", flush=True)
            image = Image.new('RGB', (224, 224), (0, 0, 0))
            
        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            image_tensor = image
            
        label_tensor = self.labels_tensor[idx]
        
        metadata = {
            'image_index': img_name,
            'patient_id': int(row['Patient ID']),
            'finding_labels': row['Finding Labels'],
            'split': row['Split']
        }
        
        return image_tensor, label_tensor, metadata
