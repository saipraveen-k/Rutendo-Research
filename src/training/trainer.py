import os
import json
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score
import numpy as np

class Trainer:
    def __init__(self, model, train_loader, val_loader, config, class_weights_path=None, device=None):
        self.config = config
        self.device = device if device else (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        self.pos_weight = None
        if class_weights_path and os.path.exists(class_weights_path):
            with open(class_weights_path, 'r') as f:
                cw_data = json.load(f)
            weights_list = [cw_data[cls]['weight'] for cls in cw_data]
            self.pos_weight = torch.tensor(weights_list, dtype=torch.float32).to(self.device)
            print(f"Loaded positive class weights for BCEWithLogitsLoss onto device ({self.device}).")
            
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        
        lr = float(config['training']['learning_rate'])
        wd = float(config['training']['weight_decay'])
        self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='max', factor=0.5, patience=2)
        
        self.use_amp = config['training'].get('mixed_precision', True) and self.device.type == 'cuda'
        if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
            self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
            
        self.best_val_auroc = 0.0
        self.patience = config['training'].get('early_stopping_patience', 3)
        self.patience_counter = 0
        
    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        for images, labels, _ in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    logits = self.model(images)
                    loss = self.criterion(logits, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizer.step()
                
            total_loss += loss.item() * images.size(0)
            
        return total_loss / len(self.train_loader.dataset)
        
    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        all_probs = []
        all_targets = []
        
        for images, labels, _ in loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    logits = self.model(images)
                    loss = self.criterion(logits, labels)
            else:
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                
            probs = torch.sigmoid(logits)
            
            total_loss += loss.item() * images.size(0)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(labels.cpu().numpy())
            
        avg_loss = total_loss / len(loader.dataset)
        all_probs = np.vstack(all_probs)
        all_targets = np.vstack(all_targets)
        
        num_classes = all_targets.shape[1]
        aurocs = []
        for c in range(num_classes):
            try:
                if len(np.unique(all_targets[:, c])) > 1:
                    score = roc_auc_score(all_targets[:, c], all_probs[:, c])
                    aurocs.append(score)
                else:
                    aurocs.append(0.5)
            except Exception:
                aurocs.append(0.5)
                
        # A plain float: torch.load refuses checkpoints that contain NumPy values
        macro_auroc = float(np.mean(aurocs))
        
        return avg_loss, macro_auroc, aurocs, all_probs, all_targets
        
    def save_checkpoint(self, path, epoch, val_auroc, is_best=False):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_metric': val_auroc,
            'config': self.config,
            'pos_weights': self.pos_weight.cpu().tolist() if self.pos_weight is not None else None,
            'num_classes': self.config['model']['num_classes'],
            'model_name': self.config['model']['name'],
            'random_seed': self.config['reproducibility']['seed']
        }
        torch.save(checkpoint, path)
        if is_best:
            best_path = os.path.join(os.path.dirname(path), 'best_model.pt')
            torch.save(checkpoint, best_path)
            print(f"Checkpoint saved to {best_path} (Macro AUROC: {val_auroc:.4f})")
