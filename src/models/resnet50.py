import torch
import torch.nn as nn
import torchvision.models as models

class ResNet50MultiLabel(nn.Module):
    """
    ResNet50 architecture for multi-label chest X-ray classification.
    Exposes `layer4` explicitly for Grad-CAM feature activation and gradient capture.
    Returns 14 raw logits for numerical stability with BCEWithLogitsLoss.
    """
    def __init__(self, num_classes=14, pretrained=True, dropout=0.2):
        super(ResNet50MultiLabel, self).__init__()
        
        # Load backbone
        if hasattr(models, 'ResNet50_Weights') and pretrained:
            weights = models.ResNet50_Weights.DEFAULT
            backbone = models.resnet50(weights=weights)
        else:
            backbone = models.resnet50(pretrained=pretrained)
            
        # Core layers
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4  # Explicit target layer for Grad-CAM
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(backbone.fc.in_features, num_classes)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # Final conv feature maps
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits
        
    def predict_proba(self, x):
        logits = self.forward(x)
        return torch.sigmoid(logits)
