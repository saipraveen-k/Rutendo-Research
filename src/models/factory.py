from .resnet50 import ResNet50MultiLabel

def create_model(name="resnet50", num_classes=14, pretrained=True, dropout=0.2):
    """
    Model factory for XAI-CDSS vision backbones.
    """
    name_lower = name.lower()
    if name_lower == "resnet50":
        return ResNet50MultiLabel(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    else:
        raise ValueError(f"Unsupported model architecture: '{name}'. Available options: ['resnet50']")
