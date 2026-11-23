import torchvision.transforms as T
from PIL import Image

class ConvertToRGB:
    def __call__(self, img):
        if isinstance(img, Image.Image):
            return img.convert('RGB')
        return img

def get_transforms(image_size=224, is_training=False):
    """
    Returns image preprocessing pipelines for Chest X-Ray images.
    Pickleable on Windows multiprocessing.
    """
    if is_training:
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=(-5, 5)),
            ConvertToRGB(),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return T.Compose([
            T.Resize((image_size, image_size)),
            ConvertToRGB(),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
