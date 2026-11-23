import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

class GradCAM:
    """
    Class-specific Gradient-weighted Class Activation Mapping (Grad-CAM)
    operating on the exact trained ResNet50 model.
    Target layer: layer4 (final convolutional feature maps).
    """
    def __init__(self, model, target_layer_name="layer4"):
        self.model = model
        self.model.eval()
        self.target_layer_name = target_layer_name
        
        self.activations = None
        self.gradients = None
        
        self._register_hooks()
        
    def _register_hooks(self):
        target_layer = getattr(self.model, self.target_layer_name, None)
        if target_layer is None:
            raise AttributeError(f"Target layer '{self.target_layer_name}' not found on model.")
            
        def forward_hook(module, input, output):
            self.activations = output
            
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]
            
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)
        
    def generate_heatmap(self, input_tensor, target_class_idx):
        """
        Computes class-specific Grad-CAM heatmap for target_class_idx.
        input_tensor: [1, 3, H, W] on appropriate device.
        """
        self.model.zero_grad()
        
        # Forward pass
        logits = self.model(input_tensor) # [1, 14]
        probs = torch.sigmoid(logits)     # [1, 14]
        
        target_logit = logits[0, target_class_idx]
        target_prob = probs[0, target_class_idx].item()
        
        # Backward pass w.r.t target logit BEFORE sigmoid
        target_logit.backward(retain_graph=True)
        
        # Captured activations & gradients: [1, C, H_feat, W_feat]
        grads = self.gradients[0]       # [C, H_feat, W_feat]
        acts = self.activations[0]      # [C, H_feat, W_feat]
        
        # Global Average Pooling of gradients to compute channel weights alpha
        weights = torch.mean(grads, dim=(1, 2), keepdim=True) # [C, 1, 1]
        
        # Weighted sum of feature activation maps
        cam = torch.sum(weights * acts, dim=0) # [H_feat, W_feat]
        
        # Apply ReLU to keep only positive contributing features
        cam = F.relu(cam)
        
        # Normalize heatmap to [0, 1]
        cam_np = cam.detach().cpu().numpy()
        if cam_np.max() > 0:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        else:
            cam_np = np.zeros_like(cam_np)
            
        return cam_np, target_prob
        
    def explain_image(self, input_tensor, target_class_idx, orig_image_np=None, opacity=0.5):
        """
        Generates full Grad-CAM visual explanation dictionary.
        orig_image_np: uint8 RGB numpy array of original image [H, W, 3]
        """
        cam_raw, target_prob = self.generate_heatmap(input_tensor, target_class_idx)
        
        # Input tensor spatial dimensions
        _, _, target_h, target_w = input_tensor.shape
        if orig_image_np is not None:
            orig_h, orig_w = orig_image_np.shape[:2]
        else:
            orig_h, orig_w = target_h, target_w
            
        # Resize heatmap to original image size
        heatmap_resized = cv2.resize(cam_raw, (orig_w, orig_h))
        
        # Convert to 8-bit colormap (JET)
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay generation
        if orig_image_np is not None:
            if len(orig_image_np.shape) == 2:
                orig_rgb = cv2.cvtColor(orig_image_np, cv2.COLOR_GRAY2RGB)
            else:
                orig_rgb = orig_image_np
            overlay = np.float32(heatmap_colored) * opacity + np.float32(orig_rgb) * (1.0 - opacity)
            overlay = np.uint8(np.clip(overlay, 0, 255))
        else:
            overlay = heatmap_colored
            
        return {
            "target_class_idx": target_class_idx,
            "probability": target_prob,
            "heatmap_raw": heatmap_resized,
            "heatmap_colored": heatmap_colored,
            "overlay": overlay
        }
