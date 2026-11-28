"""
explainability/gradcam.py -- Grad-CAM / Grad-CAM++ for BOTH branches of the hybrid model.
A heatmap is computed at each branch's last conv layer (config: gradcam.*_TARGET_LAYER), then averaged.
This is model-interpretability evidence, NOT clinical proof of lesion location.
"""
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image

from utils.config import CFG


def _disable_inplace_relu(module):
    """In-place ReLUs right after a hooked conv break PyTorch full-backward hooks. ReLU(x) is numerically
    identical either way, so switching them off only costs a little memory."""
    for m in module.modules():
        if isinstance(m, torch.nn.ReLU):
            m.inplace = False


def _get_layer(model, dotted):
    mod = model
    for part in dotted.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


class _Hook:
    def __init__(self, layer):
        self.acts = self.grads = None
        self._h = [layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o.detach())),
                   layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0].detach()))]

    def remove(self):
        for h in self._h:
            h.remove()


def _cam(acts, grads, plusplus):
    if plusplus:
        g2, g3 = grads ** 2, grads ** 3
        denom = 2 * g2 + acts.sum(dim=(2, 3), keepdim=True) * g3
        denom = torch.where(denom != 0, denom, torch.full_like(denom, 1e-8))
        weights = ((g2 / denom) * F.relu(grads)).sum(dim=(2, 3))
    else:
        weights = grads.mean(dim=(2, 3))
    cam = F.relu((weights[:, :, None, None] * acts).sum(dim=1)).squeeze(0).cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


class HybridGradCAM:
    def __init__(self, model, method: str = None):
        self.model = model
        self.plusplus = (method or CFG.GRADCAM_METHOD).lower() == "gradcam++"
        _disable_inplace_relu(model)
        self.vgg = _Hook(_get_layer(model.vgg_branch, CFG.VGG_TARGET_LAYER))
        self.dense = _Hook(_get_layer(model.densenet_branch, CFG.DENSENET_TARGET_LAYER))

    def remove_hooks(self):
        self.vgg.remove(); self.dense.remove()

    def generate(self, input_tensor, class_idx: int, image_size: int = None):
        size = image_size or CFG.IMAGE_SIZE
        self.model.zero_grad()
        x = input_tensor.clone().requires_grad_(True)
        self.model(x)[0, class_idx].backward()
        v = cv2.resize(_cam(self.vgg.acts, self.vgg.grads, self.plusplus), (size, size))
        d = cv2.resize(_cam(self.dense.acts, self.dense.grads, self.plusplus), (size, size))
        return {"combined": ((v + d) / 2).astype(np.float32), "vgg": v.astype(np.float32),
                "densenet": d.astype(np.float32)}


def overlay_heatmap_on_image(pil_image, cam, alpha: float = 0.45):
    img = np.array(pil_image.convert("RGB")).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return Image.fromarray((alpha * heat + (1 - alpha) * img).astype(np.uint8))
