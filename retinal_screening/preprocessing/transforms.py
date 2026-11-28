"""
preprocessing/transforms.py -- fundus preprocessing.

Deliberately EXCLUDED: vertical flips and elastic/aggressive warps (they can move or
distort lesions/anatomy unrealistically). Used: black-border crop, horizontal flip,
small rotation, mild zoom/translation, mild brightness/contrast jitter.
"""
import numpy as np
from PIL import Image
from torchvision import transforms

from utils.config import CFG


def _crop_black_border(img: Image.Image) -> Image.Image:
    mask = np.array(img.convert("L")) > 10
    if mask.sum() == 0:
        return img
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    if (r1 - r0) < 10 or (c1 - c0) < 10:
        return img
    return img.crop((c0, r0, c1 + 1, r1 + 1))


def _base(size):
    return [transforms.Lambda(lambda im: im.convert("RGB")),
            transforms.Lambda(_crop_black_border)]


def get_train_transforms():
    s = CFG.IMAGE_SIZE
    return transforms.Compose(_base(s) + [
        transforms.Resize((int(s * 1.15), int(s * 1.15))),
        transforms.RandomResizedCrop(s, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.RandomAffine(0, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(CFG.NORMALIZE_MEAN, CFG.NORMALIZE_STD)])


def get_eval_transforms():
    s = CFG.IMAGE_SIZE
    return transforms.Compose(_base(s) + [
        transforms.Resize((s, s)), transforms.ToTensor(),
        transforms.Normalize(CFG.NORMALIZE_MEAN, CFG.NORMALIZE_STD)])


def get_inference_transform_with_original(size=None):
    """(model transform, un-normalised resized PIL for display)."""
    s = size or CFG.IMAGE_SIZE
    display = transforms.Compose(_base(s) + [transforms.Resize((s, s))])
    return get_eval_transforms(), display
