"""
preprocessing/quality.py -- classical image-quality assessment (no training needed).
Sharpness (variance of Laplacian), brightness, contrast, usable retinal field of view.
It never makes a diagnostic claim; it only says whether the image is technically adequate.
"""
from dataclasses import dataclass
import numpy as np
import cv2
from PIL import Image

from utils.config import CFG


@dataclass
class QualityResult:
    score: float
    status: str   # GOOD / ACCEPTABLE / POOR
    sharpness_score: float
    brightness_score: float
    contrast_score: float
    field_of_view_score: float
    details: dict


def _sharpness(gray):
    return float(np.clip(1.0 - np.exp(-cv2.Laplacian(gray, cv2.CV_64F).var() / 150.0), 0, 1))


def _brightness(gray):
    m = gray.mean()
    if 80 <= m <= 190:
        return 1.0
    return float(np.clip(m / 80.0 if m < 80 else 1.0 - (m - 190) / 65.0, 0, 1))


def _contrast(gray):
    return float(np.clip(gray.std() / 45.0, 0, 1))


def _fov(gray):
    return float(np.clip((gray > 10).mean() / 0.55, 0, 1))


def assess_quality(image: Image.Image) -> QualityResult:
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    sh, br, ct, fv = _sharpness(gray), _brightness(gray), _contrast(gray), _fov(gray)
    overall = 0.35 * sh + 0.30 * fv + 0.20 * br + 0.15 * ct
    status = ("GOOD" if overall >= CFG.GOOD_IMAGE_QUALITY
              else "ACCEPTABLE" if overall >= CFG.MIN_IMAGE_QUALITY_FOR_DIAGNOSIS else "POOR")
    return QualityResult(round(float(overall), 3), status, round(sh, 3), round(br, 3), round(ct, 3),
                         round(fv, 3), {"mean_intensity": round(float(gray.mean()), 2),
                                        "std_intensity": round(float(gray.std()), 2)})
