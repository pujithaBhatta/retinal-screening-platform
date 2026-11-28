"""
agents/verification_agent.py -- Agentic verification layer (runs AFTER the CNN, never replaces it).

A transparent, deterministic RULE ENGINE (works with no LLM/API). It never alters the CNN probabilities.
  Rule 1  image quality gate: score < MIN_IMAGE_QUALITY_FOR_DIAGNOSIS -> LOW IMAGE QUALITY (short-circuits)
  Rule 2  per-class confidence: confident_positive / confident_negative / moderate / uncertain (|p-0.5|<band)
  Rule 3  Grad-CAM availability is logged as corroborating context only; it never changes the decision
  Rule 4  any uncertain class -> UNCERTAIN / REVIEW REQUIRED
          GOOD quality and every class confident -> HIGH CONFIDENCE
          otherwise -> MODERATE CONFIDENCE
Every decision carries a reasoning_trace listing exactly which rules fired.
"""
from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np

from utils.config import CFG

STATUS_HIGH_CONFIDENCE = "HIGH CONFIDENCE"
STATUS_MODERATE_CONFIDENCE = "MODERATE CONFIDENCE"
STATUS_UNCERTAIN = "UNCERTAIN / REVIEW REQUIRED"
STATUS_LOW_QUALITY = "LOW IMAGE QUALITY / RECAPTURE RECOMMENDED"


@dataclass
class VerificationResult:
    status: str
    detected_conditions: List[str]
    per_class_confidence: Dict[str, str]
    reasoning_trace: List[str] = field(default_factory=list)


class VerificationAgent:
    def __init__(self):
        self.high, self.band = CFG.HIGH_CONFIDENCE_THRESHOLD, CFG.UNCERTAINTY_BAND
        self.min_q, self.good_q = CFG.MIN_IMAGE_QUALITY_FOR_DIAGNOSIS, CFG.GOOD_IMAGE_QUALITY
        self.thr = CFG.CLASSIFICATION_THRESHOLD

    def _conf(self, p):
        if abs(p - 0.5) < self.band:
            return "uncertain"
        if p >= self.high:
            return "confident_positive"
        if p <= 1 - self.high:
            return "confident_negative"
        return "moderate"

    def verify(self, probabilities: Dict[str, float], image_quality_score: float,
               gradcam_available: bool = False, gradcam_spread: float = None) -> VerificationResult:
        conf = {c: self._conf(p) for c, p in probabilities.items()}
        detected = [CFG.CLASS_NAMES[c] for c, p in probabilities.items() if p >= self.thr]
        trace = [f"Image quality score {image_quality_score:.3f} (min for screening {self.min_q}, good >= {self.good_q})."]

        if image_quality_score < self.min_q:
            trace.append("Quality below minimum: this overrides prediction confidence -> recapture recommended. "
                         "CNN probabilities are reported unchanged but should not be relied on.")
            return VerificationResult(STATUS_LOW_QUALITY, detected, conf, trace)

        for c, p in probabilities.items():
            trace.append(f"{CFG.CLASS_NAMES[c]}: p={p:.3f} -> {conf[c]}")
        n_unc = sum(v == "uncertain" for v in conf.values())
        n_sure = sum(v in ("confident_positive", "confident_negative") for v in conf.values())
        trace.append(f"{n_unc}/{len(conf)} classes inside uncertainty band (|p-0.5| < {self.band}); "
                     f"{n_sure}/{len(conf)} confidently decided.")
        if gradcam_available:
            s = f"spread={gradcam_spread:.3f}" if gradcam_spread is not None else "spread n/a"
            trace.append(f"Grad-CAM available ({s}); corroborating context only, decision unchanged.")
        else:
            trace.append("Grad-CAM not available for this run.")

        if n_unc > 0:
            status = STATUS_UNCERTAIN
        elif image_quality_score >= self.good_q and n_sure == len(conf):
            status = STATUS_HIGH_CONFIDENCE
        else:
            status = STATUS_MODERATE_CONFIDENCE
        trace.append(f"Decision: {status}.")
        return VerificationResult(status, detected, conf, trace)


def gradcam_spread_metric(cam: np.ndarray) -> float:
    """Fraction of the heatmap above 0.5 activation -- context for the trace only."""
    return float((cam > 0.5).mean())
