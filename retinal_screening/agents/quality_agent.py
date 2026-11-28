"""agents/quality_agent.py -- Quality Analysis stage of the agent pipeline (wraps preprocessing/quality.py)."""
from PIL import Image
from preprocessing.quality import assess_quality, QualityResult


class QualityAgent:
    def analyze(self, image: Image.Image) -> QualityResult:
        return assess_quality(image)

    def as_dict(self, r: QualityResult) -> dict:
        return {"score": r.score, "status": r.status, "sharpness": r.sharpness_score,
                "brightness": r.brightness_score, "contrast": r.contrast_score,
                "field_of_view": r.field_of_view_score}
