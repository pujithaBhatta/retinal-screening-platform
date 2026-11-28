"""
agents/report_agent.py -- final human-readable report.
Default: deterministic template (no external dependency). Optional: an LLM may REPHRASE the already-decided
structured facts (never the image; it cannot change probabilities or the verification status). If the LLM is
disabled, the API key is missing, or the call fails, the template report is returned unchanged.
"""
import os
import textwrap
from typing import Dict

from utils.config import CFG

DISCLAIMER = ("This is an AI-assisted screening aid, not a definitive medical diagnosis. Grad-CAM shows model "
              "interpretability evidence, not clinical proof of pathology location. Further professional "
              "ophthalmic evaluation is recommended for any flagged condition.")


def _rule_based_report(q: dict, probs: Dict[str, float], v, gradcam: bool) -> str:
    pl = "\n".join(f"  {CFG.CLASS_NAMES[c]:<36}: {p * 100:5.1f}%" for c, p in sorted(probs.items(), key=lambda kv: -kv[1]))
    det = "\n".join(f"  - {d}" for d in v.detected_conditions) or "  - None above threshold"
    rec = ("Image quality was insufficient for reliable screening. Please recapture the fundus photograph "
           "with better focus/illumination and have it reviewed."
           if v.status.startswith("LOW IMAGE QUALITY") else
           "Further professional ophthalmic evaluation is recommended.")
    return f"""-----------------------------------------
RETINAL SCREENING REPORT
-----------------------------------------

Image Quality:
  Status : {q['status']}
  Score  : {q['score']:.2f}
  (sharpness={q['sharpness']:.2f}, brightness={q['brightness']:.2f}, contrast={q['contrast']:.2f}, field_of_view={q['field_of_view']:.2f})

Predictions (independent per-class probabilities, multi-label):
{pl}

Agentic Verification:
  {v.status}

Detected Conditions (probability >= {CFG.CLASSIFICATION_THRESHOLD:.2f}):
{det}

XAI:
  {"Grad-CAM visualization generated." if gradcam else "Grad-CAM visualization not generated for this run."}

Recommendation:
  {rec}

-----------------------------------------
DISCLAIMER: {DISCLAIMER}
-----------------------------------------"""


def _try_llm(q, probs, v, gradcam):
    if not CFG.USE_LLM_FOR_REPORT:
        return None
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        print("[report_agent] USE_LLM_FOR_REPORT is true but ANTHROPIC_API_KEY is not set; using template report.")
        return None
    try:
        import anthropic
    except ImportError:
        print("[report_agent] 'anthropic' not installed; using template report.")
        return None
    plines = "\n".join(f"{CFG.CLASS_NAMES[c]}: {p * 100:.1f}%" for c, p in probs.items())
    prompt = textwrap.dedent(f"""
        Rephrase these already-computed retinal screening results as a concise 3-5 sentence clinical-style summary.
        Do NOT change, add or omit any probability, condition or status; add no new medical claims; no definitive
        diagnosis; end by recommending professional ophthalmic evaluation.
        Image quality: {q['status']} ({q['score']:.2f})
        Probabilities:\n{plines}
        Detected (>= {CFG.CLASSIFICATION_THRESHOLD:.2f}): {', '.join(v.detected_conditions) or 'None'}
        Verification status: {v.status}
        Grad-CAM generated: {gradcam}""").strip()
    try:
        r = anthropic.Anthropic(api_key=key).messages.create(
            model=CFG.LLM_MODEL, max_tokens=400, messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in r.content if hasattr(b, "text")).strip()
        return text or None
    except Exception as e:
        print(f"[report_agent] LLM call failed ({e}); using template report.")
        return None


class ReportAgent:
    def generate(self, image_quality: dict, probabilities: Dict[str, float], verification,
                 gradcam_generated: bool = False) -> str:
        base = _rule_based_report(image_quality, probabilities, verification, gradcam_generated)
        text = _try_llm(image_quality, probabilities, verification, gradcam_generated)
        if text:
            return (f"{base}\n\nAI-GENERATED NARRATIVE (wording only; facts identical to the report above)\n"
                    f"-----------------------------------------\n{text}\n-----------------------------------------")
        return base
