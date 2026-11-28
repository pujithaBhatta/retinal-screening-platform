"""
app.py -- Streamlit UI.   Run:  streamlit run app.py
Upload -> quality assessment -> hybrid CNN -> probabilities -> Grad-CAM -> agentic verification -> report.
Needs checkpoints/hybrid_model_best.pt (from `python -m training.train`); without it the UI still runs but
clearly warns that predictions come from an UNTRAINED network.
"""
import os
import io
import numpy as np
import torch
import streamlit as st
from PIL import Image, UnidentifiedImageError

from utils.config import CFG
from models.hybrid_model import HybridFusionModel
from preprocessing.transforms import get_inference_transform_with_original
from explainability.gradcam import HybridGradCAM, overlay_heatmap_on_image
from agents.quality_agent import QualityAgent
from agents.verification_agent import VerificationAgent, gradcam_spread_metric
from agents.report_agent import ReportAgent

st.set_page_config(page_title="Retinal Disease Screening", layout="wide")


@st.cache_resource
def load_model():
    device = CFG.get_device()
    model = HybridFusionModel(CFG.NUM_CLASSES, CFG.FUSION_HIDDEN_DIM, CFG.DROPOUT, pretrained=False).to(device)
    path = os.path.join(CFG.MODEL_SAVE_PATH, "hybrid_model_best.pt")
    trained, info = False, {}
    if os.path.exists(path):
        try:
            ck = torch.load(path, map_location=device)
            model.load_state_dict(ck["model_state_dict"])
            trained = True
            info = {"f1": ck.get("best_val_macro_f1"), "phase": ck.get("phase"), "epoch": ck.get("epoch")}
        except Exception as e:
            st.warning(f"Checkpoint found but could not be loaded ({e}); using an untrained network.")
    return model.eval(), device, trained, info


def main():
    st.title("🔬 Agentic AI-Enhanced Hybrid CNN Framework")
    st.subheader("Explainable Multi-Disease Retinal Screening")
    model, device, trained, info = load_model()

    if not trained:
        st.error("⚠️ No trained checkpoint found at "
                 f"`{os.path.join(CFG.MODEL_SAVE_PATH, 'hybrid_model_best.pt')}`. The network has RANDOM weights, "
                 "so the probabilities below are meaningless until you run `python -m training.train`.")
    else:
        st.success(f"Trained hybrid model loaded (val macro-F1 {info['f1']:.4f}, {info['phase']}, epoch {info['epoch']}).")

    up = st.file_uploader("Upload a fundus image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
    if up is None:
        st.info("Upload a retinal fundus photograph to begin.")
        return
    try:
        original = Image.open(io.BytesIO(up.read())).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        st.error(f"Could not read this image ({e}). Please upload a valid JPG/PNG fundus photo.")
        return

    c1, c2 = st.columns(2)
    c1.markdown("### Original image"); c1.image(original, width="stretch")

    qa = QualityAgent(); qr = qa.analyze(original); qd = qa.as_dict(qr)
    c2.markdown("### Image quality")
    color = {"GOOD": "green", "ACCEPTABLE": "orange", "POOR": "red"}[qr.status]
    c2.markdown(f"**Status:** :{color}[{qr.status}] | **Score:** {qr.score:.2f}")
    c2.progress(float(min(max(qr.score, 0.0), 1.0)))
    c2.caption(f"sharpness {qr.sharpness_score:.2f} | brightness {qr.brightness_score:.2f} | "
               f"contrast {qr.contrast_score:.2f} | field of view {qr.field_of_view_score:.2f}")

    tfm, disp = get_inference_transform_with_original()
    x = tfm(original).unsqueeze(0).to(device)
    display_img = disp(original)
    try:
        with torch.no_grad():
            p = torch.sigmoid(model(x))[0].cpu().numpy()   # independent per-disease probabilities
    except torch.cuda.OutOfMemoryError:
        st.error("GPU out of memory during inference."); return
    probs = {c: float(p[i]) for i, c in enumerate(CFG.CLASSES)}

    st.markdown("---\n### Disease probabilities (multi-label)")
    for col, c in zip(st.columns(len(CFG.CLASSES)), CFG.CLASSES):
        col.metric(CFG.CLASS_NAMES[c], f"{probs[c] * 100:.1f}%")
    pred = [CFG.CLASS_NAMES[c] for c, v in probs.items() if v >= CFG.CLASSIFICATION_THRESHOLD]
    st.markdown("**Predicted conditions:** " + (", ".join(pred) if pred else "none above threshold"))

    st.markdown("---\n### Explainability (Grad-CAM)")
    sel = st.selectbox("Condition to explain", CFG.CLASSES, format_func=lambda c: CFG.CLASS_NAMES[c],
                       index=int(np.argmax(p)))
    gc_ok, spread = False, None
    try:
        eng = HybridGradCAM(model)
        cam = eng.generate(x, CFG.CLASSES.index(sel), CFG.IMAGE_SIZE)
        eng.remove_hooks()
        g1, g2 = st.columns(2)
        g1.image(display_img, caption="Preprocessed input", width="stretch")
        g2.image(overlay_heatmap_on_image(display_img, cam["combined"]),
                 caption=f"Grad-CAM: {CFG.CLASS_NAMES[sel]}", width="stretch")
        gc_ok, spread = True, gradcam_spread_metric(cam["combined"])
        st.caption("Grad-CAM shows which regions influenced the model's output. It is model interpretability, "
                   "NOT clinical proof of where pathology is.")
    except Exception as e:
        st.warning(f"Grad-CAM failed: {e}")

    st.markdown("---\n### Agentic AI verification")
    v = VerificationAgent().verify(probs, qr.score, gc_ok, spread)
    {"HIGH CONFIDENCE": st.success, "MODERATE CONFIDENCE": st.info, "UNCERTAIN / REVIEW REQUIRED": st.warning,
     "LOW IMAGE QUALITY / RECAPTURE RECOMMENDED": st.error}[v.status](f"**{v.status}**")
    with st.expander("Reasoning trace (rule-based, auditable)"):
        for line in v.reasoning_trace:
            st.markdown(f"- {line}")

    st.markdown("---\n### Screening report")
    report = ReportAgent().generate(qd, probs, v, gc_ok)
    st.code(report, language=None)
    st.download_button("Download report (.txt)", report, "retinal_screening_report.txt", "text/plain")


if __name__ == "__main__":
    main()
