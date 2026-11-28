# Agentic AI-Enhanced Hybrid CNN Framework for Explainable Multi-Disease Retinal Screening

A runnable PyTorch pipeline for multi-label retinal disease screening on **ODIR-5K**: image-quality assessment →
hybrid **VGG16 + DenseNet121** CNN (feature-level fusion) → **Grad-CAM** → rule-based **Agentic verification** →
human-readable report, with a **Streamlit** UI.

> ⚠️ **Research/educational screening aid — not a medical device.** It never states a diagnosis and always
> recommends professional ophthalmic evaluation.

**Results will be generated after training.** No performance figures are included anywhere in this project;
everything you see after running `training.train` / `training.evaluate` is measured on *your* held-out test split.

## 1. Architecture

```
FUNDUS IMAGE → quality assessment (blur / brightness / contrast / field of view)
             → preprocessing (black-border crop, 224×224, ImageNet normalisation)
        ┌────────────┴────────────┐
      VGG16                  DenseNet121          (ImageNet-pretrained, FC heads removed)
        │ GAP → (B,512)          │ GAP → (B,1024)
        └────────────┬───────────┘
        F_fused = [F_VGG16 ‖ F_DenseNet121]  → (B,1536)
        Dense(1536→512) + ReLU + Dropout → Dense(512→5) → sigmoid → 5 independent probabilities
             → Grad-CAM (both branches) → Agentic verification → report
```

**Sigmoid, not softmax:** ODIR-5K is multi-label (e.g. DR *and* Cataract together). Softmax forces probabilities to
sum to 1 (mutually exclusive classes); sigmoid scores each disease independently. Training uses
`BCEWithLogitsLoss` on raw logits; sigmoid is applied explicitly at inference.

## 2. Structure

```
config.yaml                  ← the ONLY file you must edit (DATASET_ROOT)
app.py                       Streamlit UI
data/            odir_dataset.py (discovery, validation, patient-level split, pos_weight) · dataset.py
preprocessing/   transforms.py · quality.py
models/          vgg16_model.py · densenet_model.py · hybrid_model.py
training/        data_utils.py · train.py · train_baseline.py · evaluate.py
explainability/  gradcam.py
agents/          quality_agent.py · verification_agent.py · report_agent.py
utils/           config.py · metrics.py · visualization.py
checkpoints/  results/       created/filled at runtime
```

## 3. Dataset setup

1. Put ODIR-5K anywhere on disk (images + annotation spreadsheet).
2. Edit `config.yaml`:
   ```yaml
   dataset:
     DATASET_ROOT: "/absolute/path/to/ODIR-5K"      # <--- the one required change
   ```
3. The loader scans that folder recursively: it finds the annotation `.xlsx/.csv` by schema (`ID, Left-Fundus,
   Right-Fundus, N, D, G, C, A, H, M, O`), indexes images by filename, and cross-checks every row. Missing and
   corrupt images are counted and skipped with a warning. If auto-detection picks wrong, set
   `dataset.ANNOTATION_FILE` / `dataset.IMAGE_DIR`.
4. Verify before training: `python -m data.odir_dataset` (prints counts, class distribution, split sizes, pos_weights).

Only N, D, G, C, A are used. Rows whose *only* positive label is H/M/O are dropped (out of scope).

**Splitting:** patient-level (by `ID`) 70/15/15 with a fixed seed, so a patient's left and right eyes never straddle
train/val/test (asserted in code).
**Imbalance:** per-class `pos_weight = n_neg/n_pos` (computed on the training split only) in `BCEWithLogitsLoss`; model
selection and early stopping use validation **macro-F1**, and accuracy is never the headline metric.

## 4. Install

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
CUDA is used automatically if available, otherwise CPU. (First training run downloads ImageNet weights.)

## 5. Train / evaluate / run

```bash
python -m data.odir_dataset                          # sanity-check the dataset
                              # hybrid model, two-phase training
python -m training.train_baseline --model both       # VGG16-alone + DenseNet121-alone (same split/protocol)
python -m training.evaluate                          # metrics, ROC/PR curves, confusion matrices, comparison table
streamlit run app.py                                 # UI
```
Run all commands from the project root. All hyperparameters (`BATCH_SIZE`, `EPOCHS_HEAD`, `EPOCHS_FINETUNE`,
`LEARNING_RATE_*`, `DROPOUT`, `IMAGE_SIZE`, `NUM_WORKERS`, `RANDOM_SEED`, `MODEL_SAVE_PATH`, …) live in `config.yaml`.
If you hit CUDA out-of-memory, lower `BATCH_SIZE`.

**Training:** phase 1 freezes both backbones and trains the fusion head; phase 2 unfreezes the last
`UNFREEZE_LAST_N_BLOCKS` blocks of each backbone at a much smaller learning rate. AdamW, `ReduceLROnPlateau`, early
stopping and best-checkpoint saving all key off validation macro-F1.

**Outputs** (`checkpoints/`, `results/`): weights, `config_used.json`, training history, per-class precision/recall/F1,
macro/micro/weighted F1, ROC-AUC, PR-AUC, Hamming loss, Jaccard, multilabel confusion matrices, ROC/PR/loss plots,
saved test predictions, and `full_comparison_table.json` (Model | Macro F1 | Micro F1 | ROC-AUC | PR-AUC | Params).

## 6. Feature fusion

Each backbone's last feature map is reduced by Global Average Pooling to a flat vector (512-d / 1024-d) *before*
concatenation, so there is no spatial/channel mismatch. The 1536-d fused vector feeds a small trainable head that
learns how to combine the two representations (feature-level fusion, not averaging two independent predictions).

## 7. Agentic verification (`agents/`)

Runs **after** the CNN and never alters its probabilities. It is a deterministic rule engine that works with no LLM or API:

1. **Quality gate** — score below `MIN_IMAGE_QUALITY_FOR_DIAGNOSIS` → `LOW IMAGE QUALITY / RECAPTURE RECOMMENDED`.
2. **Per-class confidence** — confident positive / confident negative / moderate / uncertain (`|p−0.5| < UNCERTAINTY_BAND`).
3. **XAI evidence** — Grad-CAM availability is logged as corroborating context only.
4. **Status** — any uncertain class → `UNCERTAIN / REVIEW REQUIRED`; good quality and all classes confident →
   `HIGH CONFIDENCE`; otherwise `MODERATE CONFIDENCE`.

Every decision includes a reasoning trace of the rules that fired. An **optional** LLM (`agent.USE_LLM_FOR_REPORT: true`
plus `ANTHROPIC_API_KEY`) can rephrase the already-decided structured facts only — never the image, and it cannot
change probabilities or status. If it is off, unconfigured or fails, the template report is used.
The thresholds are sensible defaults, **not clinically validated** cut-offs.

## 8. Grad-CAM

A heatmap is computed at each branch's last conv layer (`features.28` for VGG16, `features.norm5` for DenseNet121) and
averaged; `gradcam++` is selectable in `config.yaml`. In-place ReLUs are switched off first (required for correct
backward hooks; numerically identical). Grad-CAM shows what influenced the model — **not** clinical proof of lesion location.

## 9. Limitations

- Screening aid only; not clinically validated, not for treatment decisions.
- Results depend on your ODIR-5K copy. ODIR is a single-source, moderately sized dataset with label noise and
  severe imbalance; expect weaker performance on rarer classes.
- Both eyes of a patient share one diagnostic label set in some ODIR releases, so per-eye labels can be noisy.
- The quality score is a heuristic (not learned); agent thresholds are untuned defaults.
- Grad-CAM is a coarse (7×7 upsampled) localisation.
- CPU training works but is slow; a GPU is recommended.

## 10. Future work

K-fold cross-validation; EfficientNet/ConvNeXt branches; attention-based fusion; probability calibration (temperature
scaling); per-class threshold tuning on validation data; a learned quality model; external-dataset validation.
