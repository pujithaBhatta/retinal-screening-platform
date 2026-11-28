"""
training/evaluate.py -- full test-set evaluation of the saved hybrid model: metrics, ROC/PR curves,
confusion matrices, and (if baselines were trained) the Model|Macro F1|Micro F1|ROC-AUC|PR-AUC|Params table.
Run:  python -m training.evaluate
"""
import os, json
import torch
import torch.nn as nn

from utils.config import CFG
from utils.metrics import compute_all_metrics, format_metrics_report
from utils.visualization import plot_roc_curves, plot_pr_curves, plot_confusion_matrices, plot_model_comparison
from models.hybrid_model import HybridFusionModel
from training.data_utils import build_dataloaders
from training.train import run_epoch


def load_hybrid_model(device):
    path = os.path.join(CFG.MODEL_SAVE_PATH, "hybrid_model_best.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No trained checkpoint at {path}. Run `python -m training.train` first.")
    ckpt = torch.load(path, map_location=device)
    model = HybridFusionModel(CFG.NUM_CLASSES, CFG.FUSION_HIDDEN_DIM, CFG.DROPOUT, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


def main():
    CFG.set_seed()
    device = CFG.get_device()
    loaders = build_dataloaders()
    model = load_hybrid_model(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(loaders["pos_weight"], device=device))
    _, prob, true = run_epoch(model, loaders["test_loader"], crit, None, device, False)
    m = compute_all_metrics(true, prob, CFG.CLASSES, CFG.CLASSIFICATION_THRESHOLD)
    print(format_metrics_report(m, CFG.CLASS_NAMES))
    with open(os.path.join(CFG.RESULTS_DIR, "hybrid_test_metrics_final.json"), "w") as f:
        json.dump(m, f, indent=2)
    print("Plots:", plot_roc_curves(true, prob, CFG.CLASSES, CFG.CLASS_NAMES, "hybrid"),
          plot_pr_curves(true, prob, CFG.CLASSES, CFG.CLASS_NAMES, "hybrid"),
          plot_confusion_matrices(m, CFG.CLASS_NAMES, "hybrid"), sep="\n  ")

    base = os.path.join(CFG.RESULTS_DIR, "baseline_results.json")
    if os.path.exists(base):
        rows = json.load(open(base)) + [{"model": "vgg16+densenet121 (hybrid)", "macro_f1": m["macro_f1"],
                                          "micro_f1": m["micro_f1"], "macro_roc_auc": m["macro_roc_auc"],
                                          "macro_pr_auc": m["macro_pr_auc"],
                                          "params": model.count_parameters()["total"]}]
        print(f"\n{'Model':<30}{'Macro F1':>10}{'Micro F1':>10}{'ROC-AUC':>10}{'PR-AUC':>10}{'Params':>14}")
        for r in rows:
            print(f"{r['model']:<30}{r['macro_f1']:>10.4f}{r['micro_f1']:>10.4f}{r['macro_roc_auc']:>10.4f}"
                  f"{r['macro_pr_auc']:>10.4f}{r['params']:>14,}")
        json.dump(rows, open(os.path.join(CFG.RESULTS_DIR, "full_comparison_table.json"), "w"), indent=2)
        plot_model_comparison(rows)
    else:
        print("\n[INFO] No baseline results yet. Run `python -m training.train_baseline --model both`.")


if __name__ == "__main__":
    main()
