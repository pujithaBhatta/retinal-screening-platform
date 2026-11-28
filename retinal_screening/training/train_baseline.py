"""
training/train_baseline.py -- VGG16-alone and DenseNet121-alone baselines, trained with the SAME split,
transforms, loss and two-phase schedule as the hybrid model (fair comparison).
Run:  python -m training.train_baseline --model both   (or vgg16 / densenet121)
"""
import os, json, copy, argparse, time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from utils.config import CFG
from utils.metrics import compute_all_metrics, format_metrics_report
from models.vgg16_model import VGG16Baseline
from models.densenet_model import DenseNet121Baseline
from training.data_utils import build_dataloaders
from training.train import run_epoch

REGISTRY = {"vgg16": VGG16Baseline, "densenet121": DenseNet121Baseline}


def train_one(name, loaders, device):
    print(f"\n{'=' * 60}\nBaseline: {name}\n{'=' * 60}")
    model = REGISTRY[name](CFG.NUM_CLASSES, CFG.DROPOUT, pretrained=True).to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(loaders["pos_weight"], device=device))
    best = {"f1": -1.0, "state": None}

    def phase(epochs, lr, tag):
        opt = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=CFG.WEIGHT_DECAY)
        sched = ReduceLROnPlateau(opt, mode="max", factor=CFG.LR_SCHEDULER_FACTOR, patience=CFG.LR_SCHEDULER_PATIENCE)
        bad = 0
        for ep in range(1, epochs + 1):
            t0 = time.time()
            tl, _, _ = run_epoch(model, loaders["train_loader"], crit, opt, device, True)
            vl, vp, vt = run_epoch(model, loaders["val_loader"], crit, None, device, False)
            m = compute_all_metrics(vt, vp, CFG.CLASSES, CFG.CLASSIFICATION_THRESHOLD)
            sched.step(m["macro_f1"])
            print(f"[{name}/{tag}] ep {ep}/{epochs} train={tl:.4f} val={vl:.4f} macroF1={m['macro_f1']:.4f} ({time.time()-t0:.0f}s)")
            if m["macro_f1"] > best["f1"]:
                best["f1"], best["state"], bad = m["macro_f1"], copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= CFG.EARLY_STOPPING_PATIENCE:
                    print("  -> early stopping")
                    break

    model.backbone.freeze()
    phase(CFG.EPOCHS_HEAD, CFG.LEARNING_RATE_HEAD, "head")
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.backbone.unfreeze_last_n_blocks(CFG.UNFREEZE_LAST_N_BLOCKS)
    phase(CFG.EPOCHS_FINETUNE, CFG.LEARNING_RATE_FINETUNE, "finetune")

    model.load_state_dict(best["state"])
    torch.save({"model_state_dict": best["state"], "best_val_macro_f1": best["f1"], "classes": CFG.CLASSES},
               os.path.join(CFG.MODEL_SAVE_PATH, f"{name}_baseline_best.pt"))
    _, tp, tt = run_epoch(model, loaders["test_loader"], crit, None, device, False)
    m = compute_all_metrics(tt, tp, CFG.CLASSES, CFG.CLASSIFICATION_THRESHOLD)
    print(format_metrics_report(m, CFG.CLASS_NAMES))
    with open(os.path.join(CFG.RESULTS_DIR, f"{name}_baseline_test_metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    return {"model": name, "macro_f1": m["macro_f1"], "micro_f1": m["micro_f1"],
            "macro_roc_auc": m["macro_roc_auc"], "macro_pr_auc": m["macro_pr_auc"],
            "params": sum(p.numel() for p in model.parameters())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["vgg16", "densenet121", "both"], default="both")
    args = ap.parse_args()
    CFG.set_seed()
    device = CFG.get_device()
    print(f"Device: {device}")
    loaders = build_dataloaders()
    names = ["vgg16", "densenet121"] if args.model == "both" else [args.model]
    results = [train_one(n, loaders, device) for n in names]
    out = os.path.join(CFG.RESULTS_DIR, "baseline_results.json")
    if os.path.exists(out):   # keep rows from an earlier single-model run
        old = {r["model"]: r for r in json.load(open(out))}
        old.update({r["model"]: r for r in results})
        results = list(old.values())
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out}. Next: python -m training.evaluate")


if __name__ == "__main__":
    main()
