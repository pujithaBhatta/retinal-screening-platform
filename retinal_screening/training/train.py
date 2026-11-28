"""
training/train.py -- two-phase training of the hybrid model.
  Phase 1: backbones frozen, train fusion head (LEARNING_RATE_HEAD).
  Phase 2: unfreeze last UNFREEZE_LAST_N_BLOCKS blocks of each backbone, small LR (LEARNING_RATE_FINETUNE).
Loss: BCEWithLogitsLoss with per-class pos_weight (imbalance handling). Scheduler + early stopping +
checkpointing all key off validation macro-F1.
Run:  python -m training.train
"""
import os, json, time, copy
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from utils.config import CFG
from utils.metrics import compute_all_metrics, format_metrics_report
from utils.visualization import plot_training_curves
from models.hybrid_model import HybridFusionModel
from training.data_utils import build_dataloaders


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total, probs, labels = 0.0, [], []
    with torch.set_grad_enabled(train):
        for images, y, _ in loader:
            images, y = images.to(device), y.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                optimizer.step()
            total += loss.item() * images.size(0)
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            labels.append(y.detach().cpu().numpy())
    return total / len(loader.dataset), np.concatenate(probs), np.concatenate(labels)


def train_phase(model, loaders, device, epochs, lr, name, history, best):
    opt = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=CFG.WEIGHT_DECAY)
    sched = ReduceLROnPlateau(opt, mode="max", factor=CFG.LR_SCHEDULER_FACTOR, patience=CFG.LR_SCHEDULER_PATIENCE)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(loaders["pos_weight"], device=device))
    bad = 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, _, _ = run_epoch(model, loaders["train_loader"], crit, opt, device, True)
        va_loss, vp, vt = run_epoch(model, loaders["val_loader"], crit, None, device, False)
        m = compute_all_metrics(vt, vp, CFG.CLASSES, CFG.CLASSIFICATION_THRESHOLD)
        sched.step(m["macro_f1"])
        for k, v in (("train_loss", tr_loss), ("val_loss", va_loss), ("val_macro_f1", m["macro_f1"]),
                     ("val_micro_f1", m["micro_f1"])):
            history[k].append(v)
        print(f"[{name}] ep {ep}/{epochs} train={tr_loss:.4f} val={va_loss:.4f} "
              f"macroF1={m['macro_f1']:.4f} microF1={m['micro_f1']:.4f} ({time.time()-t0:.0f}s)")
        if m["macro_f1"] > best["f1"]:
            best.update(f1=m["macro_f1"], state=copy.deepcopy(model.state_dict()), epoch=ep, phase=name)
            bad = 0
            print("  -> new best checkpoint")
        else:
            bad += 1
            if bad >= CFG.EARLY_STOPPING_PATIENCE:
                print(f"  -> early stopping ({name})")
                break


def main():
    CFG.set_seed()
    device = CFG.get_device()
    print(f"Device: {device}")
    loaders = build_dataloaders()
    try:
        model = HybridFusionModel(CFG.NUM_CLASSES, CFG.FUSION_HIDDEN_DIM, CFG.DROPOUT, pretrained=True).to(device)
    except Exception as e:
        raise RuntimeError(f"Could not build model / download ImageNet weights ({e}). Check your internet "
                           f"connection or pre-populate the torch hub cache.") from e
    history = {k: [] for k in ("train_loss", "val_loss", "val_macro_f1", "val_micro_f1")}
    best = {"f1": -1.0, "state": None, "epoch": None, "phase": None}

    print("\nPHASE 1: frozen backbones, training fusion head")
    model.freeze_backbones()
    try:
        train_phase(model, loaders, device, CFG.EPOCHS_HEAD, CFG.LEARNING_RATE_HEAD, "phase1_head", history, best)
        print("\nPHASE 2: fine-tuning last blocks")
        if best["state"] is not None:
            model.load_state_dict(best["state"])
        model.unfreeze_for_finetuning(CFG.UNFREEZE_LAST_N_BLOCKS)
        print(f"trainable params: {model.count_parameters()['trainable']:,}")
        train_phase(model, loaders, device, CFG.EPOCHS_FINETUNE, CFG.LEARNING_RATE_FINETUNE, "phase2_finetune",
                    history, best)
    except torch.cuda.OutOfMemoryError:
        raise RuntimeError("CUDA out of memory. Lower train.BATCH_SIZE in config.yaml (try 16 or 8).")

    if best["state"] is None:
        raise RuntimeError("No checkpoint produced (empty validation loader?).")
    ckpt = os.path.join(CFG.MODEL_SAVE_PATH, "hybrid_model_best.pt")
    torch.save({"model_state_dict": best["state"], "best_val_macro_f1": best["f1"], "epoch": best["epoch"],
                "phase": best["phase"], "classes": CFG.CLASSES, "image_size": CFG.IMAGE_SIZE}, ckpt)
    print(f"\nSaved best model -> {ckpt} (val macroF1={best['f1']:.4f}, {best['phase']} ep {best['epoch']})")

    with open(os.path.join(CFG.RESULTS_DIR, "hybrid_training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(CFG.RESULTS_DIR, "config_used.json"), "w") as f:
        json.dump({k: v for k, v in vars(CFG).items() if not k.startswith("_")}, f, indent=2, default=str)
    plot_training_curves(history, "hybrid")

    model.load_state_dict(best["state"])
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(loaders["pos_weight"], device=device))
    _, tp, tt = run_epoch(model, loaders["test_loader"], crit, None, device, False)
    metrics = compute_all_metrics(tt, tp, CFG.CLASSES, CFG.CLASSIFICATION_THRESHOLD)
    print("\nTEST SET RESULTS (hybrid):\n" + format_metrics_report(metrics, CFG.CLASS_NAMES))
    with open(os.path.join(CFG.RESULTS_DIR, "hybrid_test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    np.save(os.path.join(CFG.PREDICTIONS_DIR, "hybrid_test_probs.npy"), tp)
    np.save(os.path.join(CFG.PREDICTIONS_DIR, "hybrid_test_labels.npy"), tt)
    print("\nNext: python -m training.evaluate  (plots + comparison table)")


if __name__ == "__main__":
    main()
