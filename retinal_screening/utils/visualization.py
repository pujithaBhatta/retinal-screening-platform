"""utils/visualization.py -- plots, always saved to CFG.PLOTS_DIR."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from utils.config import CFG
from utils.metrics import get_roc_curve_data, get_pr_curve_data


def _save(fig, name):
    path = os.path.join(CFG.PLOTS_DIR, name.replace(" ", "_"))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_training_curves(history, tag=""):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(history["train_loss"], label="Train loss"); ax[0].plot(history["val_loss"], label="Val loss")
    ax[0].set(xlabel="Epoch", ylabel="BCE loss", title=f"Loss {tag}"); ax[0].legend(); ax[0].grid(alpha=.3)
    for k, lbl in (("val_macro_f1", "Val macro F1"), ("val_micro_f1", "Val micro F1")):
        if k in history:
            ax[1].plot(history[k], label=lbl)
    ax[1].set(xlabel="Epoch", ylabel="F1", title=f"Validation metrics {tag}"); ax[1].legend(); ax[1].grid(alpha=.3)
    return _save(fig, f"training_curves_{tag}.png")


def plot_roc_curves(y_true, y_prob, class_names, names, tag=""):
    fig, ax = plt.subplots(figsize=(6, 6))
    for c, (fpr, tpr) in get_roc_curve_data(y_true, y_prob, class_names).items():
        ax.plot(fpr, tpr, label=names.get(c, c))
    ax.plot([0, 1], [0, 1], "k--", alpha=.4); ax.set(xlabel="FPR", ylabel="TPR", title=f"ROC {tag}"); ax.legend(fontsize=8)
    return _save(fig, f"roc_curves_{tag}.png")


def plot_pr_curves(y_true, y_prob, class_names, names, tag=""):
    fig, ax = plt.subplots(figsize=(6, 6))
    for c, (p, r) in get_pr_curve_data(y_true, y_prob, class_names).items():
        ax.plot(r, p, label=names.get(c, c))
    ax.set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall {tag}"); ax.legend(fontsize=8)
    return _save(fig, f"pr_curves_{tag}.png")


def plot_confusion_matrices(metrics, names, tag=""):
    pc = metrics["per_class"]
    fig, axes = plt.subplots(1, len(pc), figsize=(3.2 * len(pc), 3))
    axes = np.atleast_1d(axes)
    for ax, (c, v) in zip(axes, pc.items()):
        sns.heatmap(np.array(v["confusion_matrix"]), annot=True, fmt="d", cbar=False, ax=ax, cmap="Blues",
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        ax.set_title(names.get(c, c), fontsize=9)
    return _save(fig, f"confusion_matrices_{tag}.png")


def plot_model_comparison(results):
    keys = ["macro_f1", "micro_f1", "macro_roc_auc", "macro_pr_auc"]
    fig, ax = plt.subplots(figsize=(9, 5)); x = np.arange(len(results))
    for i, k in enumerate(keys):
        ax.bar(x + i * .2, [r[k] for r in results], .2, label=k)
    ax.set_xticks(x + .3); ax.set_xticklabels([r["model"] for r in results]); ax.legend()
    ax.set(ylabel="Score", title="Baselines vs. hybrid")
    return _save(fig, "model_comparison.png")
