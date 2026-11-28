"""utils/metrics.py -- multi-label metrics. Accuracy alone is never reported."""
import numpy as np
from sklearn.metrics import (precision_recall_fscore_support, roc_auc_score, average_precision_score,
                             hamming_loss, jaccard_score, multilabel_confusion_matrix,
                             roc_curve, precision_recall_curve)


def compute_all_metrics(y_true, y_prob, class_names, threshold: float = 0.5):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (y_prob >= threshold).astype(int)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    _, _, micro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
    micro_p, micro_r, _, _ = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
    _, _, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    roc, pr = [], []
    for c in range(y_true.shape[1]):
        if len(np.unique(y_true[:, c])) < 2:      # AUC undefined with a single class present
            roc.append(float("nan")); pr.append(float("nan"))
        else:
            roc.append(float(roc_auc_score(y_true[:, c], y_prob[:, c])))
            pr.append(float(average_precision_score(y_true[:, c], y_prob[:, c])))
    mcm = multilabel_confusion_matrix(y_true, y_pred)   # (C,2,2) = [[TN,FP],[FN,TP]]

    per_class = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                     "support": int(sup[i]), "roc_auc": roc[i], "pr_auc": pr[i],
                     "confusion_matrix": mcm[i].tolist()} for i, c in enumerate(class_names)}
    return {"per_class": per_class, "macro_f1": float(np.mean(f1)), "micro_f1": float(micro_f1),
            "weighted_f1": float(weighted_f1), "micro_precision": float(micro_p),
            "micro_recall": float(micro_r),
            "macro_roc_auc": float(np.nanmean(roc)) if not np.all(np.isnan(roc)) else float("nan"),
            "macro_pr_auc": float(np.nanmean(pr)) if not np.all(np.isnan(pr)) else float("nan"),
            "hamming_loss": float(hamming_loss(y_true, y_pred)),
            "jaccard_samples": float(jaccard_score(y_true, y_pred, average="samples", zero_division=0))}


def get_roc_curve_data(y_true, y_prob, class_names):
    return {c: roc_curve(y_true[:, i], y_prob[:, i])[:2] for i, c in enumerate(class_names)
            if len(np.unique(y_true[:, i])) > 1}


def get_pr_curve_data(y_true, y_prob, class_names):
    return {c: precision_recall_curve(y_true[:, i], y_prob[:, i])[:2] for i, c in enumerate(class_names)
            if len(np.unique(y_true[:, i])) > 1}


def format_metrics_report(m: dict, names: dict) -> str:
    L = ["=" * 72, "MULTI-LABEL CLASSIFICATION METRICS", "=" * 72,
         f"{'Class':<34}{'Prec':>7}{'Rec':>7}{'F1':>7}{'ROC':>9}{'PR-AUC':>9}"]
    for code, v in m["per_class"].items():
        L.append(f"{names.get(code, code):<34}{v['precision']:>7.3f}{v['recall']:>7.3f}{v['f1']:>7.3f}"
                 f"{v['roc_auc']:>9.3f}{v['pr_auc']:>9.3f}")
    L += ["-" * 72, f"Macro F1 {m['macro_f1']:.4f} | Micro F1 {m['micro_f1']:.4f} | Weighted F1 {m['weighted_f1']:.4f}",
          f"Macro ROC-AUC {m['macro_roc_auc']:.4f} | Macro PR-AUC {m['macro_pr_auc']:.4f}",
          f"Hamming loss {m['hamming_loss']:.4f} | Jaccard(samples) {m['jaccard_samples']:.4f}", "=" * 72]
    return "\n".join(L)
