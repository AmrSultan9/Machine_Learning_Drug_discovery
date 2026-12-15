"""Evaluation helpers: Accuracy, Precision, Recall, F1, ROC-AUC (+ PR-AUC, MCC, balanced accuracy).

The HIV data is ~3.5 % active, so accuracy alone is misleading; ROC-AUC / PR-AUC / F1 are the key scores.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, matthews_corrcoef, balanced_accuracy_score)


def scores(model, X, y, threshold=None):
    """Return metric dict. Uses predict_proba when available, else decision_function."""
    if hasattr(model, "predict_proba"):
        s = model.predict_proba(X)[:, 1]
        thr = 0.5 if threshold is None else threshold
    else:
        s = model.decision_function(X)
        thr = 0.0 if threshold is None else threshold
    pred = (s >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, s),
        "PR-AUC": average_precision_score(y, s),
        "MCC": matthews_corrcoef(y, pred),
        "Balanced Acc": balanced_accuracy_score(y, pred),
    }, s


def best_f1_threshold(y, s):
    """Threshold that maximises F1 (used on out-of-fold scores, never on the test set)."""
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.nanargmax(f1))
    return float(t[i]), float(f1[i])
