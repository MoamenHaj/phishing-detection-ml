from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_pred, y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Return cybersecurity-focused classification metrics with phishing as the positive class."""
    out: Dict[str, float] = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "F2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }
    if y_prob is not None:
        out["ROC-AUC"] = roc_auc_score(y_true, y_prob)
        out["PR-AUC"] = average_precision_score(y_true, y_prob)
    else:
        out["ROC-AUC"] = np.nan
        out["PR-AUC"] = np.nan
    return out


def threshold_sweep(y_true, y_prob, thresholds: Optional[Iterable[float]] = None) -> pd.DataFrame:
    """Evaluate precision/recall/F2/MCC and FP/FN counts across decision thresholds."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

    rows = []
    for threshold in thresholds:
        pred = (np.asarray(y_prob) >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        row = {
            "Threshold": threshold,
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred, zero_division=0),
            "F1": f1_score(y_true, pred, zero_division=0),
            "F2": fbeta_score(y_true, pred, beta=2, zero_division=0),
            "MCC": matthews_corrcoef(y_true, pred),
            "False_Positive_Rate": fp / (fp + tn) if (fp + tn) else 0.0,
            "False_Negative_Rate": fn / (fn + tp) if (fn + tp) else 0.0,
        }
        rows.append(row)
    return pd.DataFrame(rows)
