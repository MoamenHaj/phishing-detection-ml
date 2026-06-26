from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFECV, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, fbeta_score, matthews_corrcoef, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler

from .data import DatasetBundle, load_clean_engineered_dataset
from .evaluation import classification_metrics, threshold_sweep
from .models import (
    compact_legacy_models,
    phishguard_family_models,
    standalone_models,
)

RANDOM_SEED = 42


def _predict_proba_positive(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        return (raw - raw.min()) / (raw.max() - raw.min())
    return None


def _fit_evaluate(model, X_train, y_train, X_test, y_test) -> Tuple[Dict[str, float], object]:
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    pred = model.predict(X_test)
    prob = _predict_proba_positive(model, X_test)
    metrics = classification_metrics(y_test, pred, prob)
    metrics["Train_Time_s"] = train_time
    return metrics, model


def build_phishguard_preprocessed_matrices(X_train, X_test, y_train):
    """Approximate the PhishGuard preprocessing chain: scaling, SMOTE, SelectKBest, RFECV, PCA."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=RANDOM_SEED, k_neighbors=5)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

    cv2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=RANDOM_SEED)
    candidate_k = sorted(set([15, 25, X_train.shape[1]]))
    selector_eval = LogisticRegression(max_iter=300, solver="liblinear", random_state=RANDOM_SEED)
    rows = []
    for k in candidate_k:
        selector = SelectKBest(f_classif, k=k)
        X_k = selector.fit_transform(X_train_smote, y_train_smote)
        score = cross_val_score(selector_eval, X_k, y_train_smote, cv=cv2, scoring="f1", n_jobs=1).mean()
        rows.append({"k": k, "cv_f1": score})
    k_df = pd.DataFrame(rows)
    best_k = int(k_df.sort_values("cv_f1", ascending=False).iloc[0]["k"])

    select_k_best = SelectKBest(f_classif, k=best_k)
    X_train_kbest = select_k_best.fit_transform(X_train_smote, y_train_smote)
    X_test_kbest = select_k_best.transform(X_test_scaled)

    rfecv = RFECV(
        LogisticRegression(max_iter=300, solver="liblinear", random_state=RANDOM_SEED),
        step=5,
        cv=cv2,
        scoring="f1",
        n_jobs=1,
        min_features_to_select=max(5, min(10, best_k)),
    )
    X_train_rfecv = rfecv.fit_transform(X_train_kbest, y_train_smote)
    X_test_rfecv = rfecv.transform(X_test_kbest)

    pca = PCA(n_components=0.95, random_state=RANDOM_SEED)
    X_train_pca = pca.fit_transform(X_train_rfecv)
    X_test_pca = pca.transform(X_test_rfecv)

    metadata = {
        "best_k": best_k,
        "rfecv_features": X_train_rfecv.shape[1],
        "pca_components": X_train_pca.shape[1],
        "smote_train_rows": X_train_smote.shape[0],
    }
    matrices = {
        "scaled_smote": (X_train_smote, X_test_scaled, y_train_smote),
        "kbest": (X_train_kbest, X_test_kbest, y_train_smote),
        "rfecv": (X_train_rfecv, X_test_rfecv, y_train_smote),
        "pca": (X_train_pca, X_test_pca, y_train_smote),
    }
    return matrices, metadata


def run_all(root: Path) -> Dict[str, pd.DataFrame]:
    root = Path(root)
    output_dir = root / "outputs"
    output_dir.mkdir(exist_ok=True)

    dataset_path = root / "Training Dataset.arff"
    bundle: DatasetBundle = load_clean_engineered_dataset(dataset_path)
    X_train, X_test, y_train, y_test = train_test_split(
        bundle.X, bundle.y, test_size=0.2, random_state=RANDOM_SEED, stratify=bundle.y
    )

    results: Dict[str, Dict[str, float]] = {}
    trained_models = {}

    for name, model in standalone_models(RANDOM_SEED).items():
        metrics, fitted = _fit_evaluate(model, X_train, y_train, X_test, y_test)
        results[name] = metrics
        trained_models[name] = fitted

    matrices, pg_metadata = build_phishguard_preprocessed_matrices(X_train, X_test, y_train)
    X_train_pca, X_test_pca, y_train_smote = matrices["pca"]

    for name, model in phishguard_family_models(RANDOM_SEED).items():
        metrics, fitted = _fit_evaluate(model, X_train_pca, y_train_smote, X_test_pca, y_test)
        results[name] = metrics
        trained_models[name] = fitted

    # Manual soft-voting ensemble avoids library-specific stacking incompatibilities while
    # preserving the paper's emphasized model family: RF, GB, CatBoost, and XGBoost.
    pg_family_names = ["PG-Random Forest", "PG-Gradient Boosting", "PG-CatBoost", "PG-XGBoost"]
    pg_prob_matrix = np.column_stack([_predict_proba_positive(trained_models[name], X_test_pca) for name in pg_family_names])
    full_pg_prob = pg_prob_matrix.mean(axis=1)
    full_pg_pred = (full_pg_prob >= 0.5).astype(int)
    results["PhishGuard-family Soft Vote (RF+GB+CB+XGB)"] = {
        **classification_metrics(y_test, full_pg_pred, full_pg_prob),
        "Train_Time_s": np.nan,
    }

    compact_results = {}
    for name, model in compact_legacy_models(RANDOM_SEED).items():
        metrics, fitted = _fit_evaluate(model, X_train_pca, y_train_smote, X_test_pca, y_test)
        results[name] = metrics
        compact_results[name] = metrics
        trained_models[name] = fitted

    metrics_df = pd.DataFrame(results).T
    metrics_df.index.name = "Model"
    metrics_df = metrics_df.sort_values(["F1", "MCC"], ascending=False)
    metrics_df.round(4).to_csv(root / "model_metrics_cleaned.csv")
    metrics_df.round(4).to_csv(output_dir / "model_metrics_cleaned.csv")

    # Ablation: show the effect of the preprocessing chain using Logistic Regression for speed and interpretability.
    ablation_matrices = {
        "A: Raw original+engineered features": (X_train, X_test, y_train),
        "B: Standardized + SMOTE": matrices["scaled_smote"],
        "C: + SelectKBest": matrices["kbest"],
        "D: + RFECV": matrices["rfecv"],
        "E: + PCA(95%)": matrices["pca"],
    }
    ablation_rows = []
    for stage, (Xt, Xv, yt) in ablation_matrices.items():
        model = LogisticRegression(max_iter=1000, solver="liblinear", random_state=RANDOM_SEED)
        metrics, _ = _fit_evaluate(model, Xt, yt, Xv, y_test)
        ablation_rows.append({"Stage": stage, "Features/components": Xt.shape[1], **metrics})
    ablation_df = pd.DataFrame(ablation_rows).set_index("Stage")
    ablation_df.round(4).to_csv(root / "feature_ablation_cleaned.csv")
    ablation_df.round(4).to_csv(output_dir / "feature_ablation_cleaned.csv")

    # Stronger threshold analysis for the best standalone deployment candidate.
    best_standalone_name = metrics_df.loc[list(standalone_models(RANDOM_SEED).keys())].sort_values(["F1", "MCC"], ascending=False).index[0]
    best_standalone = trained_models[best_standalone_name]
    best_prob = _predict_proba_positive(best_standalone, X_test)
    threshold_df = threshold_sweep(y_test, best_prob)
    threshold_df.round(4).to_csv(root / "threshold_analysis_best_model.csv", index=False)
    threshold_df.round(4).to_csv(output_dir / "threshold_analysis_best_model.csv", index=False)

    plt.figure(figsize=(9, 6))
    plt.plot(threshold_df["Threshold"], threshold_df["Precision"], label="Precision")
    plt.plot(threshold_df["Threshold"], threshold_df["Recall"], label="Recall")
    plt.plot(threshold_df["Threshold"], threshold_df["F2"], label="F2")
    plt.plot(threshold_df["Threshold"], threshold_df["MCC"], label="MCC")
    plt.xlabel("Decision threshold")
    plt.ylabel("Metric value")
    plt.title(f"Threshold trade-off for {best_standalone_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(root / "threshold_tradeoff.png", dpi=160)
    plt.savefig(output_dir / "threshold_tradeoff.png", dpi=160)
    plt.close()

    # Cross-validation stability for leading deployment candidates. Includes PR-AUC.
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_scoring = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1": "f1",
        "F2": make_scorer(fbeta_score, beta=2),
        "MCC": make_scorer(matthews_corrcoef),
        "ROC-AUC": "roc_auc",
        "PR-AUC": "average_precision",
    }
    cv_rows = []
    cv_candidate_names = ["LightGBM", "XGBoost", "CatBoost"]
    for name in cv_candidate_names:
        fold_metrics = []
        for train_idx, test_idx in cv5.split(bundle.X, bundle.y):
            model = clone(standalone_models(RANDOM_SEED)[name])
            X_tr, X_te = bundle.X.iloc[train_idx], bundle.X.iloc[test_idx]
            y_tr, y_te = bundle.y.iloc[train_idx], bundle.y.iloc[test_idx]
            m, _ = _fit_evaluate(model, X_tr, y_tr, X_te, y_te)
            fold_metrics.append(m)
        fold_df = pd.DataFrame(fold_metrics)
        row = {"Model": name}
        for metric_name in ["Accuracy", "Precision", "Recall", "F1", "F2", "MCC", "ROC-AUC", "PR-AUC"]:
            row[f"{metric_name}_mean"] = fold_df[metric_name].mean()
            row[f"{metric_name}_std"] = fold_df[metric_name].std(ddof=0)
        cv_rows.append(row)
    cv_df = pd.DataFrame(cv_rows).set_index("Model")
    cv_df.round(4).to_csv(root / "cross_validation_stability.csv")
    cv_df.round(4).to_csv(output_dir / "cross_validation_stability.csv")

    # Minimal reproducible metadata.
    metadata = pd.Series(
        {
            "raw_rows": bundle.raw_rows,
            "duplicates_removed": bundle.duplicates_removed,
            "clean_rows": bundle.clean_rows,
            "duplicate_rate": bundle.duplicates_removed / bundle.raw_rows,
            "train_rows_after_split": X_train.shape[0],
            "test_rows_after_split": X_test.shape[0],
            "best_standalone_model": best_standalone_name,
            "best_threshold_by_f2": threshold_df.sort_values("F2", ascending=False).iloc[0]["Threshold"],
            **pg_metadata,
            "phishguard_family_models": "Random Forest, Gradient Boosting, CatBoost, XGBoost",
            "compact_legacy_models": ", ".join(compact_results.keys()),
        }
    )
    metadata.to_csv(root / "experiment_metadata.csv")
    metadata.to_csv(output_dir / "experiment_metadata.csv")

    # Simple model comparison figure.
    plot_cols = ["F1", "F2", "MCC", "ROC-AUC", "PR-AUC"]
    top_plot = metrics_df[plot_cols].head(10)
    ax = top_plot.plot(kind="bar", figsize=(12, 6))
    ax.set_ylim(0.75, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Top model comparison after duplicate removal")
    plt.tight_layout()
    plt.savefig(root / "model_comparison.png", dpi=160)
    plt.savefig(output_dir / "model_comparison.png", dpi=160)
    plt.close()

    return {
        "metrics": metrics_df,
        "ablation": ablation_df,
        "threshold": threshold_df,
        "cv": cv_df,
        "metadata": metadata.to_frame("value"),
    }
