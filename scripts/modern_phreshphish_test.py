from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from src.modern_url_features import build_modern_feature_table


DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def collect_balanced_sample(split: str, n_per_class: int, output_path: Path) -> None:
    """
    Collect a small balanced sample from PhreshPhish.

    Labels:
    - benign -> 0
    - phish -> 1

    The URLs are treated as text only. Do not visit them manually.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The local modern PhreshPhish CSV files are missing, and the optional "
            "datasets package is not installed. Install requirements.txt or restore "
            "data/modern_phreshphish_train.csv and data/modern_phreshphish_test.csv."
        ) from exc

    dataset = load_dataset(
        "phreshphish/phreshphish",
        split=split,
        streaming=True,
    )

    rows = []
    counts = {"benign": 0, "phish": 0}

    for row in dataset:
        label = str(row.get("label", "")).lower()

        if label not in counts:
            continue

        if counts[label] >= n_per_class:
            continue

        rows.append(
            {
                "url": row["url"],
                "label": 1 if label == "phish" else 0,
                "date": str(row.get("date", "")),
            }
        )
        counts[label] += 1

        if counts["benign"] >= n_per_class and counts["phish"] >= n_per_class:
            break

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_csv(output_path, index=False)

    print(f"Saved {len(df)} rows to {output_path}")
    print(df["label"].value_counts())


def evaluate_modern_dataset() -> None:
    train_csv = DATA_DIR / "modern_phreshphish_train.csv"
    test_csv = DATA_DIR / "modern_phreshphish_test.csv"

    if not train_csv.exists():
        collect_balanced_sample("train", n_per_class=500, output_path=train_csv)

    if not test_csv.exists():
        collect_balanced_sample("test", n_per_class=200, output_path=test_csv)

    train_df = build_modern_feature_table(train_csv)
    test_df = build_modern_feature_table(test_csv)

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]

    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]

    metrics = {
        "dataset": "PhreshPhish small balanced external test",
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "f2": fbeta_score(y_test, y_pred, beta=2, zero_division=0),
        "mcc": matthews_corrcoef(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_score),
        "pr_auc": average_precision_score(y_test, y_score),
    }

    metrics_df = pd.DataFrame([metrics])
    metrics_path = OUTPUT_DIR / "modern_phreshphish_external_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["actual_legitimate", "actual_phishing"],
        columns=["predicted_legitimate", "predicted_phishing"],
    )
    cm_path = OUTPUT_DIR / "modern_phreshphish_confusion_matrix.csv"
    cm_df.to_csv(cm_path)

    print("\nModern external validation metrics:")
    print(metrics_df.T)

    print("\nConfusion matrix:")
    print(cm_df)

    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    evaluate_modern_dataset()