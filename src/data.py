from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.io import arff


@dataclass(frozen=True)
class DatasetBundle:
    raw_rows: int
    duplicates_removed: int
    clean_rows: int
    dataframe: pd.DataFrame
    feature_columns: List[str]
    all_feature_columns: List[str]
    X: pd.DataFrame
    y: pd.Series


def _decode_arff_objects(df: pd.DataFrame) -> pd.DataFrame:
    """Decode byte-valued ARFF columns and convert numeric-looking columns."""
    out = df.copy()
    for col in out.select_dtypes(include=[object]).columns:
        out[col] = out[col].apply(lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v)
    return out.apply(pd.to_numeric, errors="coerce")


def load_uci_arff(path: Path) -> pd.DataFrame:
    """Load the UCI Phishing Websites ARFF file as a numeric pandas DataFrame."""
    data, _ = arff.loadarff(path)
    return _decode_arff_objects(pd.DataFrame(data))


def add_engineered_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Create interpretable phishing-summary features from the UCI ternary indicators."""
    if "Result" not in df.columns:
        raise ValueError("Expected target column 'Result' in the dataset.")

    feature_cols = [c for c in df.columns if c != "Result"]
    out = df.copy()

    out["phishing_score"] = (out[feature_cols] == -1).sum(axis=1)
    out["suspicious_count"] = (out[feature_cols] == 0).sum(axis=1)
    out["legitimacy_ratio"] = (out[feature_cols] == 1).sum(axis=1) / len(feature_cols)

    url_cols = [
        c for c in [
            "having_IP_Address", "URL_Length", "Shortining_Service",
            "having_At_Symbol", "double_slash_redirecting", "Prefix_Suffix",
            "HTTPS_token",
        ] if c in out.columns
    ]
    domain_cols = [
        c for c in [
            "age_of_domain", "DNSRecord", "Domain_registeration_length",
            "web_traffic", "Page_Rank", "Google_Index",
        ] if c in out.columns
    ]

    out["url_structure_score"] = out[url_cols].sum(axis=1) if url_cols else 0
    out["domain_trustworthiness"] = out[domain_cols].sum(axis=1) if domain_cols else 0

    engineered = [
        "phishing_score", "suspicious_count", "legitimacy_ratio",
        "url_structure_score", "domain_trustworthiness",
    ]
    return out, feature_cols, feature_cols + engineered


def load_clean_engineered_dataset(path: Path) -> DatasetBundle:
    """Load, remove exact duplicates before splitting, engineer features, and encode phishing as positive."""
    raw = load_uci_arff(path)
    raw_rows = len(raw)
    duplicates_removed = int(raw.duplicated().sum())
    clean = raw.drop_duplicates().reset_index(drop=True)
    engineered, feature_cols, all_cols = add_engineered_features(clean)
    engineered["target"] = (engineered["Result"] == -1).astype(int)
    X = engineered[all_cols]
    y = engineered["target"]
    return DatasetBundle(
        raw_rows=raw_rows,
        duplicates_removed=duplicates_removed,
        clean_rows=len(clean),
        dataframe=engineered,
        feature_columns=feature_cols,
        all_feature_columns=all_cols,
        X=X,
        y=y,
    )
