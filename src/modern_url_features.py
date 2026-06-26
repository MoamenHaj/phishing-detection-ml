from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd


@dataclass(frozen=True)
class ModernDatasetColumns:
    url: str = "url"
    label: str = "label"  # 1 = phishing, 0 = legitimate


def extract_lexical_url_features(url: str) -> dict:
    """Extract reproducible lexical features for a modern raw-URL validation dataset."""
    parsed = urlparse(str(url))
    host = parsed.netloc.lower()
    path = parsed.path.lower()
    full = str(url).lower()
    return {
        "url_length": len(full),
        "hostname_length": len(host),
        "path_length": len(path),
        "dot_count": full.count("."),
        "dash_count": full.count("-"),
        "at_count": full.count("@"),
        "question_count": full.count("?"),
        "equals_count": full.count("="),
        "slash_count": full.count("/"),
        "uses_https": int(parsed.scheme == "https"),
        "has_ip_like_host": int(any(part.isdigit() for part in host.split(".")) and host.replace(".", "").isdigit()),
    }


def build_modern_feature_table(csv_path: Path, columns: ModernDatasetColumns = ModernDatasetColumns()) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if columns.url not in df.columns or columns.label not in df.columns:
        raise ValueError(f"Expected columns {columns.url!r} and {columns.label!r} in {csv_path}")
    features = pd.DataFrame([extract_lexical_url_features(u) for u in df[columns.url]])
    features["target"] = df[columns.label].astype(int).values
    return features


if __name__ == "__main__":
    example = Path("data/modern_urls.csv")
    if not example.exists():
        raise SystemExit(
            "Place a modern URL dataset at data/modern_urls.csv with columns url,label. "
            "This script intentionally avoids downloading live phishing URLs automatically."
        )
    out = build_modern_feature_table(example)
    out.to_csv("outputs/modern_url_features.csv", index=False)
    print(out.head())
