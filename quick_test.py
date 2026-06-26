from pathlib import Path

import nbformat
import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parent
NOTEBOOK_CANDIDATES = [
    ROOT / "DataScienceCyberProject.ipynb",
    ROOT / "phishing_detection_PhishGuard_fixed.ipynb",
]
DATASET_CANDIDATES = [
    ROOT / "Training Dataset.arff",
    ROOT / "data" / "Training_Dataset.arff",
]


def first_existing(paths):
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of these files exist: " + ", ".join(p.name for p in paths))


def main():
    notebook = first_existing(NOTEBOOK_CANDIDATES)
    dataset = first_existing(DATASET_CANDIDATES)

    nb = nbformat.read(notebook, as_version=4)
    nbformat.validate(nb)
    print(f"Notebook is valid: {notebook.name}")

    data, _ = arff.loadarff(dataset)
    df = pd.DataFrame(data)
    print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns.")

    if "Result" not in df.columns:
        columns_as_text = [str(c) for c in df.columns]
        if "Result" not in columns_as_text:
            raise ValueError("Target column 'Result' was not found.")

    print("Quick test passed.")


if __name__ == "__main__":
    main()
