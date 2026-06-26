from pathlib import Path

from src.pipeline import run_all


if __name__ == "__main__":
    results = run_all(Path(__file__).resolve().parent)
    print("\n=== Model metrics after duplicate removal ===")
    print(results["metrics"].round(4))
    print("\n=== Best threshold candidates ===")
    print(results["threshold"].sort_values("F2", ascending=False).head(10).round(4))
    print("\nWrote updated CSV files and figures.")
