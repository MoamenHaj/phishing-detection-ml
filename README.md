# Phishing Website Detection - PhishGuard Reproduction and Critical Evaluation

**Student:** Moamen Haj Yousef  
**Student ID:** **212489942**

This repository contains a reproducibility and critical-evaluation project for the Data Science in Cyber final assignment.

The project evaluates the PhishGuard phishing website detection methodology on the UCI Phishing Websites dataset. It does not only reproduce model results; it tests whether the author's claims remain supported after stricter data cleaning, cybersecurity-focused metrics, threshold analysis, and reproducibility fixes.

## Project Links

- **Selected source article:** PhishGuard: A Multi-Layered Ensemble Model for Optimal Phishing Website Detection  
  https://arxiv.org/abs/2409.19825
- **Original GitHub repository:**  
  https://github.com/sultanul-ovi/PhishGuard
- **Dataset source:** UCI Machine Learning Repository - Phishing Websites Dataset  
  https://archive.ics.uci.edu/dataset/327/phishing+websites

## Main Files

- `DataScienceCyberProject.ipynb` - final notebook.
- `PhishGuard_Reproduction_Final_Report.pdf` - final PDF report.
- `PhishGuard_Reproduction_Final_Report.md` - editable report source.
- `Training Dataset.arff` - dataset used by the notebook.
- `data/Training_Dataset.arff` - cleaner folder-structure copy of the same dataset.
- `src/` - modular implementation for data loading, evaluation, models, and pipeline execution.
- `outputs/` - regenerated metrics and figures.
- `outputs/model_metrics_cleaned.csv` - final cleaned-data metrics including PR-AUC.
- `outputs/threshold_analysis_best_model.csv` - detailed threshold sweep from 0.05 to 0.95.
- `outputs/cross_validation_stability.csv` - 5-fold CV stability for LightGBM, XGBoost, and CatBoost.
- `outputs/feature_ablation_cleaned.csv` - preprocessing and feature-engineering ablation.
- `outputs/experiment_metadata.csv` - duplicate-removal and pipeline metadata.
- `quick_test.py` - sanity check for notebook and dataset availability.
- `recompute_metrics_cleaned.py` - regenerates metrics and figures.
- `requirements.txt` - tested dependencies.
- `docs/modern_external_validation.md` - modern external-validation design and completed PhreshPhish test summary.
- `scripts/modern_phreshphish_test.py` - reproduces the modern PhreshPhish external-validation experiment.
- `outputs/modern_phreshphish_external_metrics.csv` - metrics from the modern PhreshPhish test.
- `outputs/modern_phreshphish_confusion_matrix.csv` - confusion matrix from the modern PhreshPhish test.

## What Was Fixed for the Resubmission

1. **Faithfulness to PhishGuard improved**  
   The first submission used Logistic Regression, KNN, and GaussianNB as a compact approximation. This version clearly labels those as compact legacy baselines and adds the PhishGuard-family model set: Random Forest, Gradient Boosting, CatBoost, and XGBoost.

2. **CatBoost added**  
   CatBoost is now included as a standalone model and as part of the PhishGuard-family reproduction.

3. **PR-AUC added**  
   The main metrics now include PR-AUC, which is important when the phishing base rate changes.

4. **Stronger threshold analysis added**  
   The project now sweeps thresholds from 0.05 to 0.95 and reports Precision, Recall, F1, F2, MCC, FP, FN, FPR, and FNR.

5. **Duplicate leakage handled**  
   The raw UCI file contains 5,206 exact duplicate rows, which is 47.09% of the raw dataset. Exact duplicates are removed before splitting.

6. **Repository reproducibility fixed**  
   README file names now match visible files, quick_test.py accepts the correct notebook name, and requirements.txt uses one tested package per line.

7. **Cleaner structure added**  
   A modular `src/` implementation and `outputs/` folder were added while keeping root-level files for simple grading.

8. **Modern external validation completed**  
   A small balanced PhreshPhish external-validation test was added using lexical raw-URL features. The experiment trains on 1,000 modern URLs and tests on 400 modern URLs, reporting Accuracy, Precision, Recall, F1, F2, MCC, ROC-AUC, PR-AUC, and a confusion matrix.

## How to Run


### 1. Create a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:

```bash
python -m venv venv
source venv/bin/activate
```

### 2. Install requirements

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt --timeout 120 --retries 10
```

If installation is interrupted by an `IncompleteRead` or connection error, rerun the same install command or use a more stable internet connection.

### 3. Run the quick sanity test

```bash
python quick_test.py
```

Expected result:

```text
Notebook is valid: DataScienceCyberProject.ipynb
Dataset loaded successfully: 11055 rows, 31 columns.
Quick test passed.
```

### 4. Recompute the final metrics

```bash
python recompute_metrics_cleaned.py
```

This regenerates the main CSV files and figures.

### 4b. Run the modern PhreshPhish external-validation test

```bash
python scripts/modern_phreshphish_test.py
```

If the included `data/modern_phreshphish_train.csv` and `data/modern_phreshphish_test.csv` files are present, the script runs from those local files. If they are missing, it downloads a small balanced sample from Hugging Face using the `datasets` package. Treat all URLs as text only and do not open suspicious URLs manually.

Expected output files:

- `outputs/modern_phreshphish_external_metrics.csv`
- `outputs/modern_phreshphish_confusion_matrix.csv`

Modern external-validation result from the included run:

- Accuracy: **0.8575**
- Precision: **0.8488**
- Recall: **0.8700**
- F1: **0.8593**
- F2: **0.8657**
- MCC: **0.7152**
- ROC-AUC: **0.9202**
- PR-AUC: **0.9263**


### 5. Open the notebook

```bash
jupyter notebook DataScienceCyberProject.ipynb
```

Then use:

```text
Kernel -> Restart Kernel and Run All Cells
```

## Final Cleaned-Data Result

Best standalone model after duplicate removal:

- **LightGBM**
- Accuracy: **0.9504**
- Precision: **0.9581**
- Recall: **0.9454**
- F1: **0.9517**
- F2: **0.9479**
- MCC: **0.9009**
- ROC-AUC: **0.9929**
- PR-AUC: **0.9936**

PhishGuard-family soft-vote reproduction:

- Models: **Random Forest + Gradient Boosting + CatBoost + XGBoost**
- Accuracy: **0.9282**
- Recall: **0.9172**
- F1: **0.9295**
- MCC: **0.8567**
- PR-AUC: **0.9831**

## Main Conclusion

The PhishGuard paper's general idea is valid: optimized machine-learning models can detect phishing websites with strong performance. However, after removing exact duplicates, the best standalone LightGBM model outperforms the PhishGuard-family ensemble reproduction on the cleaned UCI dataset. Therefore, the claim that the full ensemble is automatically superior is only partially supported.
