---
title: "Critical Evaluation and Reproduction of PhishGuard for Phishing Website Detection"
author: "Moamen Haj Yousef - Student ID: 212489942"
date: "June 26, 2026"
geometry: margin=1in
fontsize: 10pt
colorlinks: true
toc: true
toc-depth: 2
---

# Executive Summary

This project critically evaluates and reproduces the PhishGuard phishing website detection approach. The objective is not only to run the proposed method, but also to test whether the original claims remain supported under a stricter, more reproducible methodology.

The central methodological finding is a major duplicate-leakage risk in the UCI Phishing Websites dataset. The raw dataset contains **11,055 rows**, but **5,206 rows are exact duplicates**. These duplicates represent **47.09%** of the raw data. Removing exact duplicates **before** train/test splitting leaves **5,849 unique rows**, which creates a stricter and more realistic evaluation because identical rows cannot appear in both the training and test sets.

After duplicate removal, the best standalone model is **LightGBM**, with Accuracy **0.9504**, Recall **0.9454**, F1 **0.9517**, F2 **0.9479**, MCC **0.9009**, ROC-AUC **0.9929**, and PR-AUC **0.9936**. A more faithful PhishGuard-family reproduction using **Random Forest, Gradient Boosting, CatBoost, and XGBoost** achieves F1 **0.9295** and MCC **0.8567**. Therefore, the broad claim that machine learning can detect phishing websites effectively is supported, but the stronger claim that the PhishGuard ensemble is automatically superior is not fully supported on the cleaned UCI dataset.

This final version also adds CatBoost, PR-AUC, stronger threshold analysis, a modular `src/` implementation, and a completed modern external validation experiment on a small balanced PhreshPhish sample. The PhreshPhish validation reaches Accuracy **0.8575**, Recall **0.8700**, ROC-AUC **0.9202**, and PR-AUC **0.9263**, showing useful external performance but also clear dataset shift compared with the older UCI benchmark.

# 1. Summary of the Source

The selected source is *PhishGuard: A Multi-Layered Ensemble Model for Optimal Phishing Website Detection*. The problem addressed is phishing website detection: identifying malicious websites that imitate legitimate services in order to steal credentials, financial information, or other sensitive data.

Phishing detection is important because a missed phishing page can lead to account takeover, credential theft, fraud, organizational compromise, and malware exposure. In this setting, false negatives are especially costly because they allow a dangerous website to be treated as legitimate.

The PhishGuard paper proposes a multi-layered ensemble pipeline that includes preprocessing, class balancing, feature selection, dimensionality reduction, hyperparameter tuning, and ensemble learning. The model family emphasized by the paper includes **Random Forest, Gradient Boosting, CatBoost, and XGBoost**. The source also discusses techniques such as SMOTE, SelectKBest, RFECV, and PCA.

The reproduction uses the UCI Phishing Websites dataset. It contains pre-extracted website indicators rather than raw URLs or web pages. The features describe properties such as URL length, SSL state, domain registration length, DNS record, web traffic, PageRank, Google indexing, redirects, links, and anchor behavior.

# 2. Critical Evaluation of the Author's Claims

## 2.1 Main claims tested

1. Ensemble learning improves phishing website detection.
2. Feature selection and dimensionality reduction improve performance.
3. The PhishGuard method outperforms traditional models.
4. High accuracy is enough to demonstrate strong phishing detection.

## 2.2 Claim-verdict table

| Claim | Evidence from this project | Verdict |
|---|---|---|
| Machine learning can detect phishing websites effectively. | Several cleaned-data models achieved high F1, MCC, ROC-AUC, and PR-AUC. | Supported. |
| Duplicate-free evaluation still gives strong performance. | LightGBM reached F1 0.9517 and MCC 0.9009 after duplicate removal. | Supported. |
| The PhishGuard-style ensemble is automatically better than simpler models. | LightGBM outperformed the PhishGuard-family soft vote on F1, F2, MCC, ROC-AUC, and PR-AUC. | Not fully supported. |
| Feature selection and PCA always improve performance. | PCA improved the compact logistic-regression pipeline in the ablation, but also reduced interpretability. | Partially supported. |
| Accuracy alone justifies deployment. | Accuracy hides the phishing-specific cost of false negatives and does not show threshold behavior. | Not sufficient. |

The main weakness in the original evaluation is the duplicate-heavy dataset. A naive random split can overestimate performance if duplicate rows appear in both training and test sets. Another limitation is that the UCI dataset is old and pre-engineered. It does not contain raw URLs, HTML content, screenshots, WHOIS history, TLS metadata, or modern timestamps.

# 3. Feature Engineering Analysis

The UCI dataset already contains engineered ternary features with values such as -1, 0, and 1. Therefore, this project does not need one-hot encoding of raw categorical strings. Instead, it adds higher-level cybersecurity summary features that preserve domain meaning.

| Feature | Mathematical meaning | Cybersecurity interpretation |
|---|---|---|
| `phishing_score` | Count of features with value -1. | Counts how many indicators look phishing-like. |
| `suspicious_count` | Count of uncertain or neutral values. | Measures ambiguity and weak signals. |
| `legitimacy_ratio` | Legitimate-looking indicators divided by total indicators. | Approximate trust ratio. |
| `url_structure_score` | Sum over URL-structure indicators. | Captures suspicious URL construction patterns. |
| `domain_trustworthiness` | Sum over domain and reputation indicators. | Summarizes domain age, DNS, traffic, PageRank, and indexing signals. |

## 3.1 Transformation catalogue

| Transformation | Applied? | Reason |
|---|---|---|
| Numeric decoding | Yes | ARFF values are decoded and converted to numeric form. |
| Duplicate removal | Yes | Prevents exact duplicate leakage before train/test split. |
| StandardScaler | Yes, in PhishGuard-style preprocessing | Needed before PCA and useful for linear and distance-based models. |
| SMOTE | Yes, training data only | Balances the training fold without leaking test data. |
| SelectKBest | Yes | Keeps statistically relevant features. |
| RFECV | Yes | Removes weaker features using cross-validated recursive elimination. |
| PCA | Yes | Converts correlated selected features into orthogonal components. |
| Log / Box-Cox | No | Features are discrete ternary indicators, not skewed continuous variables. |
| One-hot encoding | No | Original features are already numeric ordinal indicators. |

## 3.2 Redundancy handling

Redundancy was checked using correlation analysis. Spearman correlation is the main choice because the UCI feature values are ordinal and discrete. Pearson is less suitable because it is designed for linear relationships between continuous variables. Kendall is useful for rank consistency, but is often more conservative. Highly correlated feature pairs suggest overlapping signals. The project handles redundancy through SelectKBest, RFECV, and PCA, while also noting the interpretability cost of PCA.

# 4. Reproducibility and Repository Quality

The final project structure is organized for review and re-execution:

- `DataScienceCyberProject.ipynb` - final executable notebook.
- `README.md` - project description, dataset/source links, and execution instructions.
- `requirements.txt` - one dependency per line, including modern-validation dependencies.
- `quick_test.py` - fast structure and dataset check.
- `recompute_metrics_cleaned.py` - reruns the cleaned UCI experiment.
- `scripts/modern_phreshphish_test.py` - reruns the modern external validation.
- `src/` - modular implementation for data loading, models, evaluation, pipeline logic, and URL features.
- `figures/` - generated visualizations.
- `outputs/` - generated metrics, ablations, threshold analysis, and modern-validation files.
- `data/` - modern PhreshPhish sample files and the copied ARFF dataset.
- `docs/` - additional notes about modern external validation.

The final repository removes the old duplicate notebook, avoids including `venv/`, and separates figures, outputs, scripts, and source code. It also includes the student ID in the README and report.

The project can be tested from a clean virtual environment with:

```bash
python quick_test.py
python recompute_metrics_cleaned.py
python scripts/modern_phreshphish_test.py
```

# 5. Experimental Results on the Cleaned UCI Dataset

All main UCI results use a stratified 80/20 split after exact duplicate removal. Phishing is encoded as the positive class, so Recall means phishing pages caught, while False Negatives mean phishing pages missed.

The full model table is available in `outputs/model_metrics_cleaned.csv`. The most important rows are summarized below.

| Model | Accuracy | Precision | Recall | F1 | F2 | MCC | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.9504 | 0.9581 | 0.9454 | 0.9517 | 0.9479 | 0.9009 | 0.9929 | 0.9936 |
| CatBoost | 0.9479 | 0.9625 | 0.9354 | 0.9488 | 0.9407 | 0.8961 | 0.9920 | 0.9927 |
| XGBoost | 0.9444 | 0.9560 | 0.9354 | 0.9456 | 0.9395 | 0.8891 | 0.9918 | 0.9925 |
| Gradient Boosting | 0.9436 | 0.9529 | 0.9371 | 0.9449 | 0.9402 | 0.8873 | 0.9901 | 0.9910 |
| Random Forest | 0.9376 | 0.9538 | 0.9238 | 0.9386 | 0.9297 | 0.8757 | 0.9851 | 0.9875 |
| Decision Tree | 0.9308 | 0.9252 | 0.9421 | 0.9336 | 0.9386 | 0.8615 | 0.9688 | 0.9603 |
| PhishGuard-family Soft Vote | 0.9282 | 0.9422 | 0.9172 | 0.9295 | 0.9221 | 0.8567 | 0.9813 | 0.9831 |

![Model comparison across main metrics.](figures/model_comparison.png){width=100%}

## 5.1 Cross-validation stability

The leading standalone models were also tested with stratified 5-fold cross-validation. PR-AUC was included because it is especially relevant when phishing prevalence changes.

| Model | Accuracy | Recall | F1 | MCC | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.9518 +/- 0.0062 | 0.9490 +/- 0.0076 | 0.9531 +/- 0.0060 | 0.9036 +/- 0.0125 | 0.9924 | 0.9933 |
| XGBoost | 0.9485 +/- 0.0060 | 0.9427 +/- 0.0032 | 0.9498 +/- 0.0057 | 0.8971 +/- 0.0122 | 0.9910 | 0.9920 |
| CatBoost | 0.9511 +/- 0.0069 | 0.9473 +/- 0.0054 | 0.9524 +/- 0.0066 | 0.9022 +/- 0.0138 | 0.9915 | 0.9924 |

## 5.2 Feature-engineering ablation

This ablation uses Logistic Regression to isolate the effect of preprocessing stages.

| Stage | Features/components | F1 | F2 | MCC | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Raw original + engineered features | 35 | 0.9218 | 0.9190 | 0.8392 | 0.9778 | 0.9798 |
| Standardized + SMOTE | 35 | 0.9224 | 0.9183 | 0.8410 | 0.9778 | 0.9798 |
| + SelectKBest | 35 | 0.9224 | 0.9183 | 0.8410 | 0.9778 | 0.9798 |
| + RFECV | 20 | 0.9208 | 0.9166 | 0.8376 | 0.9766 | 0.9784 |
| + PCA(95%) | 15 | 0.9251 | 0.9224 | 0.8461 | 0.9770 | 0.9790 |

# 6. Evaluation Metrics

The positive class is phishing.

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN). It is useful as a broad measure, but is not enough alone.
- **Precision** = TP / (TP + FP). It measures how many flagged phishing sites are actually phishing.
- **Recall** = TP / (TP + FN). It measures how many phishing sites are caught.
- **F1** = 2PR / (P + R). It balances precision and recall.
- **F2** = 5PR / (4P + R). It gives more weight to recall, which is important because missed phishing pages are dangerous.
- **MCC** = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)). It is a strong binary-classification metric because it considers all confusion-matrix cells.
- **ROC-AUC** measures ranking quality across thresholds.
- **PR-AUC** measures positive-class detection quality and is especially informative when phishing prevalence changes.

# 7. Stronger Threshold Analysis

The default threshold of 0.50 is not necessarily best for cybersecurity. A lower threshold catches more phishing pages, but increases false positives. Therefore, the project sweeps thresholds from 0.05 to 0.95 and compares a security-first threshold against a balanced threshold.

| Selection | Threshold | FP | FN | Precision | Recall | F2 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best F2 - security-first | 0.13 | 75 | 6 | 0.8886 | 0.9901 | 0.9680 | 0.8670 |
| Best MCC - balanced | 0.44 | 28 | 27 | 0.9537 | 0.9553 | 0.9550 | 0.9059 |

![Threshold trade-off for the best model.](figures/threshold_tradeoff.png){width=85%}

Security interpretation: the best F2 threshold is useful when the defender wants to minimize missed phishing pages. The best MCC threshold is better when the deployment must balance missed phishing pages and user disruption.

# 8. Error Analysis

For phishing detection, the most dangerous error is a **False Negative**: a phishing page is classified as legitimate. This can lead to credential theft, account compromise, financial harm, or malware infection. A **False Positive** blocks a legitimate site. This is less dangerous, but it can reduce user trust and productivity.

The threshold analysis shows the practical trade-off. At the security-first threshold, Recall rises to **0.9901**, with only **6** missed phishing examples in the cleaned test split, but with more false positives. At the balanced MCC threshold, the model has fewer false positives but misses more phishing pages.

The likely error patterns are borderline websites with mixed signals. Examples include phishing pages with some legitimate-looking domain features, or legitimate websites that use suspicious URL shortening, unusual redirects, weak reputation signals, or atypical SSL/domain behavior.

# 9. Modern External Validation on PhreshPhish

To address the limitation of testing only on the older UCI Phishing Websites dataset, this final version includes a completed modern external validation experiment using a small balanced sample from the PhreshPhish phishing URL dataset. The experiment uses **1,000 training URLs** and **400 testing URLs**, balanced between benign and phishing examples. URLs were treated only as text strings and were not opened manually.

Because the original UCI dataset contains pre-extracted indicator features rather than raw URLs, this experiment is **not** a direct feature-schema transfer test of the UCI-trained LightGBM model. Instead, it evaluates a lightweight lexical raw-URL feature pipeline on newer phishing data. This is methodologically honest because the old UCI feature schema and modern URL-only data are not identical.

The modern external-validation setup used **1,000 training rows** and **400 test rows** from a balanced PhreshPhish sample. The resulting metrics were:

| Metric | Value |
|---|---:|
| Accuracy | 0.8575 |
| Precision | 0.8488 |
| Recall | 0.8700 |
| F1 | 0.8593 |
| F2 | 0.8657 |
| MCC | 0.7152 |
| ROC-AUC | 0.9202 |
| PR-AUC | 0.9263 |

| Actual / Predicted | Predicted legitimate | Predicted phishing |
|---|---:|---:|
| Actual legitimate | 169 | 31 |
| Actual phishing | 26 | 174 |

The external result strengthens the project because the pipeline was not evaluated only on the cleaned UCI benchmark. At the same time, performance is clearly lower than the cleaned UCI result. This gap is important because it demonstrates dataset shift and supports the main critical conclusion: very high benchmark performance should not automatically be interpreted as real-world deployment performance.

# 10. Summing It Up

| Required point | Summary |
|---|---|
| Problem addressed | Detecting phishing websites that try to steal credentials or sensitive information. |
| Selected source | *PhishGuard: A Multi-Layered Ensemble Model for Optimal Phishing Website Detection*. |
| Dataset | UCI Phishing Websites Dataset, cleaned from 11,055 raw rows to 5,849 unique rows. |
| Methodology | Duplicate removal, EDA, feature engineering, correlation/redundancy analysis, SMOTE, SelectKBest, RFECV, PCA, standalone model comparison, PhishGuard-family reproduction, PR-AUC, threshold analysis, CV stability, error analysis, and modern PhreshPhish validation. |
| Main finding | LightGBM is the strongest cleaned-data standalone model. |
| Author claims supported? | Partially. ML detection is supported; automatic superiority of the ensemble is not fully supported. |
| Recommendation | Use PhishGuard as a useful methodological reference, but do not copy it blindly. Compare strong baselines, check leakage, tune thresholds, and validate on modern data before deployment. |

# 11. Final Conclusion

This final version directly addresses the main weaknesses found during the project review. It distinguishes the compact first-submission approximation from a more faithful PhishGuard-family reproduction, adds CatBoost, adds PR-AUC, performs stronger threshold analysis, improves reproducibility, adds a modular `src/` structure, cleans the repository organization, and completes a small modern PhreshPhish external-validation experiment.

The final conclusion is that the PhishGuard paper is valuable, but its claims are only partially proven by the cleaned UCI experiment. A strong standalone LightGBM model remains better than the reproduced PhishGuard-family ensemble on this cleaned dataset. Therefore, the best scientific conclusion is not that complex ensembles are always necessary, but that phishing detection must be evaluated with leakage checks, cybersecurity-focused metrics, threshold analysis, and external validation before deployment. The PhreshPhish experiment added here is a first modern-data check and demonstrates the expected drop caused by dataset shift.

# References

1. *PhishGuard: A Multi-Layered Ensemble Model for Optimal Phishing Website Detection*, arXiv:2409.19825.
2. UCI Machine Learning Repository: Phishing Websites Dataset.
3. N. V. Chawla et al., "SMOTE: Synthetic Minority Over-sampling Technique."
4. L. Breiman, "Random Forests."
5. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System."
6. L. Prokhorenkova et al., "CatBoost: Unbiased Boosting with Categorical Features."
7. PhreshPhish phishing URL dataset, Hugging Face.
