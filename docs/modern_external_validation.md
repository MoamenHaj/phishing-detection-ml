# Modern External Validation

The cleaned UCI Phishing Websites dataset is useful for controlled reproduction, but it is old and does not contain raw URLs, HTML, screenshots, WHOIS history, TLS certificate history, or real collection timestamps. Therefore, cleaned UCI performance alone is not enough to prove real-world deployment quality.

## Completed PhreshPhish test

This repository now includes a completed small modern external-validation experiment using PhreshPhish. The experiment uses:

- 1,000 training URLs: 500 benign and 500 phishing.
- 400 testing URLs: 200 benign and 200 phishing.
- Local cached CSV files in `data/modern_phreshphish_train.csv` and `data/modern_phreshphish_test.csv`.
- Lexical raw-URL features from `src/modern_url_features.py`.
- A Random Forest classifier in `scripts/modern_phreshphish_test.py`.

URLs are treated as text strings only. Do not open suspicious URLs manually.

## Results

| Dataset | Accuracy | Precision | Recall | F1 | F2 | MCC | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PhreshPhish small balanced external test | 0.8575 | 0.8488 | 0.8700 | 0.8593 | 0.8657 | 0.7152 | 0.9202 | 0.9263 |

| Actual / Predicted | Predicted legitimate | Predicted phishing |
|---|---:|---:|
| Actual legitimate | 169 | 31 |
| Actual phishing | 26 | 174 |

## Interpretation

This test is not a direct transfer test of the UCI-trained model because UCI contains pre-extracted indicator features, while PhreshPhish contains raw URLs. Instead, it is a modern external-validation experiment using reproducible lexical URL features. The lower performance compared with the cleaned UCI experiment demonstrates dataset shift and supports the report's conclusion that benchmark results should not be treated as deployment results without external validation.

## How to reproduce

```bash
python scripts/modern_phreshphish_test.py
```

If the local CSV files are present, the script uses them. If they are absent, the script downloads a small balanced sample from Hugging Face using the `datasets` package.
