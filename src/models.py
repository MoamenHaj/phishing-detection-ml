from __future__ import annotations

from typing import Dict

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier


def standalone_models(seed: int = 42) -> Dict[str, object]:
    """Strong baseline models used for the cleaned-data comparison."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, solver="liblinear", random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, random_state=seed),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=1,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.08,
            num_leaves=31,
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=150,
            depth=5,
            learning_rate=0.08,
            loss_function="Logloss",
            eval_metric="F1",
            random_seed=seed,
            verbose=False,
            thread_count=1,
            allow_writing_files=False,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=1),
    }


def phishguard_family_models(seed: int = 42) -> Dict[str, object]:
    """Model families emphasized by the PhishGuard paper: RF, GB, CatBoost, and XGBoost."""
    return {
        "PG-Random Forest": RandomForestClassifier(n_estimators=120, random_state=seed, n_jobs=1),
        "PG-Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, random_state=seed),
        "PG-CatBoost": CatBoostClassifier(
            iterations=120,
            depth=5,
            learning_rate=0.08,
            loss_function="Logloss",
            random_seed=seed,
            verbose=False,
            thread_count=1,
            allow_writing_files=False,
        ),
        "PG-XGBoost": xgb.XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=1,
        ),
    }


def compact_legacy_models(seed: int = 42) -> Dict[str, object]:
    """Legacy compact approximation kept for transparent comparison with the first submission."""
    return {
        "Compact PG-Logistic Regression": LogisticRegression(max_iter=1000, solver="liblinear", random_state=seed),
        "Compact PG-KNN": KNeighborsClassifier(n_neighbors=7, n_jobs=1),
        "Compact PG-GaussianNB": GaussianNB(),
    }

