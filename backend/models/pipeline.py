"""Estimators. Logistic baseline (must be beaten) and a LightGBM meta-classifier.

Per doctrine: start simple. The baseline wraps imputation+scaling in a Pipeline so
those are fit fold-locally (never on the full set). LightGBM handles NaN natively.
"""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def logistic_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
        ]
    )


def gbm_estimator():
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        n_jobs=-1,
        verbose=-1,
    )


def make_estimator(kind: str):
    if kind == "logistic":
        return logistic_pipeline()
    if kind == "gbm":
        return gbm_estimator()
    raise ValueError(f"unknown model kind {kind!r}")
