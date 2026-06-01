"""Persist/load a trained meta-model bundle (base estimator + calibrator + metadata)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib

from .calibrate import Calibrator, proba


@dataclass
class ModelBundle:
    estimator: object
    calibrator: Calibrator
    feature_columns: list[str]
    metadata: dict = field(default_factory=dict)

    def predict_confidence(self, X) -> list[float] | object:
        """Calibrated P(win) in [0,1] for rows of X (columns = feature_columns)."""
        raw = proba(self.estimator, X[self.feature_columns])
        return self.calibrator.transform(raw)

    def save(self, directory: str | Path, name: str = "meta_model") -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"estimator": self.estimator, "calibrator": self.calibrator,
             "feature_columns": self.feature_columns},
            d / f"{name}.joblib",
        )
        (d / f"{name}.meta.json").write_text(json.dumps(self.metadata, indent=2, default=str),
                                             encoding="utf-8")
        return d / f"{name}.joblib"

    @classmethod
    def load(cls, directory: str | Path, name: str = "meta_model") -> ModelBundle:
        d = Path(directory)
        obj = joblib.load(d / f"{name}.joblib")
        meta_path = d / f"{name}.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return cls(obj["estimator"], obj["calibrator"], obj["feature_columns"], meta)
