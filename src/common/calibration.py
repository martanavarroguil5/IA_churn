"""Helpers de calibracion de probabilidades para modelos de churn."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class LogitPlattCalibrator:
    """Calibra probabilidades preservando el ranking mediante una transformacion logit + Platt."""

    clip_eps: float = 1e-6

    def __post_init__(self) -> None:
        self.model_ = LogisticRegression(max_iter=1000)

    def _to_logit(self, probabilities: np.ndarray) -> np.ndarray:
        probs = np.asarray(probabilities, dtype=float)
        clipped = np.clip(probs, self.clip_eps, 1.0 - self.clip_eps)
        logits = np.log(clipped / (1.0 - clipped))
        return logits.reshape(-1, 1)

    def fit(self, probabilities: np.ndarray, y_true: np.ndarray) -> "LogitPlattCalibrator":
        self.model_.fit(self._to_logit(probabilities), np.asarray(y_true, dtype=int))
        return self

    def predict_proba(self, probabilities: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(self._to_logit(probabilities))[:, 1]


def fit_logit_platt_calibrator(probabilities: np.ndarray, y_true: np.ndarray) -> LogitPlattCalibrator:
    """Ajusta y devuelve un calibrador Platt sobre probabilidades ya estimadas."""

    calibrator = LogitPlattCalibrator()
    calibrator.fit(probabilities, y_true)
    return calibrator
