"""Modelos auxiliares compartidos por distintas etapas del pipeline."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


class SegmentedEnsembleClassifier:
    """Entrena un modelo global y reemplaza segmentos grandes por modelos dedicados."""

    def __init__(
        self,
        estimator_builder: Callable[[], object],
        segment_column: str,
        min_segment_size: int = 1200,
        min_positive: int = 120,
        max_segments: int = 6,
    ) -> None:
        self.estimator_builder = estimator_builder
        self.segment_column = segment_column
        self.min_segment_size = min_segment_size
        self.min_positive = min_positive
        self.max_segments = max_segments

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SegmentedEnsembleClassifier":
        self.global_model_ = self.estimator_builder()
        self.global_model_.fit(X, y)

        summary = (
            pd.DataFrame(
                {
                    "segment": X[self.segment_column].astype("string"),
                    "target": pd.Series(y).astype(int).to_numpy(),
                }
            )
            .groupby("segment", observed=False)
            .agg(size=("target", "size"), positives=("target", "sum"))
            .sort_values(["positives", "size"], ascending=False)
        )
        eligible = summary[
            (summary["size"] >= self.min_segment_size)
            & (summary["positives"] >= self.min_positive)
        ].head(self.max_segments)

        self.segment_models_: dict[str, object] = {}
        self.segment_summary_ = eligible.reset_index().to_dict(orient="records")
        for segment in eligible.index.astype(str):
            mask = X[self.segment_column].astype("string").eq(segment)
            model = self.estimator_builder()
            model.fit(X.loc[mask], y.loc[mask])
            self.segment_models_[segment] = model

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probabilities = self.global_model_.predict_proba(X)
        segment_series = X[self.segment_column].astype("string")
        for segment, model in self.segment_models_.items():
            mask = segment_series.eq(segment)
            if mask.any():
                probabilities[mask.to_numpy()] = model.predict_proba(X.loc[mask])
        return probabilities
