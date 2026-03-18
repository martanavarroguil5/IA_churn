"""Forecast conservador del numero de mantenimientos futuros por cliente."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FIVE_YEAR_FOLLOWUP_DAYS = 1825
MAX_MAINTENANCE_FORECAST_N = 8
RANDOM_STATE = 42
CHURN_PROFILE_COL = "churn_probability_feature"
PROBABLE_ANY_REVISION_THRESHOLD = 0.42
CRITICAL_ANY_REVISION_THRESHOLD = 0.74
EXTREME_CHURN_ANY_REVISION_THRESHOLD = 0.82
IMMINENCE_START_CHURN = 0.20
IMMINENCE_RANGE_CHURN = 0.25
IMMINENCE_DROP = 0.60
MIN_IMMINENCE_FACTOR = 0.45
LOW_CHURN_UPLIFT_MAX_CHURN = 0.20
LOW_CHURN_UPLIFT_STRENGTH = 0.30


@dataclass(frozen=True)
class MaintenanceForecastArtifacts:
    """Artefactos necesarios para reutilizar el modelo de mantenimientos."""

    any_revision_model: Pipeline
    positive_revision_model: Pipeline
    selected_features: list[str]
    categorical_features: list[str]
    numeric_features: list[str]
    metrics: dict[str, float]
    class_distribution: dict[int, int]
    training_rows: int
    target_mean: float
    prediction_shrinkage: float


def _normalise_target(revisions: pd.Series) -> pd.Series:
    target = pd.to_numeric(revisions, errors="coerce").fillna(0).clip(lower=0, upper=MAX_MAINTENANCE_FORECAST_N)
    return target.round().astype(int)


def build_maintenance_training_frame(
    historical_features: pd.DataFrame,
    historical_preprocessed: pd.DataFrame,
    *,
    selected_features: list[str],
) -> pd.DataFrame:
    """Une features y soporte historico para entrenar el forecast de mantenimientos."""

    support_cols = ["registro_id", "customer_id", "revisiones", "followup_days"]
    training = historical_features[["registro_id", "customer_id", *selected_features]].merge(
        historical_preprocessed[support_cols],
        on=["registro_id", "customer_id"],
        how="inner",
        validate="one_to_one",
    )
    training["followup_days"] = pd.to_numeric(training["followup_days"], errors="coerce").fillna(-1)
    training = training[training["followup_days"] >= FIVE_YEAR_FOLLOWUP_DAYS].copy()
    training["n_mantenimientos_objetivo"] = _normalise_target(training["revisiones"])
    return training


def _build_preprocessor(categorical_features: list[str], numeric_features: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_features:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_features,
            )
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _group_alignment_mae(
    features: pd.DataFrame,
    target: pd.Series,
    predictions: pd.Series,
    *,
    group_columns: tuple[str, ...] = ("modelo", "forma_pago", "equipamiento"),
    min_rows: int = 15,
) -> float:
    errors: list[float] = []
    for column in group_columns:
        if column not in features.columns:
            continue
        comparison = pd.DataFrame(
            {
                column: features[column].astype("string"),
                "target": target.to_numpy(),
                "prediction": predictions.to_numpy(),
            }
        )
        grouped = comparison.groupby(column, observed=False).agg(
            rows=("target", "size"),
            target=("target", "mean"),
            prediction=("prediction", "mean"),
        )
        grouped = grouped[grouped["rows"] >= min_rows]
        if grouped.empty:
            continue
        errors.append(float((grouped["target"] - grouped["prediction"]).abs().mean()))
    if not errors:
        return float("nan")
    return float(np.mean(errors))


def _churn_bucket_alignment_mae(
    features: pd.DataFrame,
    target: pd.Series,
    predictions: pd.Series,
    *,
    churn_probability_col: str = "churn_probability_feature",
    n_buckets: int = 5,
) -> float:
    if churn_probability_col not in features.columns:
        return float("nan")
    comparison = pd.DataFrame(
        {
            "target": target.to_numpy(),
            "prediction": predictions.to_numpy(),
            "churn_probability": pd.to_numeric(features[churn_probability_col], errors="coerce"),
        }
    ).dropna(subset=["churn_probability"])
    if comparison.empty:
        return float("nan")
    try:
        comparison["bucket"] = pd.qcut(
            comparison["churn_probability"],
            q=n_buckets,
            duplicates="drop",
        )
    except ValueError:
        return float("nan")
    grouped = comparison.groupby("bucket", observed=False).agg(
        target=("target", "mean"),
        prediction=("prediction", "mean"),
    )
    if grouped.empty:
        return float("nan")
    return float((grouped["target"] - grouped["prediction"]).abs().mean())


def _safe_binary_metric(metric_fn, *args) -> float:
    try:
        return float(metric_fn(*args))
    except ValueError:
        return float("nan")


def _optimal_f1_threshold(target: pd.Series, probability: pd.Series) -> tuple[float, float, float, float, float]:
    target_array = pd.to_numeric(target, errors="coerce").fillna(0).astype("int64").to_numpy()
    probability_array = pd.to_numeric(probability, errors="coerce").fillna(0.0).clip(0.0, 1.0).to_numpy()
    precision, recall, thresholds = precision_recall_curve(target_array, probability_array)
    if len(thresholds) == 0:
        threshold = 0.50
    else:
        precision_trimmed = precision[:-1]
        recall_trimmed = recall[:-1]
        denominator = precision_trimmed + recall_trimmed
        f1_scores = np.divide(
            2 * precision_trimmed * recall_trimmed,
            denominator,
            out=np.zeros_like(precision_trimmed),
            where=denominator > 0,
        )
        best_idx = int(np.nanargmax(f1_scores))
        threshold = float(thresholds[best_idx])
    predictions = (probability_array >= threshold).astype("int64")
    return (
        threshold,
        float(precision_score(target_array, predictions, zero_division=0)),
        float(recall_score(target_array, predictions, zero_division=0)),
        float(f1_score(target_array, predictions, zero_division=0)),
        float(accuracy_score(target_array, predictions)),
    )


def _revision_cap_from_churn(churn_probability: pd.Series) -> pd.Series:
    capped = pd.Series(5.0, index=churn_probability.index, dtype="float64")
    capped = capped.mask(churn_probability.ge(0.15), 4.0)
    capped = capped.mask(churn_probability.ge(0.25), 3.0)
    capped = capped.mask(churn_probability.ge(0.30), 2.0)
    capped = capped.mask(churn_probability.ge(0.45), 1.0)
    return capped


def _cap_expected_revisions_by_churn(
    expected_revisions: pd.Series,
    features: pd.DataFrame,
    *,
    churn_probability_col: str = CHURN_PROFILE_COL,
) -> pd.Series:
    adjusted = expected_revisions.astype("float64").clip(lower=0.0, upper=MAX_MAINTENANCE_FORECAST_N)
    if churn_probability_col not in features.columns:
        return adjusted
    churn_probability = pd.to_numeric(features[churn_probability_col], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    churn_cap = _revision_cap_from_churn(churn_probability)
    adjusted = adjusted.where(adjusted.le(churn_cap), churn_cap)
    return adjusted.clip(lower=0.0, upper=MAX_MAINTENANCE_FORECAST_N)


def _imminence_factor(churn_probability: pd.Series) -> pd.Series:
    factor = pd.Series(1.0, index=churn_probability.index, dtype="float64")
    active_mask = churn_probability.ge(IMMINENCE_START_CHURN)
    scaled = 1.0 - ((churn_probability - IMMINENCE_START_CHURN) / IMMINENCE_RANGE_CHURN) * IMMINENCE_DROP
    factor = factor.mask(active_mask, scaled)
    return factor.clip(lower=MIN_IMMINENCE_FACTOR, upper=1.0)


def _low_churn_uplift_factor(churn_probability: pd.Series) -> pd.Series:
    factor = pd.Series(1.0, index=churn_probability.index, dtype="float64")
    low_mask = churn_probability.lt(LOW_CHURN_UPLIFT_MAX_CHURN)
    scaled = 1.0 + (
        (LOW_CHURN_UPLIFT_MAX_CHURN - churn_probability) / LOW_CHURN_UPLIFT_MAX_CHURN
    ) * LOW_CHURN_UPLIFT_STRENGTH
    factor = factor.mask(low_mask, scaled)
    return factor.clip(lower=1.0, upper=1.0 + LOW_CHURN_UPLIFT_STRENGTH)


def _probable_revision_count(
    expected_revisions: pd.Series,
    any_revision_probability: pd.Series,
    *,
    churn_probability: pd.Series | None = None,
) -> pd.Series:
    threshold = pd.Series(PROBABLE_ANY_REVISION_THRESHOLD, index=expected_revisions.index, dtype="float64")
    probable_cap = pd.Series(5.0, index=expected_revisions.index, dtype="float64")
    if churn_probability is not None:
        threshold = threshold.mask(churn_probability.ge(0.30), CRITICAL_ANY_REVISION_THRESHOLD)
        threshold = threshold.mask(churn_probability.ge(0.40), EXTREME_CHURN_ANY_REVISION_THRESHOLD)
        probable_cap = _revision_cap_from_churn(churn_probability)
    probable = pd.Series(
        np.where(
            any_revision_probability < threshold,
            0,
            np.rint(expected_revisions),
        ),
        index=expected_revisions.index,
        dtype="float64",
    )
    probable = probable.where(probable.le(probable_cap), probable_cap)
    return probable.clip(lower=0.0, upper=MAX_MAINTENANCE_FORECAST_N).astype("int64")


def _build_classifier(categorical_features: list[str], numeric_features: list[str]) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor(categorical_features, numeric_features)),
            (
                "estimator",
                RandomForestClassifier(
                    n_estimators=500,
                    min_samples_leaf=12,
                    max_depth=14,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _build_positive_regressor(categorical_features: list[str], numeric_features: list[str]) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor(categorical_features, numeric_features)),
            (
                "estimator",
                RandomForestRegressor(
                    n_estimators=500,
                    min_samples_leaf=10,
                    max_depth=16,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _predict_expected_components(
    any_revision_model: Pipeline,
    positive_revision_model: Pipeline,
    features: pd.DataFrame,
    *,
    selected_features: list[str],
) -> tuple[pd.Series, pd.Series]:
    model_features = features[selected_features]
    any_revision_probability = pd.Series(
        any_revision_model.predict_proba(model_features)[:, 1],
        index=features.index,
        dtype="float64",
    ).clip(lower=0.0, upper=1.0)
    conditional_positive_revisions = pd.Series(
        positive_revision_model.predict(model_features),
        index=features.index,
        dtype="float64",
    ).clip(lower=1.0, upper=MAX_MAINTENANCE_FORECAST_N)
    expected_revisions = any_revision_probability.mul(conditional_positive_revisions).clip(
        lower=0.0,
        upper=MAX_MAINTENANCE_FORECAST_N,
    )
    expected_revisions = _cap_expected_revisions_by_churn(expected_revisions, features[selected_features])
    churn_probability = pd.to_numeric(features[CHURN_PROFILE_COL], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    expected_revisions = expected_revisions.mul(_imminence_factor(churn_probability)).clip(
        lower=0.0,
        upper=MAX_MAINTENANCE_FORECAST_N,
    )
    expected_revisions = expected_revisions.mul(_low_churn_uplift_factor(churn_probability)).clip(
        lower=0.0,
        upper=MAX_MAINTENANCE_FORECAST_N,
    )
    expected_revisions = _cap_expected_revisions_by_churn(expected_revisions, features[selected_features])
    return any_revision_probability, expected_revisions


def train_maintenance_forecast_model(
    historical_features: pd.DataFrame,
    historical_preprocessed: pd.DataFrame,
    *,
    selected_features: list[str],
    categorical_features: list[str],
) -> MaintenanceForecastArtifacts:
    """Entrena un modelo en dos etapas: probabilidad de revision y n esperado condicionado."""

    training = build_maintenance_training_frame(
        historical_features,
        historical_preprocessed,
        selected_features=selected_features,
    )
    numeric_features = [column for column in selected_features if column not in set(categorical_features)]
    model_features = training[selected_features].copy()
    target = training["n_mantenimientos_objetivo"].copy()
    groups = training["customer_id"].copy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, valid_idx = next(splitter.split(model_features, target, groups))

    train_features = model_features.iloc[train_idx]
    valid_features = model_features.iloc[valid_idx]
    train_target = target.iloc[train_idx]
    valid_target = target.iloc[valid_idx]

    any_revision_model = _build_classifier(categorical_features, numeric_features)
    any_revision_model.fit(train_features, train_target.gt(0).astype("int64"))

    positive_mask = train_target.gt(0)
    positive_revision_model = _build_positive_regressor(categorical_features, numeric_features)
    positive_revision_model.fit(
        train_features.loc[positive_mask],
        train_target.loc[positive_mask],
    )

    valid_any_revision_probability, valid_expected_predictions = _predict_expected_components(
        any_revision_model,
        positive_revision_model,
        valid_features,
        selected_features=selected_features,
    )
    valid_churn_probability = pd.to_numeric(valid_features[CHURN_PROFILE_COL], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    valid_predictions = _probable_revision_count(
        valid_expected_predictions,
        valid_any_revision_probability,
        churn_probability=valid_churn_probability,
    )
    valid_any_revision_target = valid_target.gt(0).astype("int64")
    (
        any_revision_threshold,
        any_revision_precision,
        any_revision_recall,
        any_revision_f1,
        any_revision_accuracy,
    ) = _optimal_f1_threshold(valid_any_revision_target, valid_any_revision_probability)
    target_mean = float(target.mean())
    metrics = {
        "exact_accuracy": float(valid_predictions.eq(valid_target).mean()),
        "balanced_accuracy": float("nan"),
        "weighted_f1": float("nan"),
        "mae_revisions": float(mean_absolute_error(valid_target, valid_predictions)),
        "within_one_revision_rate": float((valid_predictions.sub(valid_target).abs() <= 1).mean()),
        "mae_expected_revisions": float(mean_absolute_error(valid_target, valid_expected_predictions)),
        "within_one_revision_rate_expected": float((valid_expected_predictions.sub(valid_target).abs() <= 1).mean()),
        "mae_structural_revisions": float("nan"),
        "structural_mean_prediction": float("nan"),
        "adjusted_mean_prediction": float(valid_expected_predictions.mean()),
        "group_profile_alignment_mae": _group_alignment_mae(
            valid_features,
            valid_target,
            valid_expected_predictions,
        ),
        "churn_bucket_alignment_mae": _churn_bucket_alignment_mae(
            valid_features,
            valid_target,
            valid_expected_predictions,
        ),
        "five_plus_recall": float(
            (
                (valid_predictions >= 5) & (valid_target >= 5)
            ).sum() / max(int((valid_target >= 5).sum()), 1)
        ),
        "five_plus_precision": float(
            (
                (valid_predictions >= 5) & (valid_target >= 5)
            ).sum() / max(int((valid_predictions >= 5).sum()), 1)
        ),
        "validation_rows": float(len(valid_target)),
        "mean_any_revision_probability": float(valid_any_revision_probability.mean()),
        "any_revision_positive_rate": float(valid_any_revision_target.mean()),
        "any_revision_roc_auc": _safe_binary_metric(
            roc_auc_score,
            valid_any_revision_target,
            valid_any_revision_probability,
        ),
        "any_revision_average_precision": _safe_binary_metric(
            average_precision_score,
            valid_any_revision_target,
            valid_any_revision_probability,
        ),
        "any_revision_brier_score": _safe_binary_metric(
            brier_score_loss,
            valid_any_revision_target,
            valid_any_revision_probability,
        ),
        "any_revision_optimal_threshold": any_revision_threshold,
        "any_revision_precision_at_optimal_threshold": any_revision_precision,
        "any_revision_recall_at_optimal_threshold": any_revision_recall,
        "any_revision_f1_at_optimal_threshold": any_revision_f1,
        "any_revision_accuracy_at_optimal_threshold": any_revision_accuracy,
    }

    final_any_revision_model = _build_classifier(categorical_features, numeric_features)
    final_any_revision_model.fit(model_features, target.gt(0).astype("int64"))
    final_positive_revision_model = _build_positive_regressor(categorical_features, numeric_features)
    final_positive_revision_model.fit(model_features.loc[target.gt(0)], target.loc[target.gt(0)])
    class_distribution = target.value_counts().sort_index().astype(int).to_dict()

    return MaintenanceForecastArtifacts(
        any_revision_model=final_any_revision_model,
        positive_revision_model=final_positive_revision_model,
        selected_features=selected_features,
        categorical_features=categorical_features,
        numeric_features=numeric_features,
        metrics=metrics,
        class_distribution={int(key): int(value) for key, value in class_distribution.items()},
        training_rows=int(len(training)),
        target_mean=target_mean,
        prediction_shrinkage=0.0,
    )


def predict_maintenance_n(
    artifacts: MaintenanceForecastArtifacts,
    features: pd.DataFrame,
) -> pd.Series:
    """Predice el numero esperado de mantenimientos usando el modelo entrenado."""

    _, expected_revisions = _predict_expected_components(
        artifacts.any_revision_model,
        artifacts.positive_revision_model,
        features,
        selected_features=artifacts.selected_features,
    )
    return expected_revisions


def predict_maintenance_forecast(
    artifacts: MaintenanceForecastArtifacts,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Devuelve probabilidad de alguna revision, n esperado y n probable."""

    any_revision_probability, expected_revisions = _predict_expected_components(
        artifacts.any_revision_model,
        artifacts.positive_revision_model,
        features,
        selected_features=artifacts.selected_features,
    )
    churn_probability = pd.to_numeric(features[CHURN_PROFILE_COL], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    probable_revisions = _probable_revision_count(
        expected_revisions,
        any_revision_probability,
        churn_probability=churn_probability,
    )
    return pd.DataFrame(
        {
            "any_revision_probability": any_revision_probability,
            "expected_revisions": expected_revisions,
            "probable_revisions": probable_revisions,
        },
        index=features.index,
    )
