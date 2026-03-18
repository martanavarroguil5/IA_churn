"""Entrenamiento, comparativa y seleccion del modelo principal de churn."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.common.calibration import fit_logit_platt_calibrator  # noqa: E402
from src.common.business_logic import (  # noqa: E402
    build_business_snapshot,
    build_decile_edges,
    summarise_business_metrics,
)
from src.common.modeling import SegmentedEnsembleClassifier  # noqa: E402
from src.project_paths import (  # noqa: E402
    FEATURE_ENGINEERING_ARTIFACTS_DIR,
    FEATURE_ENGINEERING_TABLES_DIR,
    PREPROCESSING_TABLES_DIR,
    TRAINING_ARTIFACTS_DIR,
    TRAINING_TABLES_DIR,
)

FEATURE_DIR = FEATURE_ENGINEERING_TABLES_DIR
PREPROCESSING_DIR = PREPROCESSING_TABLES_DIR
OUTPUT_DIR = TRAINING_ARTIFACTS_DIR
TABLES_DIR = TRAINING_TABLES_DIR

HISTORICAL_FEATURES_FILE = FEATURE_DIR / "historico_features.csv"
FEATURE_MANIFEST_FILE = FEATURE_ENGINEERING_ARTIFACTS_DIR / "feature_manifest.json"
HISTORICAL_PREPROCESSED_FILE = PREPROCESSING_DIR / "historico_preprocesado.csv"

RANDOM_STATE = 42
HOLDOUT_SIZE = 0.20
N_SPLITS = 4
TARGET_MATURITY_DAYS = 606
ENABLE_FOCUSED_TUNING = os.getenv("CHURN_ENABLE_FOCUSED_TUNING", "1") == "1"
MODEL_SELECTION_THRESHOLDS = np.unique(
    np.concatenate(
        [
            np.arange(0.05, 0.405, 0.01),
            np.array([0.135, 0.195, 0.205]),
        ]
    )
).tolist()


@dataclass
class CandidateModel:
    name: str
    family: str
    estimator_builder: callable


def load_inputs() -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    historical = pd.read_csv(HISTORICAL_FEATURES_FILE)
    manifest = json.loads(FEATURE_MANIFEST_FILE.read_text(encoding="utf-8"))
    historical_support = pd.read_csv(
        HISTORICAL_PREPROCESSED_FILE,
        usecols=[
            "registro_id",
            "customer_id",
            "followup_days",
            "target_mature_400_flag",
            "anio_venta",
            "mes_venta",
            "trimestre_venta",
            "revisiones",
        ],
    )
    historical = historical.merge(
        historical_support,
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )
    historical = historical[historical["target_mature_400_flag"].eq(1)].reset_index(drop=True)
    return historical, manifest, historical_support


def cast_feature_types(df: pd.DataFrame, categorical_features: list[str], numeric_features: list[str]) -> pd.DataFrame:
    typed = df.copy()
    for column in categorical_features:
        typed[column] = typed[column].astype("string").fillna("MISSING")
    for column in numeric_features:
        typed[column] = pd.to_numeric(typed[column], errors="coerce")
    return typed


def build_preprocessor(
    categorical_features: list[str],
    numeric_features: list[str],
    *,
    scale_numeric: bool = False,
) -> ColumnTransformer:
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler(with_mean=False)))
    numeric_pipe = Pipeline(steps=numeric_steps)
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipe, categorical_features),
            ("numeric", numeric_pipe, numeric_features),
        ]
    )


def choose_holdout_split(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    test_size: float = HOLDOUT_SIZE,
    trials: int = 120,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    overall_target_rate = float(y.mean())
    total_groups = groups.nunique()
    best_score = None
    best_split = None
    best_metadata = None

    for seed in range(RANDOM_STATE, RANDOM_STATE + trials):
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, holdout_idx = next(splitter.split(X, y, groups=groups))

        holdout_target = float(y.iloc[holdout_idx].mean())
        holdout_row_share = len(holdout_idx) / len(X)
        holdout_group_share = groups.iloc[holdout_idx].nunique() / total_groups

        score = (
            abs(holdout_row_share - test_size)
            + 2.5 * abs(holdout_target - overall_target_rate)
            + 0.5 * abs(holdout_group_share - test_size)
        )

        if best_score is None or score < best_score:
            best_score = score
            best_split = (train_idx, holdout_idx)
            best_metadata = {
                "random_state": seed,
                "holdout_target_rate": holdout_target,
                "overall_target_rate": overall_target_rate,
                "holdout_row_share": holdout_row_share,
                "holdout_group_share": holdout_group_share,
            }

    assert best_split is not None and best_metadata is not None
    return best_split[0], best_split[1], best_metadata


def choose_out_of_time_year(
    df: pd.DataFrame,
    *,
    min_rows: int = 500,
    min_positive_rate: float = 0.005,
) -> int | None:
    eligible = (
        df.groupby("anio_venta", observed=False)["churn_400"]
        .agg(rows="size", positives="sum", churn_rate="mean")
        .reset_index()
        .sort_values("anio_venta")
    )
    eligible = eligible[
        eligible["rows"].ge(min_rows)
        & eligible["positives"].gt(0)
        & eligible["churn_rate"].ge(min_positive_rate)
    ]
    if eligible.empty:
        return None
    return int(eligible["anio_venta"].max())


def build_logistic_pipeline(
    categorical_features: list[str],
    numeric_features: list[str],
    class_weight: str | None,
) -> Pipeline:
    preprocessor = build_preprocessor(categorical_features, numeric_features, scale_numeric=True)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    solver="liblinear",
                    penalty="l2",
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_tree_pipeline(
    categorical_features: list[str],
    numeric_features: list[str],
    estimator: RandomForestClassifier | ExtraTreesClassifier,
) -> Pipeline:
    preprocessor = build_preprocessor(categorical_features, numeric_features)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def build_calibrated_random_forest_pipeline(
    categorical_features: list[str],
    numeric_features: list[str],
    *,
    n_estimators: int = 250,
    max_depth: int = 12,
    min_samples_leaf: int = 20,
    calibration_method: str = "sigmoid",
) -> CalibratedClassifierCV:
    base_pipeline = build_tree_pipeline(
        categorical_features,
        numeric_features,
        RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    )
    return CalibratedClassifierCV(
        estimator=base_pipeline,
        method=calibration_method,
        cv=3,
    )


def build_xgboost_pipeline(
    categorical_features: list[str],
    numeric_features: list[str],
    *,
    n_estimators: int = 320,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    min_child_weight: int = 8,
    reg_lambda: float = 2.0,
    gamma: float = 0.0,
    scale_pos_weight: float = 9.0,
) -> Pipeline:
    preprocessor = build_preprocessor(categorical_features, numeric_features)
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        scale_pos_weight=scale_pos_weight,
        gamma=gamma,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def build_calibrated_xgboost_pipeline(
    categorical_features: list[str],
    numeric_features: list[str],
    *,
    calibration_method: str = "sigmoid",
) -> CalibratedClassifierCV:
    base_pipeline = build_xgboost_pipeline(
        categorical_features,
        numeric_features,
        n_estimators=360,
        max_depth=4,
        learning_rate=0.045,
        subsample=0.82,
        colsample_bytree=0.82,
        min_child_weight=10,
        reg_lambda=3.0,
        scale_pos_weight=8.0,
    )
    return CalibratedClassifierCV(
        estimator=base_pipeline,
        method=calibration_method,
        cv=3,
    )


def build_catboost_classifier(
    *,
    iterations: int = 220,
    learning_rate: float = 0.06,
    depth: int = 5,
    l2_leaf_reg: float = 10.0,
    min_data_in_leaf: int = 80,
) -> CatBoostClassifier:
    return CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="PRAUC",
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        min_data_in_leaf=min_data_in_leaf,
        random_seed=RANDOM_STATE,
        auto_class_weights="Balanced",
        verbose=False,
        allow_writing_files=False,
    )


def compute_metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float = 0.50) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "precision_at_0_5": float(precision_score(y_true, predictions, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_true, predictions, zero_division=0)),
    }


def fit_and_predict(
    candidate: CandidateModel,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    categorical_features: list[str],
) -> np.ndarray:
    if candidate.family == "sklearn":
        model = candidate.estimator_builder()
        model.fit(X_train, y_train)
        return model.predict_proba(X_valid)[:, 1]

    if candidate.family == "catboost":
        model = candidate.estimator_builder()
        model.fit(
            X_train,
            y_train,
            cat_features=categorical_features,
            eval_set=(X_valid, y_valid),
            use_best_model=True,
            early_stopping_rounds=30,
            verbose=False,
        )
        return model.predict_proba(X_valid)[:, 1]

    raise ValueError(f"Unsupported family: {candidate.family}")


def cross_validate_candidates(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    candidates: list[CandidateModel],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    rows = []
    oof_predictions: dict[str, np.ndarray] = {
        candidate.name: np.full(len(X), np.nan, dtype=float) for candidate in candidates
    }

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y, groups=groups), start=1):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_valid = y.iloc[valid_idx]
        print(f"Fold {fold}/{N_SPLITS}: train={len(train_idx)} valid={len(valid_idx)}")

        for candidate in candidates:
            print(f"  Entrenando {candidate.name}...")
            probabilities = fit_and_predict(
                candidate=candidate,
                X_train=X_train,
                y_train=y_train,
                X_valid=X_valid,
                y_valid=y_valid,
                categorical_features=categorical_features,
            )
            oof_predictions[candidate.name][valid_idx] = probabilities
            metrics = compute_metrics(y_valid, probabilities)
            metrics.update(
                {
                    "model_name": candidate.name,
                    "fold": fold,
                    "n_train": int(len(train_idx)),
                    "n_valid": int(len(valid_idx)),
                    "valid_target_rate": float(y_valid.mean()),
                }
            )
            rows.append(metrics)

    cv_results = pd.DataFrame(rows)
    return cv_results, oof_predictions


def summarize_cv_results(cv_results: pd.DataFrame) -> pd.DataFrame:
    summary = (
        cv_results.groupby("model_name")
        .agg(
            mean_roc_auc=("roc_auc", "mean"),
            std_roc_auc=("roc_auc", "std"),
            mean_average_precision=("average_precision", "mean"),
            std_average_precision=("average_precision", "std"),
            mean_log_loss=("log_loss", "mean"),
            mean_brier_score=("brier_score", "mean"),
            mean_precision_at_0_5=("precision_at_0_5", "mean"),
            mean_recall_at_0_5=("recall_at_0_5", "mean"),
            mean_f1_at_0_5=("f1_at_0_5", "mean"),
        )
        .reset_index()
    )
    summary = summary.sort_values(
        by=["mean_average_precision", "mean_roc_auc", "mean_brier_score"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return summary


def compute_precision_at_k(y_true: pd.Series, probabilities: np.ndarray, share: float) -> float:
    if len(probabilities) == 0:
        return 0.0
    top_n = max(1, int(np.ceil(len(probabilities) * share)))
    order = np.argsort(-probabilities)[:top_n]
    return float(np.asarray(y_true)[order].mean())


def build_precision_at_k_table(
    oof_predictions: dict[str, np.ndarray],
    y_true: pd.Series,
    cv_summary: pd.DataFrame,
    shares: tuple[float, ...] = (0.05, 0.10, 0.20),
    top_n_models: int = 5,
) -> pd.DataFrame:
    selected_models = cv_summary.head(top_n_models)["model_name"].tolist()
    rows = []
    baseline = float(y_true.mean())
    for model_name in selected_models:
        probabilities = oof_predictions[model_name]
        rows.append(
            {
                "model_name": model_name,
                "baseline_precision": baseline,
                **{
                    f"precision_top_{int(share * 100)}": compute_precision_at_k(y_true, probabilities, share)
                    for share in shares
                },
            }
        )
    return pd.DataFrame(rows)


def plot_precision_at_k(precision_table: pd.DataFrame, output_path: Path) -> None:
    if precision_table.empty:
        return

    share_columns = [
        ("precision_top_5", "Top 5%", "#2563eb"),
        ("precision_top_10", "Top 10%", "#f97316"),
        ("precision_top_20", "Top 20%", "#16a34a"),
    ]
    x = np.arange(len(precision_table))
    width = 0.22

    fig, ax = plt.subplots(figsize=(12, 7))
    for idx, (column, label, color) in enumerate(share_columns):
        if column not in precision_table.columns:
            continue
        ax.bar(x + (idx - 1) * width, precision_table[column], width=width, label=label, color=color)

    baseline = float(precision_table["baseline_precision"].iloc[0])
    ax.axhline(baseline, color="#9ca3af", linestyle="--", linewidth=1.8, label="Baseline")
    ax.set_title("Precision@K en validación cruzada", fontsize=18, fontweight="bold")
    ax.set_xlabel("Modelo")
    ax.set_ylabel("Precisión")
    ax.set_xticks(x)
    ax.set_xticklabels(precision_table["model_name"], rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def build_model_selection_table(
    cv_summary: pd.DataFrame,
    oof_predictions: dict[str, np.ndarray],
    record_keys: pd.DataFrame,
    business_base: pd.DataFrame,
    y_true: pd.Series,
) -> pd.DataFrame:
    def compute_temporal_gap_metrics(candidate_df: pd.DataFrame) -> dict[str, float]:
        if "anio_venta" not in candidate_df.columns:
            return {
                "oof_temporal_abs_gap_mean": float("nan"),
                "oof_recent_temporal_abs_gap_mean": float("nan"),
                "oof_recent_temporal_abs_gap_max": float("nan"),
            }

        temporal = (
            candidate_df.dropna(subset=["anio_venta"])
            .groupby("anio_venta", observed=False)
            .agg(
                rows=("churn_400_real", "size"),
                observed_rate=("churn_400_real", "mean"),
                predicted_rate=("oof_probability", "mean"),
            )
            .reset_index()
        )
        temporal = temporal[temporal["rows"] >= 250].copy()
        if temporal.empty:
            return {
                "oof_temporal_abs_gap_mean": float("nan"),
                "oof_recent_temporal_abs_gap_mean": float("nan"),
                "oof_recent_temporal_abs_gap_max": float("nan"),
            }

        temporal["abs_gap"] = (temporal["predicted_rate"] - temporal["observed_rate"]).abs()
        recent = temporal.sort_values("anio_venta").tail(2)
        return {
            "oof_temporal_abs_gap_mean": float(np.average(temporal["abs_gap"], weights=temporal["rows"])),
            "oof_recent_temporal_abs_gap_mean": float(np.average(recent["abs_gap"], weights=recent["rows"])),
            "oof_recent_temporal_abs_gap_max": float(recent["abs_gap"].max()),
        }

    rows = []
    y_true_np = y_true.to_numpy()
    for _, summary_row in cv_summary.iterrows():
        model_name = str(summary_row["model_name"])
        raw_probabilities = np.asarray(oof_predictions[model_name], dtype=float)
        calibrator = fit_logit_platt_calibrator(raw_probabilities, y_true_np)
        calibrated_probabilities = calibrator.predict_proba(raw_probabilities)
        candidate_df = pd.DataFrame(
            {
                "registro_id": record_keys["registro_id"].values,
                "customer_id": record_keys["customer_id"].values,
                "churn_400_real": y_true_np,
                "oof_probability": calibrated_probabilities,
            }
        ).merge(
            business_base,
            on=["registro_id", "customer_id"],
            how="left",
            validate="one_to_one",
        )
        decile_edges = build_decile_edges(candidate_df["oof_probability"])
        temporal_gap_metrics = compute_temporal_gap_metrics(candidate_df)
        threshold_rows = []
        for threshold in MODEL_SELECTION_THRESHOLDS:
            business = summarise_business_metrics(
                build_business_snapshot(
                    candidate_df,
                    probability_col="oof_probability",
                    threshold=float(threshold),
                    decile_edges=decile_edges,
                )
            )
            threshold_rows.append(
                {
                    "threshold": float(threshold),
                    **business,
                }
            )
        threshold_table = pd.DataFrame(threshold_rows)
        best_threshold = threshold_table.sort_values(
            by=[
                "expected_total_value_eur",
                "expected_incremental_margin_total_eur",
                "expected_roi_total_spend",
                "threshold",
            ],
            ascending=[False, False, False, False],
        ).iloc[0]
        rows.append(
            {
                "model_name": model_name,
                "oof_raw_mean_probability": float(np.mean(raw_probabilities)),
                "oof_calibrated_mean_probability": float(np.mean(calibrated_probabilities)),
                "oof_calibrated_brier_score": float(brier_score_loss(y_true_np, calibrated_probabilities)),
                "oof_business_threshold": float(best_threshold["threshold"]),
                "oof_expected_incremental_margin_total_eur": float(
                    best_threshold["expected_incremental_margin_total_eur"]
                ),
                "oof_expected_total_value_eur": float(best_threshold["expected_total_value_eur"]),
                "oof_campaign_active_clients": int(best_threshold["campaign_active_clients"]),
                "oof_expected_roi_total_spend": float(best_threshold["expected_roi_total_spend"]),
                **temporal_gap_metrics,
            }
        )

    selection_table = cv_summary.merge(pd.DataFrame(rows), on="model_name", how="left", validate="one_to_one")
    selection_table = selection_table.sort_values(
        by=[
            "mean_average_precision",
            "oof_expected_total_value_eur",
            "oof_recent_temporal_abs_gap_mean",
            "mean_roc_auc",
            "oof_calibrated_brier_score",
        ],
        ascending=[False, False, True, False, True],
    ).reset_index(drop=True)
    return selection_table


def select_production_model(
    cv_summary: pd.DataFrame,
    selection_table: pd.DataFrame,
    target_rate: float,
) -> tuple[str, str, float]:
    baseline_brier = target_rate * (1 - target_rate)
    ranking_champion = cv_summary.iloc[0]["model_name"]
    best_ap = float(selection_table["mean_average_precision"].max())
    eligible = selection_table[
        (selection_table["mean_average_precision"] >= best_ap * 0.99)
        & (selection_table["oof_expected_total_value_eur"] > 0)
        & (selection_table["oof_calibrated_brier_score"] < baseline_brier)
    ].copy()
    if eligible.empty:
        eligible = selection_table[
            (selection_table["mean_average_precision"] >= best_ap * 0.97)
            & (selection_table["oof_expected_total_value_eur"] > 0)
            & (selection_table["oof_calibrated_brier_score"] < baseline_brier * 1.02)
        ].copy()
    if eligible.empty:
        production_model = ranking_champion
    else:
        production_model = eligible.sort_values(
            by=[
                "oof_expected_total_value_eur",
                "oof_recent_temporal_abs_gap_mean",
                "oof_calibrated_brier_score",
                "oof_expected_incremental_margin_total_eur",
                "mean_average_precision",
                "mean_roc_auc",
                "oof_business_threshold",
            ],
            ascending=[False, True, True, False, False, False, False],
        ).iloc[0]["model_name"]

    return ranking_champion, production_model, float(baseline_brier)


def train_final_model(
    candidate: CandidateModel,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    categorical_features: list[str],
) -> tuple[object, np.ndarray]:
    if candidate.family == "sklearn":
        model = candidate.estimator_builder()
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_holdout)[:, 1]
        return model, probabilities

    if candidate.family == "catboost":
        model = candidate.estimator_builder()
        model.fit(
            X_train,
            y_train,
            cat_features=categorical_features,
            eval_set=(X_holdout, y_holdout),
            use_best_model=True,
            early_stopping_rounds=30,
            verbose=False,
        )
        probabilities = model.predict_proba(X_holdout)[:, 1]
        return model, probabilities

    raise ValueError(f"Unsupported family: {candidate.family}")


def evaluate_out_of_time_split(
    candidate: CandidateModel,
    X: pd.DataFrame,
    y: pd.Series,
    anio_venta: pd.Series,
    record_keys: pd.DataFrame,
    categorical_features: list[str],
    calibrator: object | None = None,
) -> tuple[dict[str, float] | None, pd.DataFrame | None]:
    oot_year = choose_out_of_time_year(pd.DataFrame({"anio_venta": anio_venta, "churn_400": y}))
    if oot_year is None:
        return None, None

    train_mask = anio_venta.astype("Int64") < oot_year
    oot_mask = anio_venta.astype("Int64") == oot_year
    if train_mask.sum() == 0 or oot_mask.sum() == 0 or y.loc[oot_mask].nunique() < 2:
        return None, None

    X_train = X.loc[train_mask].reset_index(drop=True)
    y_train = y.loc[train_mask].reset_index(drop=True)
    X_oot = X.loc[oot_mask].reset_index(drop=True)
    y_oot = y.loc[oot_mask].reset_index(drop=True)

    _, raw_probabilities = train_final_model(
        candidate=candidate,
        X_train=X_train,
        y_train=y_train,
        X_holdout=X_oot,
        y_holdout=y_oot,
        categorical_features=categorical_features,
    )
    probabilities = calibrator.predict_proba(raw_probabilities) if calibrator is not None else raw_probabilities
    metrics = compute_metrics(y_oot, probabilities)
    metrics.update(
        {
            "holdout_year": int(oot_year),
            "train_rows": int(len(X_train)),
            "holdout_rows": int(len(X_oot)),
            "target_rate_train": float(y_train.mean()),
            "target_rate_holdout": float(y_oot.mean()),
        }
    )
    if calibrator is not None:
        metrics["raw_mean_probability"] = float(np.mean(raw_probabilities))
        metrics["calibrated_mean_probability"] = float(np.mean(probabilities))
    prediction_df = pd.DataFrame(
        {
            "registro_id": record_keys.loc[oot_mask, "registro_id"].values,
            "customer_id": record_keys.loc[oot_mask, "customer_id"].values,
            "anio_venta": anio_venta.loc[oot_mask].values,
            "churn_400_real": y_oot.values,
            "churn_probability": probabilities,
        }
    )
    return metrics, prediction_df


def save_best_model(model: object, candidate: CandidateModel) -> dict[str, str]:
    if candidate.family == "catboost":
        model_path = OUTPUT_DIR / "best_model.cbm"
        model.save_model(model_path)
        metadata_path = OUTPUT_DIR / "best_model_metadata.joblib"
        joblib.dump({"model_family": "catboost"}, metadata_path)
        return {"model_path": str(model_path), "metadata_path": str(metadata_path)}

    model_path = OUTPUT_DIR / "best_model.joblib"
    joblib.dump(model, model_path)
    return {"model_path": str(model_path)}


def save_probability_calibrator(calibrator: object) -> str:
    calibrator_path = OUTPUT_DIR / "best_model_probability_calibrator.joblib"
    joblib.dump(calibrator, calibrator_path)
    return str(calibrator_path)


def build_baseline_candidates(categorical_features: list[str], numeric_features: list[str]) -> list[CandidateModel]:
    return [
        CandidateModel(
            name="logistic_regression_ohe_balanced",
            family="sklearn",
            estimator_builder=lambda: build_logistic_pipeline(
                categorical_features,
                numeric_features,
                class_weight="balanced",
            ),
        ),
        CandidateModel(
            name="random_forest_ohe_balanced_deep",
            family="sklearn",
            estimator_builder=lambda: build_tree_pipeline(
                categorical_features,
                numeric_features,
                RandomForestClassifier(
                    n_estimators=450,
                    max_depth=14,
                    min_samples_leaf=12,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ),
        CandidateModel(
            name="random_forest_ohe_calibrated",
            family="sklearn",
            estimator_builder=lambda: build_calibrated_random_forest_pipeline(
                categorical_features,
                numeric_features,
            ),
        ),
        CandidateModel(
            name="extra_trees_ohe_balanced",
            family="sklearn",
            estimator_builder=lambda: build_tree_pipeline(
                categorical_features,
                numeric_features,
                ExtraTreesClassifier(
                    n_estimators=500,
                    max_depth=16,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ),
        CandidateModel(
            name="xgboost_ohe_balanced_base",
            family="sklearn",
            estimator_builder=lambda: build_xgboost_pipeline(
                categorical_features,
                numeric_features,
            ),
        ),
        CandidateModel(
            name="xgboost_ohe_balanced_tuned",
            family="sklearn",
            estimator_builder=lambda: build_xgboost_pipeline(
                categorical_features,
                numeric_features,
                n_estimators=520,
                max_depth=5,
                learning_rate=0.035,
                subsample=0.80,
                colsample_bytree=0.80,
                min_child_weight=12,
                reg_lambda=4.0,
                scale_pos_weight=8.0,
            ),
        ),
        CandidateModel(
            name="xgboost_ohe_calibrated_sigmoid",
            family="sklearn",
            estimator_builder=lambda: build_calibrated_xgboost_pipeline(
                categorical_features,
                numeric_features,
                calibration_method="sigmoid",
            ),
        ),
        CandidateModel(
            name="segmented_xgboost_by_model_group",
            family="sklearn",
            estimator_builder=lambda: SegmentedEnsembleClassifier(
                estimator_builder=lambda: build_xgboost_pipeline(
                    categorical_features,
                    numeric_features,
                    n_estimators=360,
                    max_depth=4,
                    learning_rate=0.040,
                    subsample=0.82,
                    colsample_bytree=0.80,
                    min_child_weight=12,
                    reg_lambda=4.0,
                    scale_pos_weight=8.0,
                ),
                segment_column="modelo_grupo",
                min_segment_size=1200,
                min_positive=140,
                max_segments=6,
            ),
        ),
        CandidateModel(
            name="catboost_balanced",
            family="catboost",
            estimator_builder=lambda: build_catboost_classifier(),
        ),
        CandidateModel(
            name="catboost_balanced_tuned",
            family="catboost",
            estimator_builder=lambda: build_catboost_classifier(
                iterations=320,
                learning_rate=0.045,
                depth=6,
                l2_leaf_reg=12.0,
                min_data_in_leaf=60,
            ),
        ),
    ]


def build_focused_tuning_candidates(
    categorical_features: list[str],
    numeric_features: list[str],
) -> list[CandidateModel]:
    return [
        CandidateModel(
            name="random_forest_ohe_calibrated_sigmoid_deeper",
            family="sklearn",
            estimator_builder=lambda: build_calibrated_random_forest_pipeline(
                categorical_features,
                numeric_features,
                n_estimators=320,
                max_depth=14,
                min_samples_leaf=12,
            ),
        ),
        CandidateModel(
            name="random_forest_ohe_calibrated_sigmoid_conservative",
            family="sklearn",
            estimator_builder=lambda: build_calibrated_random_forest_pipeline(
                categorical_features,
                numeric_features,
                n_estimators=280,
                max_depth=10,
                min_samples_leaf=28,
            ),
        ),
        CandidateModel(
            name="random_forest_ohe_calibrated_isotonic",
            family="sklearn",
            estimator_builder=lambda: build_calibrated_random_forest_pipeline(
                categorical_features,
                numeric_features,
                n_estimators=280,
                max_depth=12,
                min_samples_leaf=20,
                calibration_method="isotonic",
            ),
        ),
        CandidateModel(
            name="xgboost_ohe_balanced_tuned_regularized",
            family="sklearn",
            estimator_builder=lambda: build_xgboost_pipeline(
                categorical_features,
                numeric_features,
                n_estimators=680,
                max_depth=4,
                learning_rate=0.025,
                subsample=0.82,
                colsample_bytree=0.78,
                min_child_weight=16,
                reg_lambda=6.0,
                gamma=0.10,
                scale_pos_weight=8.0,
            ),
        ),
        CandidateModel(
            name="xgboost_ohe_balanced_tuned_deeper",
            family="sklearn",
            estimator_builder=lambda: build_xgboost_pipeline(
                categorical_features,
                numeric_features,
                n_estimators=360,
                max_depth=6,
                learning_rate=0.050,
                subsample=0.78,
                colsample_bytree=0.75,
                min_child_weight=8,
                reg_lambda=3.0,
                gamma=0.05,
                scale_pos_weight=7.5,
            ),
        ),
        CandidateModel(
            name="xgboost_ohe_balanced_tuned_conservative",
            family="sklearn",
            estimator_builder=lambda: build_xgboost_pipeline(
                categorical_features,
                numeric_features,
                n_estimators=440,
                max_depth=4,
                learning_rate=0.040,
                subsample=0.90,
                colsample_bytree=0.85,
                min_child_weight=14,
                reg_lambda=5.0,
                gamma=0.00,
                scale_pos_weight=9.0,
            ),
        ),
        CandidateModel(
            name="catboost_balanced_tuned_regularized",
            family="catboost",
            estimator_builder=lambda: build_catboost_classifier(
                iterations=420,
                learning_rate=0.035,
                depth=5,
                l2_leaf_reg=16.0,
                min_data_in_leaf=100,
            ),
        ),
        CandidateModel(
            name="catboost_balanced_tuned_deeper",
            family="catboost",
            estimator_builder=lambda: build_catboost_classifier(
                iterations=360,
                learning_rate=0.040,
                depth=7,
                l2_leaf_reg=10.0,
                min_data_in_leaf=80,
            ),
        ),
    ]


def build_candidates(categorical_features: list[str], numeric_features: list[str]) -> list[CandidateModel]:
    candidates = build_baseline_candidates(categorical_features, numeric_features)
    if ENABLE_FOCUSED_TUNING:
        candidates.extend(build_focused_tuning_candidates(categorical_features, numeric_features))
    return candidates


def save_outputs(
    cv_results: pd.DataFrame,
    cv_summary: pd.DataFrame,
    model_selection_table: pd.DataFrame,
    precision_at_k: pd.DataFrame,
    holdout_predictions: pd.DataFrame,
    oot_predictions: pd.DataFrame | None,
    training_summary: dict[str, object],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cv_results.to_csv(TABLES_DIR / "cv_results_by_fold.csv", index=False)
    cv_summary.to_csv(TABLES_DIR / "cv_model_comparison.csv", index=False)
    model_selection_table.to_csv(TABLES_DIR / "model_selection_oof.csv", index=False)
    precision_at_k.to_csv(TABLES_DIR / "precision_at_k_cv.csv", index=False)
    holdout_predictions.to_csv(TABLES_DIR / "holdout_predictions.csv", index=False)
    if oot_predictions is not None:
        oot_predictions.to_csv(TABLES_DIR / "oot_holdout_predictions.csv", index=False)
    with open(OUTPUT_DIR / "training_summary.json", "w", encoding="utf-8") as handle:
        json.dump(training_summary, handle, ensure_ascii=False, indent=2)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    historical, manifest, historical_support = load_inputs()

    categorical_features = manifest["categorical_features"]
    numeric_features = manifest["numeric_features"]
    model_features = manifest["selected_features"]

    typed = cast_feature_types(historical, categorical_features, numeric_features)

    X = typed[model_features]
    y = typed["churn_400"].astype(int)
    groups = typed["customer_id"]
    anio_venta = pd.to_numeric(typed["anio_venta"], errors="coerce")
    record_keys = historical[["registro_id", "customer_id"]].reset_index(drop=True)

    train_idx, holdout_idx, holdout_metadata = choose_holdout_split(X, y, groups)

    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    X_holdout = X.iloc[holdout_idx].reset_index(drop=True)
    y_holdout = y.iloc[holdout_idx].reset_index(drop=True)
    business_columns = [
        "registro_id",
        "customer_id",
        "revisiones",
        "anio_venta",
        "mes_venta",
        "trimestre_venta",
        "modelo",
        "mantenimiento_medio_coste",
        "mantenimientos_gratuitos",
        "pvp",
        "margen_eur",
        "encuesta_cliente_zona_taller",
        "lead_compra",
        "financiacion_marca_flag",
        "extension_financiada_flag",
        "origen_online_flag",
        "seguro_bateria_flag",
        "bundle_postventa_score",
        "comision_marca_pct",
        "n_mantenimientos_predicho",
    ]
    available_business_columns = [column for column in business_columns if column in historical.columns]
    business_base = historical.iloc[train_idx][available_business_columns].reset_index(drop=True)
    train_record_keys = historical.iloc[train_idx][["registro_id", "customer_id"]].reset_index(drop=True)

    candidates = build_candidates(categorical_features, numeric_features)
    cv_results, oof_predictions = cross_validate_candidates(
        X=X_train,
        y=y_train,
        groups=groups_train,
        candidates=candidates,
        categorical_features=categorical_features,
    )
    cv_summary = summarize_cv_results(cv_results)
    precision_at_k = build_precision_at_k_table(oof_predictions, y_train, cv_summary)
    plot_precision_at_k(precision_at_k, OUTPUT_DIR / "precision_at_k_cv.png")
    model_selection_table = build_model_selection_table(
        cv_summary=cv_summary,
        oof_predictions=oof_predictions,
        record_keys=train_record_keys,
        business_base=business_base,
        y_true=y_train,
    )
    ranking_champion, best_model_name, baseline_brier = select_production_model(
        cv_summary=cv_summary,
        selection_table=model_selection_table,
        target_rate=float(y_train.mean()),
    )
    best_candidate = next(candidate for candidate in candidates if candidate.name == best_model_name)

    final_model, raw_holdout_probabilities = train_final_model(
        candidate=best_candidate,
        X_train=X_train,
        y_train=y_train,
        X_holdout=X_holdout,
        y_holdout=y_holdout,
        categorical_features=categorical_features,
    )
    raw_oof_probabilities = oof_predictions[best_model_name]
    probability_calibrator = fit_logit_platt_calibrator(raw_oof_probabilities, y_train.to_numpy())
    calibrated_oof_probabilities = probability_calibrator.predict_proba(raw_oof_probabilities)
    holdout_probabilities = probability_calibrator.predict_proba(raw_holdout_probabilities)

    raw_holdout_metrics = compute_metrics(y_holdout, raw_holdout_probabilities)
    holdout_metrics = compute_metrics(y_holdout, holdout_probabilities)
    oot_metrics, oot_predictions = evaluate_out_of_time_split(
        candidate=best_candidate,
        X=X,
        y=y,
        anio_venta=anio_venta,
        record_keys=record_keys,
        categorical_features=categorical_features,
        calibrator=probability_calibrator,
    )
    model_paths = save_best_model(final_model, best_candidate)
    model_paths["probability_calibrator_path"] = save_probability_calibrator(probability_calibrator)

    holdout_predictions = pd.DataFrame(
        {
            "registro_id": historical.iloc[holdout_idx]["registro_id"].values,
            "customer_id": historical.iloc[holdout_idx]["customer_id"].values,
            "churn_400_real": y_holdout.values,
            "churn_probability": holdout_probabilities,
        }
    ).sort_values("churn_probability", ascending=False)

    oof_path = TABLES_DIR / f"{best_model_name}_oof_predictions.csv"
    pd.DataFrame(
        {
            "registro_id": historical.iloc[train_idx]["registro_id"].values,
            "customer_id": historical.iloc[train_idx]["customer_id"].values,
            "churn_400_real": y_train.values,
            "oof_probability": calibrated_oof_probabilities,
        }
    ).to_csv(oof_path, index=False)

    artifacts = {
        "best_model_name": best_model_name,
        "ranking_champion_model": ranking_champion,
        "focused_tuning_enabled": ENABLE_FOCUSED_TUNING,
        "best_model_family": best_candidate.family,
        "feature_source": str(HISTORICAL_FEATURES_FILE),
        "historical_support_source": str(HISTORICAL_PREPROCESSED_FILE),
        "feature_manifest": str(FEATURE_MANIFEST_FILE),
        "model_features": model_features,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "group_column": "customer_id",
        "target_column": "churn_400",
        "target_maturity_days": TARGET_MATURITY_DAYS,
        "holdout_metadata": holdout_metadata,
        "cv_summary_table": cv_summary.to_dict(orient="records"),
        "model_selection_table": model_selection_table.to_dict(orient="records"),
        "baseline_brier": baseline_brier,
        "holdout_metrics": holdout_metrics,
        "raw_holdout_metrics": raw_holdout_metrics,
        "out_of_time_metrics": oot_metrics,
        "probability_calibration": {
            "applied": True,
            "method": "logit_platt_oof",
            "train_mean_raw_probability": float(np.mean(raw_oof_probabilities)),
            "train_mean_calibrated_probability": float(np.mean(calibrated_oof_probabilities)),
            "selection_method": "calibrated_oof_value_with_temporal_gap_guardrail",
        },
        "model_paths": model_paths,
        "oof_predictions_path": str(oof_path),
        "oot_predictions_path": str(TABLES_DIR / "oot_holdout_predictions.csv") if oot_predictions is not None else None,
    }
    joblib.dump(artifacts, OUTPUT_DIR / "training_artifacts.joblib")

    training_summary = {
        "dataset_rows": int(len(historical_support)),
        "dataset_rows_mature_target": int(len(historical)),
        "train_rows": int(len(train_idx)),
        "holdout_rows": int(len(holdout_idx)),
        "unique_customers_total": int(historical_support["customer_id"].nunique()),
        "unique_customers_mature_target": int(groups.nunique()),
        "unique_customers_train": int(groups.iloc[train_idx].nunique()),
        "unique_customers_holdout": int(groups.iloc[holdout_idx].nunique()),
        "target_rate_total": float(y.mean()),
        "target_rate_mature_target": float(y.mean()),
        "target_rate_train": float(y.iloc[train_idx].mean()),
        "target_rate_holdout": float(y.iloc[holdout_idx].mean()),
        "ranking_champion_model": ranking_champion,
        "best_model_name": best_model_name,
        "best_model_family": best_candidate.family,
        "focused_tuning_enabled": ENABLE_FOCUSED_TUNING,
        "baseline_brier": baseline_brier,
        "target_maturity_days": TARGET_MATURITY_DAYS,
        "holdout_metrics": holdout_metrics,
        "raw_holdout_metrics": raw_holdout_metrics,
        "out_of_time_metrics": oot_metrics,
        "probability_calibration": {
            "applied": True,
            "method": "logit_platt_oof",
            "train_mean_raw_probability": float(np.mean(raw_oof_probabilities)),
            "train_mean_calibrated_probability": float(np.mean(calibrated_oof_probabilities)),
            "selection_method": "calibrated_oof_value_with_temporal_gap_guardrail",
        },
        "model_selection_table": model_selection_table.to_dict(orient="records"),
        "model_paths": model_paths,
        "oof_predictions_path": str(oof_path),
        "oot_predictions_path": str(TABLES_DIR / "oot_holdout_predictions.csv") if oot_predictions is not None else None,
        "critical_decisions": [
            "Se entrena solo sobre cohortes maduras con followup >= 606 dias para evitar negativos artificiales por censura temporal del target churn_400.",
            "La comparativa se hace con validacion cruzada por grupos de customer_id.",
            "Se amplian los candidatos con boosting ajustado, calibracion y un ensamblado segmentado por modelo_grupo.",
            "El ranking champion sigue siendo el de mayor average_precision media, pero el modelo de produccion se elige entre los mejores por PR-AUC usando valor esperado sobre probabilidades OOF calibradas y penalizando la desalineacion temporal reciente por cohorte.",
            "Tras elegir el modelo de produccion, las probabilidades finales se recalibran con Platt sobre el logit de las predicciones OOF para conservar el ranking y corregir la sobreestimacion sistematica.",
            "El holdout se separa por grupos antes de la validacion cruzada para conservar una estimacion honesta final.",
            "Se calcula una validacion out-of-time sobre la ultima cohorte madura para medir robustez temporal y no depender solo de un split agrupado.",
            "El tuning focalizado de hiperparametros queda activado por defecto para no dejar fuera variantes avanzadas que mejoran valor esperado y robustez temporal; puede desactivarse con CHURN_ENABLE_FOCUSED_TUNING=0.",
        ],
        "output_files": {
            "model_selection_table": str(TABLES_DIR / "model_selection_oof.csv"),
            "precision_at_k_plot": str(OUTPUT_DIR / "precision_at_k_cv.png"),
            "precision_at_k_table": str(TABLES_DIR / "precision_at_k_cv.csv"),
        },
    }

    save_outputs(
        cv_results=cv_results,
        cv_summary=cv_summary,
        model_selection_table=model_selection_table,
        precision_at_k=precision_at_k,
        holdout_predictions=holdout_predictions,
        oot_predictions=oot_predictions,
        training_summary=training_summary,
    )

    print("Entrenamiento completado.")
    print(f"Ranking champion: {ranking_champion}")
    print(f"Mejor modelo: {best_model_name}")
    print(f"Holdout ROC-AUC: {holdout_metrics['roc_auc']:.4f}")
    print(f"Holdout PR-AUC: {holdout_metrics['average_precision']:.4f}")
    if oot_metrics is not None:
        print(
            "OOT "
            f"({int(oot_metrics['holdout_year'])}) "
            f"ROC-AUC: {oot_metrics['roc_auc']:.4f} | PR-AUC: {oot_metrics['average_precision']:.4f}"
        )


if __name__ == "__main__":
    main()
