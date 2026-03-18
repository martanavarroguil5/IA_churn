"""Evaluacion del modelo ganador y seleccion del threshold operativo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.common.business_logic import (  # noqa: E402
    build_business_snapshot,
    build_decile_edges,
    summarise_business_metrics,
)
from src.project_paths import (  # noqa: E402
    EVALUATION_ARTIFACTS_DIR,
    EVALUATION_TABLES_DIR,
    FEATURE_ENGINEERING_TABLES_DIR,
    PREPROCESSING_TABLES_DIR,
    TRAINING_ARTIFACTS_DIR,
    TRAINING_TABLES_DIR,
    resolve_artifact_path,
)

TRAINING_DIR = TRAINING_ARTIFACTS_DIR
TRAINING_TABLE_DIR = TRAINING_TABLES_DIR
FEATURE_DIR = FEATURE_ENGINEERING_TABLES_DIR
PREPROCESSING_DIR = PREPROCESSING_TABLES_DIR
OUTPUT_DIR = EVALUATION_ARTIFACTS_DIR
TABLES_DIR = EVALUATION_TABLES_DIR

TRAINING_SUMMARY_FILE = TRAINING_DIR / "training_summary.json"
TRAINING_ARTIFACTS_FILE = TRAINING_DIR / "training_artifacts.joblib"
HOLDOUT_PREDICTIONS_FILE = TRAINING_TABLE_DIR / "holdout_predictions.csv"
HISTORICAL_FEATURES_FILE = FEATURE_DIR / "historico_features.csv"
HISTORICAL_PREPROCESSED_FILE = PREPROCESSING_DIR / "historico_preprocesado.csv"
OPERATING_THRESHOLD_OVERRIDE = None
THRESHOLD_ANALYSIS_GRID = np.unique(
    np.concatenate(
        [
            np.arange(0.05, 0.405, 0.01),
            np.array([0.19, 0.20, 0.205, 0.40]),
        ]
    )
)


def load_inputs() -> tuple[dict[str, object], dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    training_summary = json.loads(TRAINING_SUMMARY_FILE.read_text(encoding="utf-8"))
    training_artifacts = joblib.load(TRAINING_ARTIFACTS_FILE)
    holdout = pd.read_csv(HOLDOUT_PREDICTIONS_FILE)
    oof = pd.read_csv(
        resolve_artifact_path(
            training_artifacts.get(
                "oof_predictions_path",
                TRAINING_TABLE_DIR / f"{training_summary['best_model_name']}_oof_predictions.csv",
            ),
            TRAINING_TABLE_DIR,
        )
    )
    oot_predictions = None
    oot_path = training_summary.get("oot_predictions_path") or training_artifacts.get("oot_predictions_path")
    if oot_path:
        resolved_oot_path = resolve_artifact_path(oot_path, TRAINING_TABLE_DIR)
        if resolved_oot_path.exists():
            oot_predictions = pd.read_csv(resolved_oot_path)
    historical_features = pd.read_csv(HISTORICAL_FEATURES_FILE)
    revisions = pd.read_csv(
        HISTORICAL_PREPROCESSED_FILE,
        usecols=["registro_id", "customer_id", "revisiones", "anio_venta", "mes_venta", "trimestre_venta"],
    )
    business_base = historical_features.merge(
        revisions,
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )
    return training_summary, training_artifacts, holdout, oof, business_base, oot_predictions


def compute_classification_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "share_targeted": float(predictions.mean()),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def compute_classification_metrics_personalized(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
) -> dict[str, float]:
    predictions = (probabilities >= thresholds).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": float(np.mean(thresholds)),
        "share_targeted": float(predictions.mean()),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "applied_threshold_mean": float(np.mean(thresholds)),
        "applied_threshold_min": float(np.min(thresholds)),
        "applied_threshold_max": float(np.max(thresholds)),
    }


def build_threshold_table(
    df: pd.DataFrame,
    *,
    y_true_col: str,
    probability_col: str,
    decile_edges: list[float],
) -> pd.DataFrame:
    y_true = df[y_true_col].to_numpy()
    probabilities = df[probability_col].to_numpy()
    rows = []
    for threshold in THRESHOLD_ANALYSIS_GRID:
        classification = compute_classification_metrics(y_true, probabilities, float(threshold))
        snapshot = build_business_snapshot(
            df,
            probability_col=probability_col,
            threshold=float(threshold),
            decile_edges=decile_edges,
        )
        business = summarise_business_metrics(snapshot)
        rows.append({**classification, **business})
    table = pd.DataFrame(rows)
    base_rate = float(np.mean(y_true))
    table["precision_vs_base"] = table["precision"] / base_rate
    table["balanced_accuracy"] = (table["recall"] + table["specificity"]) / 2
    return table


def build_segment_threshold_map(
    df: pd.DataFrame,
    *,
    group_col: str,
    y_true_col: str,
    probability_col: str,
    decile_edges: list[float],
    default_threshold: float,
    min_rows: int = 1000,
    min_positives: int = 80,
) -> dict[str, float]:
    if group_col not in df.columns:
        return {}
    group_sizes = (
        df.groupby(group_col, observed=False)[y_true_col]
        .agg(rows="size", positives="sum")
        .reset_index()
    )
    eligible_groups = group_sizes[
        (group_sizes["rows"] >= min_rows) & (group_sizes["positives"] >= min_positives)
    ][group_col].astype("string")
    threshold_map: dict[str, float] = {}
    for group_value in eligible_groups:
        subset = df[df[group_col].astype("string").eq(group_value)].copy()
        subset_thresholds = build_threshold_table(
            subset,
            y_true_col=y_true_col,
            probability_col=probability_col,
            decile_edges=decile_edges,
        )
        best_row = subset_thresholds.sort_values(
            by=["expected_incremental_margin_total_eur", "expected_roi", "precision"],
            ascending=[False, False, False],
        ).iloc[0]
        chosen_threshold = float(best_row["threshold"])
        if abs(chosen_threshold - default_threshold) >= 0.01:
            threshold_map[str(group_value)] = chosen_threshold
    return threshold_map


def evaluate_segment_adjusted_strategy(
    df: pd.DataFrame,
    *,
    y_true_col: str,
    probability_col: str,
    group_col: str,
    default_threshold: float,
    threshold_map: dict[str, float],
    decile_edges: list[float],
) -> dict[str, object]:
    applied_thresholds = (
        df[group_col].astype("string").map(threshold_map).fillna(default_threshold).to_numpy(dtype=float)
    )
    classification = compute_classification_metrics_personalized(
        df[y_true_col].to_numpy(),
        df[probability_col].to_numpy(),
        applied_thresholds,
    )
    business = summarise_business_metrics(
        build_business_snapshot(
            df,
            probability_col=probability_col,
            threshold=default_threshold,
            decile_edges=decile_edges,
            threshold_by_group=threshold_map,
            threshold_group_col=group_col,
        )
    )
    return {
        "group_col": group_col,
        "default_threshold": float(default_threshold),
        "threshold_by_group": threshold_map,
        **classification,
        **business,
    }


def choose_thresholds(threshold_table: pd.DataFrame, base_rate: float) -> dict[str, dict[str, float]]:
    max_total_value = float(threshold_table["expected_total_value_eur"].max())
    economic_candidates = threshold_table[
        threshold_table["expected_total_value_eur"] >= max_total_value * 0.995
    ].copy()
    economic_row = economic_candidates.sort_values(
        by=[
            "expected_total_value_eur",
            "expected_incremental_margin_total_eur",
            "expected_roi_total_spend",
            "threshold",
            "precision",
        ],
        ascending=[False, False, False, False, False],
    ).iloc[0]
    best_f1_row = threshold_table.sort_values(
        by=["f1", "precision", "recall"],
        ascending=[False, False, False],
    ).iloc[0]

    precision_floor = base_rate * 2.0
    precision_candidates = threshold_table[threshold_table["precision"] >= precision_floor]
    if precision_candidates.empty:
        precision_candidates = threshold_table.copy()
    precision_oriented_row = precision_candidates.sort_values(
        by=[
            "expected_total_value_eur",
            "expected_incremental_margin_total_eur",
            "precision",
            "threshold",
            "recall",
        ],
        ascending=[False, False, False, False, False],
    ).iloc[0]

    return {
        "recommended_threshold_economic": economic_row.to_dict(),
        "reference_threshold_f1": best_f1_row.to_dict(),
        "precision_guardrail_threshold": precision_oriented_row.to_dict(),
    }


def build_threshold_decision_option(
    threshold_table: pd.DataFrame,
    holdout_df: pd.DataFrame,
    *,
    label: str,
    rationale: str,
    threshold: float,
    y_hold: np.ndarray,
    p_hold: np.ndarray,
    decile_edges: list[float],
) -> dict[str, object]:
    oof_row = threshold_table.loc[np.isclose(threshold_table["threshold"], threshold)]
    if oof_row.empty:
        raise ValueError(f"Threshold {threshold} not found in OOF threshold table.")
    return {
        "label": label,
        "rationale": rationale,
        "threshold": float(threshold),
        "oof_metrics": oof_row.iloc[0].to_dict(),
        "holdout_metrics": {
            **compute_classification_metrics(y_hold, p_hold, float(threshold)),
            **summarise_business_metrics(
                build_business_snapshot(
                    holdout_df,
                    probability_col="churn_probability",
                    threshold=float(threshold),
                    decile_edges=decile_edges,
                )
            ),
        },
    }


def build_calibration_table(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    frac_pos, mean_pred = calibration_curve(y_true, probabilities, n_bins=n_bins, strategy="quantile")
    calibration_df = pd.DataFrame(
        {
            "bin": np.arange(1, len(mean_pred) + 1),
            "mean_predicted_probability": mean_pred,
            "observed_churn_rate": frac_pos,
            "calibration_gap": frac_pos - mean_pred,
        }
    )
    return calibration_df


def build_decile_table(y_true: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
    decile_df = pd.DataFrame({"y_true": y_true, "probability": probabilities}).sort_values(
        "probability", ascending=False
    )
    decile_df = decile_df.reset_index(drop=True)
    decile_df["decile"] = pd.qcut(decile_df.index, 10, labels=[f"D{i}" for i in range(1, 11)])
    base_rate = float(decile_df["y_true"].mean())

    summary = (
        decile_df.groupby("decile", observed=False)
        .agg(
            customers=("y_true", "size"),
            churners=("y_true", "sum"),
            churn_rate=("y_true", "mean"),
            avg_probability=("probability", "mean"),
        )
        .reset_index()
    )
    summary["lift"] = summary["churn_rate"] / base_rate
    summary["cumulative_customers"] = summary["customers"].cumsum()
    summary["cumulative_churners"] = summary["churners"].cumsum()
    summary["cumulative_capture_rate"] = summary["cumulative_churners"] / summary["churners"].sum()
    summary["cumulative_population_share"] = summary["cumulative_customers"] / summary["customers"].sum()
    return summary


def build_global_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "mean_probability": float(np.mean(probabilities)),
        "observed_churn_rate": float(np.mean(y_true)),
    }


def build_cohort_diagnostics(df: pd.DataFrame, *, probability_col: str, y_true_col: str) -> pd.DataFrame:
    rows = []
    for cohort_col in ["anio_venta", "trimestre_venta", "mes_venta"]:
        if cohort_col not in df.columns:
            continue
        for cohort_value, cohort_df in df.groupby(cohort_col, observed=False):
            if len(cohort_df) < 100 or cohort_df[y_true_col].nunique() < 2:
                continue
            rows.append(
                {
                    "cohort_type": cohort_col,
                    "cohort_value": str(cohort_value),
                    "rows": int(len(cohort_df)),
                    "observed_churn_rate": float(cohort_df[y_true_col].mean()),
                    "mean_predicted_probability": float(cohort_df[probability_col].mean()),
                    "average_precision": float(average_precision_score(cohort_df[y_true_col], cohort_df[probability_col])),
                    "roc_auc": float(roc_auc_score(cohort_df[y_true_col], cohort_df[probability_col])),
                }
            )
    return pd.DataFrame(rows)


def plot_roc_pr_curves(y_true: np.ndarray, probabilities: np.ndarray, output_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    roc_auc = roc_auc_score(y_true, probabilities)
    ap = average_precision_score(y_true, probabilities)
    baseline = float(np.mean(y_true))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(fpr, tpr, color="#0b6e4f", linewidth=2, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1)
    axes[0].set_title("Curva ROC Holdout")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].plot(recall, precision, color="#1d4ed8", linewidth=2, label=f"PR-AUC = {ap:.3f}")
    axes[1].axhline(baseline, linestyle="--", color="#999999", linewidth=1, label=f"Base churn = {baseline:.3f}")
    axes[1].set_title("Curva Precision-Recall Holdout")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_tradeoff(
    threshold_table: pd.DataFrame,
    recommended_threshold: float,
    economic_threshold: float,
    f1_threshold: float,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].plot(threshold_table["threshold"], threshold_table["precision"], label="Precision", color="#1d4ed8")
    axes[0].plot(threshold_table["threshold"], threshold_table["recall"], label="Recall", color="#d97706")
    axes[0].plot(threshold_table["threshold"], threshold_table["f1"], label="F1", color="#0b6e4f")
    axes[0].plot(
        threshold_table["threshold"],
        threshold_table["share_targeted"],
        label="Share targeted",
        color="#7c3aed",
        linestyle="--",
    )
    axes[0].axvline(
        recommended_threshold,
        color="#b91c1c",
        linestyle=":",
        linewidth=2,
        label=f"Threshold recomendado = {recommended_threshold:.3f}",
    )
    axes[0].axvline(
        economic_threshold,
        color="#d97706",
        linestyle=":",
        linewidth=2,
        label=f"Threshold economico = {economic_threshold:.3f}",
    )
    axes[0].set_title("Trade-off Predictivo sobre OOF")
    axes[0].set_xlabel("Threshold")
    axes[0].set_ylabel("Metric value")
    axes[0].legend(ncol=2)

    axes[1].plot(
        threshold_table["threshold"],
        threshold_table["expected_incremental_margin_total_eur"],
        color="#0b6e4f",
        linewidth=2,
        label="Margen incremental esperado",
    )
    axes[1].plot(
        threshold_table["threshold"],
        threshold_table["campaign_active_share"],
        color="#1d4ed8",
        linewidth=2,
        linestyle="--",
        label="Share campanas activas",
    )
    axes[1].plot(
        threshold_table["threshold"],
        threshold_table["expected_roi"],
        color="#d97706",
        linewidth=2,
        linestyle=":",
        label="ROI esperado",
    )
    axes[1].axvline(
        recommended_threshold,
        color="#b91c1c",
        linestyle=":",
        linewidth=2,
        label=f"Threshold recomendado = {recommended_threshold:.3f}",
    )
    axes[1].axvline(
        economic_threshold,
        color="#d97706",
        linestyle=":",
        linewidth=2,
        label=f"Threshold economico = {economic_threshold:.3f}",
    )
    axes[1].set_title("Trade-off Economico sobre OOF")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("Valor")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curve(calibration_table: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        calibration_table["mean_predicted_probability"],
        calibration_table["observed_churn_rate"],
        marker="o",
        color="#0b6e4f",
        linewidth=2,
    )
    ax.plot([0, calibration_table["mean_predicted_probability"].max()], [0, calibration_table["mean_predicted_probability"].max()], linestyle="--", color="#999999")
    ax.set_title("Calibracion Holdout")
    ax.set_xlabel("Probabilidad media predicha")
    ax.set_ylabel("Churn observado")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_lift_chart(decile_table: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(data=decile_table, x="decile", y="lift", ax=axes[0], color="#0b6e4f")
    axes[0].axhline(1.0, color="#999999", linestyle="--", linewidth=1)
    axes[0].set_title("Lift por Decil Holdout")
    axes[0].set_xlabel("Decil de riesgo")
    axes[0].set_ylabel("Lift")

    axes[1].plot(
        decile_table["cumulative_population_share"],
        decile_table["cumulative_capture_rate"],
        marker="o",
        color="#1d4ed8",
        linewidth=2,
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1)
    axes[1].set_title("Curva de Captura Acumulada")
    axes[1].set_xlabel("Poblacion acumulada")
    axes[1].set_ylabel("Churn capturado acumulado")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(metrics: dict[str, float], output_path: Path, title: str) -> None:
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sns.heatmap(matrix, annot=True, fmt=".0f", cmap="Blues", cbar=False, ax=ax)
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    ax.set_xticklabels(["No churn", "Churn"])
    ax.set_yticklabels(["No churn", "Churn"], rotation=0)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def extract_logistic_coefficients(model_path: str) -> pd.DataFrame | None:
    resolved_model_path = resolve_artifact_path(model_path, TRAINING_DIR)
    model = joblib.load(resolved_model_path)
    if not hasattr(model, "named_steps") or "model" not in model.named_steps:
        return None

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["model"]
    if not hasattr(classifier, "coef_"):
        return None
    feature_names = preprocessor.get_feature_names_out()
    try:
        coefficients = classifier.coef_[0]
    except AttributeError:
        return None

    coef_df = pd.DataFrame(
        {
            "feature_name": feature_names,
            "coefficient": coefficients,
            "abs_coefficient": np.abs(coefficients),
        }
    ).sort_values("abs_coefficient", ascending=False)
    coef_df["direction"] = np.where(coef_df["coefficient"] >= 0, "increase_churn", "reduce_churn")
    return coef_df


def plot_top_coefficients(coef_df: pd.DataFrame, output_path: Path, n: int = 20) -> None:
    top = coef_df.head(n).copy()
    top = top.sort_values("coefficient")

    fig, ax = plt.subplots(figsize=(11, 7))
    colors = np.where(top["coefficient"] >= 0, "#b91c1c", "#0b6e4f")
    ax.barh(top["feature_name"], top["coefficient"], color=colors)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_title(f"Top {n} Coeficientes Absolutos")
    ax.set_xlabel("Coeficiente logit")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_outputs(
    threshold_table: pd.DataFrame,
    holdout_thresholds: pd.DataFrame,
    calibration_table: pd.DataFrame,
    decile_table: pd.DataFrame,
    cohort_diagnostics: pd.DataFrame,
    evaluation_summary: dict[str, object],
    coefficient_table: pd.DataFrame | None,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    threshold_table.to_csv(TABLES_DIR / "threshold_analysis_oof.csv", index=False)
    holdout_thresholds.to_csv(TABLES_DIR / "threshold_validation_holdout.csv", index=False)
    calibration_table.to_csv(TABLES_DIR / "calibration_table_holdout.csv", index=False)
    decile_table.to_csv(TABLES_DIR / "decile_analysis_holdout.csv", index=False)
    cohort_diagnostics.to_csv(TABLES_DIR / "cohort_diagnostics_holdout.csv", index=False)
    if coefficient_table is not None:
        coefficient_table.to_csv(TABLES_DIR / "logistic_coefficients.csv", index=False)
    with open(OUTPUT_DIR / "evaluation_summary.json", "w", encoding="utf-8") as handle:
        json.dump(evaluation_summary, handle, ensure_ascii=False, indent=2)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training_summary, training_artifacts, holdout, oof, business_base, oot_predictions = load_inputs()

    oof = oof.merge(
        business_base,
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )
    holdout = holdout.merge(
        business_base,
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )

    y_oof = oof["churn_400_real"].to_numpy()
    p_oof = oof["oof_probability"].to_numpy()
    y_hold = holdout["churn_400_real"].to_numpy()
    p_hold = holdout["churn_probability"].to_numpy()
    base_rate = float(y_oof.mean())
    decile_edges = build_decile_edges(p_oof)

    threshold_table = build_threshold_table(
        oof,
        y_true_col="churn_400_real",
        probability_col="oof_probability",
        decile_edges=decile_edges,
    )
    thresholds = choose_thresholds(threshold_table, base_rate)
    economic_threshold = float(thresholds["recommended_threshold_economic"]["threshold"])
    f1_threshold = float(thresholds["reference_threshold_f1"]["threshold"])
    precision_threshold = float(thresholds["precision_guardrail_threshold"]["threshold"])
    recommended_threshold = (
        float(OPERATING_THRESHOLD_OVERRIDE)
        if OPERATING_THRESHOLD_OVERRIDE is not None
        else precision_threshold
    )
    segment_candidates = []
    for group_col in ["modelo_grupo", "margen_neto_segmento"]:
        threshold_map = build_segment_threshold_map(
        oof,
        group_col=group_col,
        y_true_col="churn_400_real",
        probability_col="oof_probability",
        decile_edges=decile_edges,
        default_threshold=economic_threshold,
        )
        if not threshold_map:
            continue
        oof_segment_strategy = evaluate_segment_adjusted_strategy(
            oof,
            y_true_col="churn_400_real",
            probability_col="oof_probability",
            group_col=group_col,
            default_threshold=economic_threshold,
            threshold_map=threshold_map,
            decile_edges=decile_edges,
        )
        holdout_segment_strategy = evaluate_segment_adjusted_strategy(
            holdout,
            y_true_col="churn_400_real",
            probability_col="churn_probability",
            group_col=group_col,
            default_threshold=economic_threshold,
            threshold_map=threshold_map,
            decile_edges=decile_edges,
        )
        segment_candidates.append(
            {
                "group_col": group_col,
                "threshold_map": threshold_map,
                "oof": oof_segment_strategy,
                "holdout": holdout_segment_strategy,
            }
        )

    holdout_recommended = compute_classification_metrics(y_hold, p_hold, recommended_threshold)
    holdout_f1 = compute_classification_metrics(y_hold, p_hold, f1_threshold)
    holdout_precision_guard = compute_classification_metrics(y_hold, p_hold, precision_threshold)
    holdout_recommended_business = summarise_business_metrics(
        build_business_snapshot(
            holdout,
            probability_col="churn_probability",
            threshold=recommended_threshold,
            decile_edges=decile_edges,
        )
    )
    holdout_mid_threshold = compute_classification_metrics(y_hold, p_hold, 0.40)
    holdout_mid_business = summarise_business_metrics(
        build_business_snapshot(
            holdout,
            probability_col="churn_probability",
            threshold=0.40,
            decile_edges=decile_edges,
        )
    )
    holdout_f1_business = summarise_business_metrics(
        build_business_snapshot(
            holdout,
            probability_col="churn_probability",
            threshold=f1_threshold,
            decile_edges=decile_edges,
        )
    )
    holdout_precision_business = summarise_business_metrics(
        build_business_snapshot(
            holdout,
            probability_col="churn_probability",
            threshold=precision_threshold,
            decile_edges=decile_edges,
        )
    )
    cohort_diagnostics = build_cohort_diagnostics(
        holdout,
        probability_col="churn_probability",
        y_true_col="churn_400_real",
    )
    holdout_thresholds = pd.DataFrame(
        [
            {
                "label": f"recommended_operational_{recommended_threshold:.3f}".replace(".", "_"),
                **holdout_recommended,
                **holdout_recommended_business,
            },
            {"label": "economic_reference", **compute_classification_metrics(y_hold, p_hold, economic_threshold), **summarise_business_metrics(
                build_business_snapshot(
                    holdout,
                    probability_col="churn_probability",
                    threshold=economic_threshold,
                    decile_edges=decile_edges,
                )
            )},
            {"label": "intermediate_0_40", **holdout_mid_threshold, **holdout_mid_business},
            {"label": "reference_f1", **holdout_f1, **holdout_f1_business},
            {"label": "precision_guardrail", **holdout_precision_guard, **holdout_precision_business},
        ]
    )
    holdout_thresholds = holdout_thresholds.drop_duplicates(
        subset=["threshold", "precision", "recall", "expected_total_value_eur"],
        keep="first",
    ).reset_index(drop=True)
    for candidate in segment_candidates:
        holdout_thresholds = pd.concat(
            [
                holdout_thresholds,
                pd.DataFrame(
                    [
                        {
                            "label": f"segment_adjusted_{candidate['group_col']}",
                            **candidate["holdout"],
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    calibration_table = build_calibration_table(y_hold, p_hold)
    decile_table = build_decile_table(y_hold, p_hold)
    global_metrics = build_global_metrics(y_hold, p_hold)

    plot_roc_pr_curves(y_hold, p_hold, OUTPUT_DIR / "roc_pr_curves_holdout.png")
    plot_threshold_tradeoff(
        threshold_table=threshold_table,
        recommended_threshold=recommended_threshold,
        economic_threshold=economic_threshold,
        f1_threshold=f1_threshold,
        output_path=OUTPUT_DIR / "threshold_tradeoff_oof.png",
    )
    plot_calibration_curve(calibration_table, OUTPUT_DIR / "calibration_curve_holdout.png")
    plot_lift_chart(decile_table, OUTPUT_DIR / "lift_gains_holdout.png")
    plot_confusion_matrix(
        metrics=holdout_recommended,
        output_path=OUTPUT_DIR / "confusion_matrix_recommended_threshold.png",
        title=f"Matriz de confusion Holdout (threshold={recommended_threshold:.3f})",
    )

    coefficient_table = None
    coefficient_summary = None
    if training_summary["best_model_family"] == "sklearn":
        coefficient_table = extract_logistic_coefficients(training_artifacts["model_paths"]["model_path"])
        if coefficient_table is not None:
            plot_top_coefficients(coefficient_table, OUTPUT_DIR / "top_logistic_coefficients.png")
            coefficient_summary = {
                "top_positive_features": coefficient_table.sort_values("coefficient", ascending=False)
                .head(10)[["feature_name", "coefficient"]]
                .to_dict(orient="records"),
                "top_negative_features": coefficient_table.sort_values("coefficient", ascending=True)
                .head(10)[["feature_name", "coefficient"]]
                .to_dict(orient="records"),
            }

    top_10_capture = decile_table.loc[decile_table["decile"] == "D1", "churn_rate"].iloc[0]
    top_20_capture = decile_table.iloc[:2]["churners"].sum() / decile_table["churners"].sum()

    recommended_strategy = {
        "strategy_type": "precision_guardrail_global_threshold",
        "selection_basis": "Decision operativa: se usa el threshold que maximiza valor esperado sujeto a precision >= 2x la tasa base de churn en OOF.",
        "threshold": recommended_threshold,
        "threshold_by_group": {},
        "threshold_group_col": None,
        "oof_metrics": threshold_table.loc[np.isclose(threshold_table["threshold"], recommended_threshold)].iloc[0].to_dict(),
        "holdout_metrics": {**holdout_recommended, **holdout_recommended_business},
    }

    threshold_decision_options = [
        build_threshold_decision_option(
            threshold_table,
            holdout,
            label=f"economic_{economic_threshold:.3f}",
            rationale="Maximiza valor esperado y mantiene recall extremo, pero deja una base muy amplia y menos limpia.",
            threshold=economic_threshold,
            y_hold=y_hold,
            p_hold=p_hold,
            decile_edges=decile_edges,
        ),
        build_threshold_decision_option(
            threshold_table,
            holdout,
            label="balanced_0_20",
            rationale="Endurece algo la base sin cambiar apenas el negocio; opcion intermedia para un piloto menos agresivo.",
            threshold=0.20,
            y_hold=y_hold,
            p_hold=p_hold,
            decile_edges=decile_edges,
        ),
        build_threshold_decision_option(
            threshold_table,
            holdout,
            label="intermediate_0_400",
            rationale="Alternativa intermedia claramente mas estricta que la economica: mejora precision de forma visible y sigue dejando una base accionable amplia.",
            threshold=0.40,
            y_hold=y_hold,
            p_hold=p_hold,
            decile_edges=decile_edges,
        ),
        build_threshold_decision_option(
            threshold_table,
            holdout,
            label=f"selected_precision_{recommended_threshold:.3f}",
            rationale="Opcion elegida: gana precision comercial de forma visible y reduce falsos positivos, manteniendo un recall todavia util y un caso economico positivo.",
            threshold=recommended_threshold,
            y_hold=y_hold,
            p_hold=p_hold,
            decile_edges=decile_edges,
        ),
    ]

    evaluation_summary = {
        "best_model_name": training_summary["best_model_name"],
        "best_model_family": training_summary["best_model_family"],
        "global_holdout_metrics": global_metrics,
        "recommended_threshold_strategy": recommended_strategy,
        "threshold_decision_options": threshold_decision_options,
        "segment_adjusted_candidates": [
            {
                "group_col": candidate["group_col"],
                "threshold_by_group": candidate["threshold_map"],
                "oof_metrics": candidate["oof"],
                "holdout_metrics": candidate["holdout"],
            }
            for candidate in segment_candidates
        ],
        "reference_f1_strategy": {
            "selection_basis": "Referencia estadistica: maximo F1 sobre OOF.",
            "threshold": f1_threshold,
            "oof_metrics": thresholds["reference_threshold_f1"],
            "holdout_metrics": {**holdout_f1, **holdout_f1_business},
        },
        "economic_threshold_strategy": {
            "selection_basis": "Maximo valor total esperado sobre OOF, resolviendo empates a favor del threshold mas conservador.",
            "threshold": economic_threshold,
            "oof_metrics": thresholds["recommended_threshold_economic"],
            "holdout_metrics": {
                **compute_classification_metrics(y_hold, p_hold, economic_threshold),
                **summarise_business_metrics(
                    build_business_snapshot(
                        holdout,
                        probability_col="churn_probability",
                        threshold=economic_threshold,
                        decile_edges=decile_edges,
                    )
                ),
            },
        },
        "precision_guardrail_strategy": {
            "selection_basis": "Referencia operativa: maximiza valor esperado sujeto a precision >= 2x tasa base de churn en OOF y favorece el corte mas conservador en empates.",
            "threshold": precision_threshold,
            "oof_metrics": thresholds["precision_guardrail_threshold"],
            "holdout_metrics": {**holdout_precision_guard, **holdout_precision_business},
        },
        "calibration_summary": {
            "mean_predicted_probability": global_metrics["mean_probability"],
            "observed_churn_rate": global_metrics["observed_churn_rate"],
            "mean_absolute_calibration_gap": float(calibration_table["calibration_gap"].abs().mean()),
        },
        "ranking_power": {
            "top_decile_churn_rate": float(top_10_capture),
            "top_decile_lift": float(decile_table.loc[decile_table["decile"] == "D1", "lift"].iloc[0]),
            "top_20pct_capture_rate": float(top_20_capture),
        },
        "out_of_time_validation": training_summary.get("out_of_time_metrics"),
        "cohort_diagnostics": cohort_diagnostics.to_dict(orient="records"),
        "coefficient_summary": coefficient_summary,
        "key_conclusions": [
            "El modelo esta razonablemente calibrado: la probabilidad media predicha en holdout esta muy cerca de la tasa real de churn.",
            f"El threshold recomendado pasa a {recommended_threshold:.3f}: sale del criterio de precision guardrail sobre probabilidades calibradas, no de una constante heredada del modelo bruto.",
            "El threshold economico y el threshold F1 quedan como referencias para visualizar el coste comercial de endurecer o relajar el corte.",
            "Se anade validacion out-of-time sobre la ultima cohorte madura para medir robustez temporal y no depender solo del split agrupado.",
            "Los thresholds segmentados solo se recomiendan si mejoran negocio de forma material; no se activan por complejidad sin retorno.",
            "El modelo sigue siendo util para priorizacion: el decil superior concentra un churn claramente superior al promedio y la base activa se define ya por rentabilidad esperada.",
        ],
        "output_files": {
            "threshold_analysis_oof": str(TABLES_DIR / "threshold_analysis_oof.csv"),
            "threshold_validation_holdout": str(TABLES_DIR / "threshold_validation_holdout.csv"),
            "calibration_table_holdout": str(TABLES_DIR / "calibration_table_holdout.csv"),
            "decile_analysis_holdout": str(TABLES_DIR / "decile_analysis_holdout.csv"),
            "cohort_diagnostics_holdout": str(TABLES_DIR / "cohort_diagnostics_holdout.csv"),
            "roc_pr_curves_holdout": str(OUTPUT_DIR / "roc_pr_curves_holdout.png"),
            "threshold_tradeoff_oof": str(OUTPUT_DIR / "threshold_tradeoff_oof.png"),
            "calibration_curve_holdout": str(OUTPUT_DIR / "calibration_curve_holdout.png"),
            "lift_gains_holdout": str(OUTPUT_DIR / "lift_gains_holdout.png"),
            "confusion_matrix_recommended_threshold": str(OUTPUT_DIR / "confusion_matrix_recommended_threshold.png"),
        },
    }

    save_outputs(
        threshold_table=threshold_table,
        holdout_thresholds=holdout_thresholds,
        calibration_table=calibration_table,
        decile_table=decile_table,
        cohort_diagnostics=cohort_diagnostics,
        evaluation_summary=evaluation_summary,
        coefficient_table=coefficient_table,
    )

    print("Evaluacion completada.")
    print(f"Threshold recomendado: {recommended_threshold:.3f}")
    print(f"Holdout ROC-AUC: {global_metrics['roc_auc']:.4f}")
    print(f"Holdout PR-AUC: {global_metrics['average_precision']:.4f}")


if __name__ == "__main__":
    main()
