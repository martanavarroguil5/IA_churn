"""Scoring de nuevos clientes y generacion de bases priorizadas para negocio."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.common.business_logic import (  # noqa: E402
    assign_deciles,
    assign_risk_segments,
    build_decile_edges,
    enrich_business_inputs,
)
from src.common.maintenance_forecast import (  # noqa: E402
    predict_maintenance_forecast,
    train_maintenance_forecast_model,
)
from src.project_paths import (  # noqa: E402
    EVALUATION_ARTIFACTS_DIR,
    FEATURE_ENGINEERING_ARTIFACTS_DIR,
    FEATURE_ENGINEERING_TABLES_DIR,
    PREDICTION_ARTIFACTS_DIR,
    PREDICTION_TABLES_DIR,
    PREPROCESSING_TABLES_DIR,
    TRAINING_ARTIFACTS_DIR,
    TRAINING_TABLES_DIR,
    resolve_artifact_path,
)

FEATURE_DIR = FEATURE_ENGINEERING_TABLES_DIR
TRAINING_DIR = TRAINING_ARTIFACTS_DIR
EVALUATION_DIR = EVALUATION_ARTIFACTS_DIR
OUTPUT_DIR = PREDICTION_ARTIFACTS_DIR
TABLES_DIR = PREDICTION_TABLES_DIR
TRAINING_TABLE_DIR = TRAINING_TABLES_DIR
PREPROCESSING_DIR = PREPROCESSING_TABLES_DIR

HISTORICAL_FEATURES_FILE = FEATURE_DIR / "historico_features.csv"
NEW_FEATURES_FILE = FEATURE_DIR / "nuevos_clientes_features.csv"
FEATURE_MANIFEST_FILE = FEATURE_ENGINEERING_ARTIFACTS_DIR / "feature_manifest.json"
TRAINING_ARTIFACTS_FILE = TRAINING_DIR / "training_artifacts.joblib"
EVALUATION_SUMMARY_FILE = EVALUATION_DIR / "evaluation_summary.json"
HISTORICAL_PREPROCESSED_FILE = PREPROCESSING_DIR / "historico_preprocesado.csv"
NEW_PREPROCESSED_FILE = PREPROCESSING_DIR / "nuevos_clientes_preprocesado.csv"


def require_file(path: Path, producer_step: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecuta antes el paso {producer_step} para regenerar este artefacto."
        )


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object], dict[str, object], dict[str, object], pd.DataFrame]:
    require_file(HISTORICAL_FEATURES_FILE, "02_feature_engineering")
    require_file(NEW_FEATURES_FILE, "02_feature_engineering")
    require_file(HISTORICAL_PREPROCESSED_FILE, "01_preprocessing")
    require_file(NEW_PREPROCESSED_FILE, "01_preprocessing")
    require_file(FEATURE_MANIFEST_FILE, "02_feature_engineering")
    require_file(TRAINING_ARTIFACTS_FILE, "03_entrenamiento")
    require_file(EVALUATION_SUMMARY_FILE, "04_evaluacion")
    historical_features = pd.read_csv(HISTORICAL_FEATURES_FILE)
    new_features = pd.read_csv(NEW_FEATURES_FILE)
    historical_preprocessed = pd.read_csv(
        HISTORICAL_PREPROCESSED_FILE,
        usecols=["registro_id", "customer_id", "revisiones", "followup_days"],
    )
    new_preprocessed = pd.read_csv(
        NEW_PREPROCESSED_FILE,
        usecols=["registro_id", "customer_id", "revisiones", "en_garantia", "status_social", "fecha_venta"],
    )
    feature_manifest = json.loads(FEATURE_MANIFEST_FILE.read_text(encoding="utf-8"))
    training_artifacts = joblib.load(TRAINING_ARTIFACTS_FILE)
    oof_predictions_path = resolve_artifact_path(training_artifacts["oof_predictions_path"], TRAINING_TABLE_DIR)
    require_file(oof_predictions_path, "03_entrenamiento")
    evaluation_summary = json.loads(EVALUATION_SUMMARY_FILE.read_text(encoding="utf-8"))
    oof_predictions = pd.read_csv(oof_predictions_path)
    return (
        historical_features,
        historical_preprocessed,
        new_features,
        new_preprocessed,
        feature_manifest,
        training_artifacts,
        evaluation_summary,
        oof_predictions,
    )


def cast_feature_types(df: pd.DataFrame, categorical_features: list[str], numeric_features: list[str]) -> pd.DataFrame:
    typed = df.copy()
    for column in categorical_features:
        typed[column] = typed[column].astype("string").fillna("MISSING")
    for column in numeric_features:
        typed[column] = pd.to_numeric(typed[column], errors="coerce")
    return typed


def assign_actions(segment: pd.Series) -> pd.Series:
    action_map = {
        "CRITICO": "Contacto prioritario y bono alto",
        "ALTO": "Campana activa de retencion",
        "MEDIO_ALTO": "Seguimiento comercial preventivo",
        "VIGILANCIA": "Comunicacion ligera rentable",
        "BAJO": "Sin accion inmediata",
    }
    return segment.map(action_map).astype("string")


def classify_future_revision_profile(probable_revisions: pd.Series) -> pd.Series:
    probable = pd.to_numeric(probable_revisions, errors="coerce").fillna(0).clip(lower=0)
    profile = pd.Series("3-4 REVISIONES", index=probable.index, dtype="string")
    profile = profile.where(probable.lt(5), "5+ REVISIONES")
    profile = profile.where(probable.ne(0), "SIN REVISIONES")
    profile = profile.where(~probable.isin([1, 2]), "1-2 REVISIONES")
    return profile


def select_latest_customer_records(reference_df: pd.DataFrame) -> pd.DataFrame:
    latest = reference_df[["registro_id", "customer_id", "fecha_venta"]].copy()
    latest["fecha_venta"] = pd.to_datetime(latest["fecha_venta"], errors="coerce")
    latest["_row_order"] = np.arange(len(latest))
    latest = latest.sort_values(
        ["customer_id", "fecha_venta", "_row_order", "registro_id"],
        ascending=[True, True, True, True],
        kind="stable",
    )
    latest = latest.drop_duplicates(subset=["customer_id"], keep="last").copy()
    return latest[["registro_id", "customer_id"]]


def build_scored_output(
    new_features: pd.DataFrame,
    probabilities: np.ndarray,
    recommended_threshold: float,
    reference_f1_threshold: float,
    decile_edges: list[float],
    threshold_by_group: dict[str, float] | None,
    threshold_group_col: str | None,
) -> pd.DataFrame:
    scored = new_features.copy()
    scored["churn_probability"] = probabilities
    if threshold_by_group and threshold_group_col and threshold_group_col in scored.columns:
        scored["applied_threshold"] = (
            scored[threshold_group_col].astype("string").map(threshold_by_group).fillna(recommended_threshold)
        ).astype(float)
    else:
        scored["applied_threshold"] = float(recommended_threshold)
    scored["expected_churn_flag"] = scored["churn_probability"] >= scored["applied_threshold"]
    scored["reference_f1_flag"] = scored["churn_probability"] >= reference_f1_threshold

    scored["decil_riesgo_entrenamiento"] = assign_deciles(scored["churn_probability"], decile_edges)
    scored["segmento_riesgo"] = assign_risk_segments(
        scored["churn_probability"],
        recommended_threshold=scored["applied_threshold"],
        deciles=scored["decil_riesgo_entrenamiento"],
    )
    scored["accion_recomendada"] = assign_actions(scored["segmento_riesgo"])
    scored["prioridad_contacto"] = scored["segmento_riesgo"].map(
        {"CRITICO": 1, "ALTO": 2, "MEDIO_ALTO": 3, "VIGILANCIA": 4, "BAJO": 5}
    ).astype("int64")

    scored["ranking_global"] = scored["churn_probability"].rank(method="first", ascending=False).astype("int64")
    scored["percentil_riesgo"] = scored["churn_probability"].rank(method="average", pct=True).mul(100).round(2)

    ordered_columns = [
        "registro_id",
        "customer_id",
        "churn_probability",
        "segmento_riesgo",
        "accion_recomendada",
        "prioridad_contacto",
        "decil_riesgo_entrenamiento",
        "percentil_riesgo",
        "ranking_global",
        "applied_threshold",
        "expected_churn_flag",
        "reference_f1_flag",
        "modelo",
        "tienda_desc",
        "origen",
        "pvp",
        "margen_eur",
        "margen_eur_bruto",
        "forma_pago",
        "equipamiento",
        "fuel",
    ]
    return scored[ordered_columns].sort_values(["prioridad_contacto", "churn_probability"], ascending=[True, False])


def build_summary_tables(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    segment_summary = (
        scored.groupby("segmento_riesgo", observed=False)
        .agg(
            clientes=("registro_id", "size"),
            probabilidad_media=("churn_probability", "mean"),
            pvp_medio=("pvp", "mean"),
            margen_neto_medio=("margen_eur", "mean"),
        )
        .reset_index()
        .sort_values("probabilidad_media", ascending=False)
    )
    segment_summary["share_clientes"] = segment_summary["clientes"] / segment_summary["clientes"].sum()

    tienda_summary = (
        scored.groupby("tienda_desc", observed=False)
        .agg(
            clientes=("registro_id", "size"),
            probabilidad_media=("churn_probability", "mean"),
            clientes_alto_riesgo=("expected_churn_flag", "sum"),
            clientes_criticos=("segmento_riesgo", lambda s: int((s == "CRITICO").sum())),
        )
        .reset_index()
        .sort_values(["probabilidad_media", "clientes_alto_riesgo"], ascending=[False, False])
    )
    tienda_summary["share_alto_riesgo"] = tienda_summary["clientes_alto_riesgo"] / tienda_summary["clientes"]

    modelo_summary = (
        scored.groupby("modelo", observed=False)
        .agg(
            clientes=("registro_id", "size"),
            probabilidad_media=("churn_probability", "mean"),
            clientes_alto_riesgo=("expected_churn_flag", "sum"),
            margen_neto_medio=("margen_eur", "mean"),
        )
        .reset_index()
        .sort_values(["probabilidad_media", "clientes_alto_riesgo"], ascending=[False, False])
    )
    modelo_summary["share_alto_riesgo"] = modelo_summary["clientes_alto_riesgo"] / modelo_summary["clientes"]

    return segment_summary, tienda_summary, modelo_summary


def plot_probability_distribution(
    scored: pd.DataFrame,
    base_rate: float,
    reference_f1_threshold: float,
    recommended_threshold: float,
    output_path: Path,
) -> None:
    probabilities = pd.to_numeric(scored["churn_probability"], errors="coerce").dropna()
    total_clients = int(probabilities.shape[0])
    mean_probability = float(probabilities.mean())
    median_probability = float(probabilities.median())
    clients_above_reference = int((probabilities >= reference_f1_threshold).sum())
    clients_above_recommended = int((probabilities >= recommended_threshold).sum())
    clients_between_thresholds = int(
        probabilities.between(reference_f1_threshold, recommended_threshold, inclusive="left").sum()
    )
    expected_churners = float(probabilities.sum())

    max_probability = max(0.5, float(probabilities.max()) + 0.01)
    bins = np.linspace(0.0, max_probability, 36)
    zoom_min = max(0.0, min(base_rate, reference_f1_threshold) - 0.06)
    zoom_max = min(max_probability, recommended_threshold + 0.08)
    zoom_bins = np.linspace(zoom_min, zoom_max, 18)

    fig = plt.figure(figsize=(13, 8))
    grid = fig.add_gridspec(2, 1, height_ratios=[3.2, 1.8], hspace=0.12)
    ax = fig.add_subplot(grid[0])
    zoom_ax = fig.add_subplot(grid[1])

    hist_style = {
        "color": "#2563eb",
        "alpha": 0.70,
        "edgecolor": "#0f172a",
        "linewidth": 1.0,
    }
    ax.hist(probabilities, bins=bins, **hist_style)
    zoom_ax.hist(probabilities, bins=zoom_bins, **hist_style)

    for current_ax in (ax, zoom_ax):
        current_ax.axvspan(
            recommended_threshold,
            max_probability,
            color="#f97316",
            alpha=0.08,
            zorder=0,
        )
        current_ax.axvline(
            base_rate,
            color="#94a3b8",
            linestyle="--",
            linewidth=1.8,
        )
        current_ax.axvline(
            reference_f1_threshold,
            color="#047857",
            linestyle=(0, (1, 2)),
            linewidth=2.2,
        )
        current_ax.axvline(
            recommended_threshold,
            color="#b91c1c",
            linestyle=(0, (1, 2)),
            linewidth=2.2,
        )
        current_ax.grid(axis="y", alpha=0.15, linewidth=0.8)
        current_ax.spines["top"].set_visible(False)
        current_ax.spines["right"].set_visible(False)

    ax.set_xlim(0.0, max_probability)
    ax.set_ylabel("Clientes")
    fig.suptitle("Distribucion de Probabilidades de Churn en Nuevos Clientes", fontsize=17, y=0.97)
    fig.text(
        0.5,
        0.94,
        (
            f"Media predicha {mean_probability:.1%} | Mediana {median_probability:.1%} | "
            f"{clients_above_recommended:,} clientes ({clients_above_recommended / total_clients:.1%}) "
            f"superan el threshold recomendado"
        ).replace(",", "."),
        ha="center",
        va="center",
        fontsize=10,
        color="#334155",
    )

    summary_text = (
        f"Tasa base holdout: {base_rate:.1%}\n"
        f"Threshold F1 ref.: {reference_f1_threshold:.3f} -> {clients_above_reference:,} clientes ({clients_above_reference / total_clients:.1%})\n"
        f"Threshold recomendado: {recommended_threshold:.3f} -> {clients_above_recommended:,} clientes ({clients_above_recommended / total_clients:.1%})\n"
        f"Diferencia entre cortes: {clients_between_thresholds:,} clientes\n"
        f"Churn esperado por suma de probabilidades: {expected_churners:,.0f}"
    ).replace(",", ".")
    ax.text(
        0.985,
        0.96,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "edgecolor": "#cbd5e1",
            "alpha": 0.95,
        },
    )

    legend_handles = [
        Patch(facecolor="#2563eb", edgecolor="#0f172a", alpha=0.70, label="Distribucion de clientes"),
        Line2D([0], [0], color="#94a3b8", linestyle="--", linewidth=1.8, label=f"Tasa base = {base_rate:.3f}"),
        Line2D(
            [0],
            [0],
            color="#047857",
            linestyle=(0, (1, 2)),
            linewidth=2.2,
            label=f"Threshold F1 ref. = {reference_f1_threshold:.3f}",
        ),
        Line2D(
            [0],
            [0],
            color="#b91c1c",
            linestyle=(0, (1, 2)),
            linewidth=2.2,
            label=f"Threshold recomendado = {recommended_threshold:.3f}",
        ),
        Patch(facecolor="#f97316", alpha=0.08, edgecolor="none", label="Zona activable por threshold"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", frameon=True)

    zoom_ax.set_xlim(zoom_min, zoom_max)
    zoom_ax.set_xlabel("Probabilidad de churn")
    zoom_ax.set_ylabel("Clientes")
    zoom_ax.set_title("Zoom en la zona de decision", fontsize=12, pad=8)
    zoom_ax.text(
        0.02,
        0.92,
        (
            f"Entre {reference_f1_threshold:.3f} y {recommended_threshold:.3f} quedan "
            f"{clients_between_thresholds:,} clientes: esta es la diferencia operativa real entre ambos cortes."
        ).replace(",", "."),
        transform=zoom_ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#334155",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#f8fafc",
            "edgecolor": "#cbd5e1",
            "alpha": 0.95,
        },
    )

    zoom_ymax = zoom_ax.get_ylim()[1]
    zoom_ax.annotate(
        f"F1 ref.\n{reference_f1_threshold:.3f}",
        xy=(reference_f1_threshold, zoom_ymax * 0.82),
        xytext=(-28, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9,
        color="#065f46",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#a7f3d0", "alpha": 0.95},
    )
    zoom_ax.annotate(
        f"Recomendado\n{recommended_threshold:.3f}",
        xy=(recommended_threshold, zoom_ymax * 0.92),
        xytext=(28, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=9,
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#fecaca", "alpha": 0.95},
    )

    fig.subplots_adjust(top=0.92, bottom=0.09, left=0.08, right=0.98, hspace=0.14)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_segment_distribution(segment_summary: pd.DataFrame, output_path: Path) -> None:
    ordered = segment_summary.sort_values("probabilidad_media", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=ordered,
        x="segmento_riesgo",
        y="clientes",
        hue="segmento_riesgo",
        dodge=False,
        legend=False,
        ax=ax,
        palette="viridis",
    )
    ax.set_title("Clientes Nuevos por Segmento de Riesgo")
    ax.set_xlabel("Segmento")
    ax.set_ylabel("Clientes")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_top_tiendas(tienda_summary: pd.DataFrame, output_path: Path, top_n: int = 10) -> None:
    top = tienda_summary.head(top_n).sort_values("probabilidad_media")
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(top["tienda_desc"], top["probabilidad_media"], color="#0b6e4f")
    ax.set_title(f"Top {top_n} Tiendas por Riesgo Medio Predicho")
    ax.set_xlabel("Probabilidad media de churn")
    ax.set_ylabel("Tienda")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def estimate_maintenance_counts(
    historical_features: pd.DataFrame,
    historical_preprocessed: pd.DataFrame,
    new_features: pd.DataFrame,
    feature_manifest: dict[str, object],
    historical_churn_probabilities: pd.Series,
    new_churn_probabilities: pd.Series,
) -> tuple[pd.DataFrame, dict[str, object]]:
    selected_features = list(feature_manifest["selected_features"]) + ["churn_probability_feature"]
    categorical_features = [
        column for column in feature_manifest["categorical_features"] if column in selected_features
    ]
    historical_maintenance_features = historical_features.copy()
    historical_maintenance_features["churn_probability_feature"] = historical_churn_probabilities.to_numpy()
    new_maintenance_features = new_features.copy()
    new_maintenance_features["churn_probability_feature"] = new_churn_probabilities.to_numpy()
    artifacts = train_maintenance_forecast_model(
        historical_maintenance_features,
        historical_preprocessed,
        selected_features=selected_features,
        categorical_features=categorical_features,
    )
    forecast = new_features[["registro_id", "customer_id"]].copy()
    forecast_outputs = predict_maintenance_forecast(artifacts, new_maintenance_features)
    forecast["any_revision_probability"] = forecast_outputs["any_revision_probability"].to_numpy()
    forecast["n_mantenimientos_predicho"] = forecast_outputs["expected_revisions"].to_numpy()
    forecast["revisiones_futuras_esperadas"] = forecast_outputs["expected_revisions"].round(2).to_numpy()
    forecast["revisiones_futuras_probables"] = forecast_outputs["probable_revisions"].to_numpy()
    summary = {
        "training_rows": artifacts.training_rows,
        "exact_accuracy": artifacts.metrics["exact_accuracy"],
        "mae_revisions_rounded": artifacts.metrics["mae_revisions"],
        "within_one_revision_rate_rounded": artifacts.metrics["within_one_revision_rate"],
        "mae_revisions": artifacts.metrics["mae_revisions"],
        "within_one_revision_rate": artifacts.metrics["within_one_revision_rate"],
        "mae_structural_revisions": artifacts.metrics["mae_structural_revisions"],
        "mae_expected_revisions": artifacts.metrics["mae_expected_revisions"],
        "within_one_revision_rate_expected": artifacts.metrics["within_one_revision_rate_expected"],
        "group_profile_alignment_mae": artifacts.metrics["group_profile_alignment_mae"],
        "churn_bucket_alignment_mae": artifacts.metrics["churn_bucket_alignment_mae"],
        "prediction_method": "two_stage_revision_forecast_with_churn_caps",
        "prediction_shrinkage": artifacts.prediction_shrinkage,
        "target_mean_n": artifacts.target_mean,
        "structural_mean_prediction": artifacts.metrics["structural_mean_prediction"],
        "adjusted_mean_prediction": artifacts.metrics["adjusted_mean_prediction"],
        "mean_any_revision_probability": artifacts.metrics["mean_any_revision_probability"],
        "predicted_mean_n": float(forecast["n_mantenimientos_predicho"].mean()),
        "predicted_median_n": float(forecast["n_mantenimientos_predicho"].median()),
        "predicted_std_n": float(forecast["n_mantenimientos_predicho"].std(ddof=0)),
        "predicted_share_zero": float((forecast["revisiones_futuras_probables"] == 0).mean()),
        "predicted_share_three_plus": float((forecast["revisiones_futuras_probables"] >= 3).mean()),
        "predicted_share_five_plus": float((forecast["revisiones_futuras_probables"] >= 5).mean()),
        "retention_any_revision_model": {
            "target_definition": "cliente con al menos una revision en los 5 anos posteriores a la venta",
            "validation_rows": artifacts.metrics["validation_rows"],
            "positive_rate": artifacts.metrics["any_revision_positive_rate"],
            "roc_auc": artifacts.metrics["any_revision_roc_auc"],
            "average_precision": artifacts.metrics["any_revision_average_precision"],
            "brier_score": artifacts.metrics["any_revision_brier_score"],
            "optimal_threshold": artifacts.metrics["any_revision_optimal_threshold"],
            "precision_at_optimal_threshold": artifacts.metrics["any_revision_precision_at_optimal_threshold"],
            "recall_at_optimal_threshold": artifacts.metrics["any_revision_recall_at_optimal_threshold"],
            "f1_at_optimal_threshold": artifacts.metrics["any_revision_f1_at_optimal_threshold"],
            "accuracy_at_optimal_threshold": artifacts.metrics["any_revision_accuracy_at_optimal_threshold"],
        },
    }
    return forecast, summary


def build_business_snapshot(
    scored: pd.DataFrame,
    new_features: pd.DataFrame,
    new_preprocessed: pd.DataFrame,
    maintenance_forecast: pd.DataFrame,
) -> pd.DataFrame:
    enrich_columns = [
        "registro_id",
        "customer_id",
        "mantenimiento_medio_coste",
        "mantenimientos_gratuitos",
        "margen_pct_catalogo",
        "comision_marca_pct",
        "gastos_marketing_pct_catalogo",
        "lead_compra",
        "encuesta_cliente_zona_taller",
        "financiacion_marca_flag",
        "extension_financiada_flag",
        "origen_online_flag",
        "seguro_bateria_flag",
        "bundle_postventa_score",
        "engagement_score",
    ]
    base = scored.merge(
        new_features[enrich_columns],
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )
    base = base.merge(
        maintenance_forecast,
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )
    base = base.merge(
        new_preprocessed,
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_pre"),
    )
    base_status = pd.Series(pd.NA, index=base.index, dtype="string")
    if "status_social" in base.columns:
        base_status = base["status_social"].astype("string")
    if "status_social_pre" in base.columns:
        base["status_social_plot"] = base["status_social_pre"].astype("string").fillna(base_status)
    else:
        base["status_social_plot"] = base_status
    if "en_garantia" not in base.columns:
        base["en_garantia"] = pd.NA
    enriched = enrich_business_inputs(base, probability_col="churn_probability")
    enriched["perfil_revision_futura"] = classify_future_revision_profile(enriched["revisiones_futuras_probables"])
    return enriched


def plot_cltv_vs_risk_segment(snapshot: pd.DataFrame, output_path: Path) -> None:
    preferred_order = ["BAJO", "VIGILANCIA", "MEDIO_ALTO", "ALTO", "CRITICO"]
    palette = {
        "BAJO": "#86efac",
        "VIGILANCIA": "#bbf7d0",
        "MEDIO_ALTO": "#fde68a",
        "ALTO": "#fdba74",
        "CRITICO": "#fca5a5",
    }
    plot_df = snapshot[snapshot["segmento_riesgo"].isin(preferred_order)].copy()
    if plot_df.empty:
        return
    present_segments = plot_df["segmento_riesgo"].dropna().astype(str).unique().tolist()
    order = [segment for segment in preferred_order if segment in present_segments]
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.boxplot(
        data=plot_df,
        x="segmento_riesgo",
        y="cltv_total_eur",
        hue="segmento_riesgo",
        order=order,
        palette=palette,
        ax=ax,
        width=0.58,
        fliersize=4,
        legend=False,
    )
    ax.axhline(0, color="#9ca3af", linewidth=1)
    ax.set_title("CLTV por segmento de riesgo", fontsize=16, fontweight="bold")
    ax.set_xlabel("Segmento de riesgo")
    ax.set_ylabel("CLTV estimado (EUR)")
    ax.grid(axis="y", alpha=0.18)

    maxima = float(plot_df["cltv_total_eur"].max()) if plot_df["cltv_total_eur"].notna().any() else 0.0
    label_height = maxima * 1.03 if maxima > 0 else 0.0
    for idx, segment in enumerate(order):
        subset = plot_df[plot_df["segmento_riesgo"] == segment]
        if subset.empty:
            continue
        ax.text(
            idx,
            label_height,
            f"n={len(subset):,}\nmu={subset['cltv_total_eur'].mean():,.0f} EUR",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#6b7280",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_risk_profile(snapshot: pd.DataFrame, output_path: Path) -> None:
    feature_map = {
        "Valor cliente base": "pvp",
        "Margen neto": "margen_eur",
        "Encuesta taller": "encuesta_cliente_zona_taller",
        "Renta estimada": "renta_media_estimada",
        "Kw": "kw",
        "Edad": "edad",
        "Bundle postventa": "bundle_postventa_score",
        "Engagement": "engagement_score",
        "Coste mantenimiento": "mantenimiento_medio_coste",
        "Margen catálogo": "margen_pct_catalogo",
        "Origen online": "origen_online_flag",
        "Financiación marca": "financiacion_marca_flag",
        "Extensión financiada": "extension_financiada_flag",
        "Seguro batería": "seguro_bateria_flag",
    }
    high_mask = snapshot["segmento_riesgo"].isin(["CRITICO", "ALTO"])
    low_mask = snapshot["segmento_riesgo"].isin(["BAJO", "VIGILANCIA"])
    if high_mask.sum() < 25 or low_mask.sum() < 25:
        high_cut = snapshot["churn_probability"].quantile(0.80)
        low_cut = snapshot["churn_probability"].quantile(0.20)
        high_mask = snapshot["churn_probability"] >= high_cut
        low_mask = snapshot["churn_probability"] <= low_cut

    rows = []
    for label, column in feature_map.items():
        if column not in snapshot.columns:
            continue
        series = pd.to_numeric(snapshot[column], errors="coerce")
        valid = series.dropna()
        if valid.empty or valid.max() == valid.min():
            continue
        scaled = (series - valid.min()) / (valid.max() - valid.min())
        high_mean = float(scaled[high_mask].mean())
        low_mean = float(scaled[low_mask].mean())
        rows.append(
            {
                "feature": label,
                "high_mean": high_mean,
                "low_mean": low_mean,
                "gap": abs(high_mean - low_mean),
            }
        )

    profile = pd.DataFrame(rows).sort_values("gap", ascending=False).head(12).sort_values("gap")
    if profile.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 7))
    y = np.arange(len(profile))
    height = 0.36
    ax.barh(y - height / 2, profile["high_mean"], height=height, color="#f87171", label="Alto/Crítico")
    ax.barh(y + height / 2, profile["low_mean"], height=height, color="#86efac", label="Bajo/Vigilancia")
    ax.set_yticks(y)
    ax.set_yticklabels(profile["feature"])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Media normalizada (0 = mínimo cohorte, 1 = máximo)")
    ax.set_title("Perfil comparativo de riesgo", fontsize=16, fontweight="bold")
    ax.grid(axis="x", alpha=0.18)
    ax.legend(frameon=False, loc="lower right")

    for idx, row in enumerate(profile.itertuples(index=False)):
        ax.text(float(row.high_mean) + 0.01, idx - height / 2, f"{row.high_mean:.2f}", va="center", fontsize=8, color="#b91c1c")
        ax.text(float(row.low_mean) + 0.01, idx + height / 2, f"{row.low_mean:.2f}", va="center", fontsize=8, color="#15803d")

    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_category_risk_distribution(snapshot: pd.DataFrame, category_col: str, output_path: Path, title: str) -> None:
    if category_col not in snapshot.columns:
        return
    plot_df = snapshot[[category_col, "churn_probability"]].copy()
    plot_df[category_col] = plot_df[category_col].astype("string").fillna("<NA>")
    top_categories = plot_df[category_col].value_counts().head(8).index
    summary = (
        plot_df[plot_df[category_col].isin(top_categories)]
        .groupby(category_col, observed=False)
        .agg(clientes=("churn_probability", "size"), probabilidad_media=("churn_probability", "mean"))
        .reset_index()
        .sort_values("probabilidad_media", ascending=True)
    )
    if summary.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(summary[category_col].astype(str), summary["probabilidad_media"], color="#60a5fa")
    ax.set_title(title)
    ax.set_xlabel("Probabilidad media de churn")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.18)
    for idx, row in enumerate(summary.itertuples(index=False)):
        ax.text(float(row.probabilidad_media), idx, f"  n={int(row.clientes):,}", va="center", fontsize=8, color="#334155")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_outputs(
    scored: pd.DataFrame,
    priority_clients: pd.DataFrame,
    segment_summary: pd.DataFrame,
    tienda_summary: pd.DataFrame,
    modelo_summary: pd.DataFrame,
    prediction_summary: dict[str, object],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    scored.to_csv(TABLES_DIR / "predicciones_nuevos.csv", index=False)
    priority_clients.to_csv(TABLES_DIR / "clientes_prioridad.csv", index=False)
    segment_summary.to_csv(TABLES_DIR / "segment_summary.csv", index=False)
    tienda_summary.to_csv(TABLES_DIR / "tienda_risk_summary.csv", index=False)
    modelo_summary.to_csv(TABLES_DIR / "modelo_risk_summary.csv", index=False)
    with open(OUTPUT_DIR / "prediction_summary.json", "w", encoding="utf-8") as handle:
        json.dump(prediction_summary, handle, ensure_ascii=False, indent=2)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (
        historical_features,
        historical_preprocessed,
        new_features,
        new_preprocessed,
        feature_manifest,
        training_artifacts,
        evaluation_summary,
        oof_predictions,
    ) = load_inputs()
    raw_new_client_rows = int(len(new_features))
    latest_customer_records = select_latest_customer_records(new_preprocessed)
    categorical_features = feature_manifest["categorical_features"]
    numeric_features = feature_manifest["numeric_features"]
    model_features = feature_manifest["selected_features"]

    typed_new = cast_feature_types(new_features, categorical_features, numeric_features)
    typed_historical = cast_feature_types(historical_features, categorical_features, numeric_features)
    model = joblib.load(
        resolve_artifact_path(training_artifacts["model_paths"]["model_path"], TRAINING_DIR)
    )
    calibrator = None
    calibrator_path = training_artifacts.get("model_paths", {}).get("probability_calibrator_path")
    if calibrator_path:
        resolved_calibrator_path = resolve_artifact_path(calibrator_path, TRAINING_DIR)
        if resolved_calibrator_path.exists():
            calibrator = joblib.load(resolved_calibrator_path)

    probabilities = model.predict_proba(typed_new[model_features])[:, 1]
    if calibrator is not None:
        probabilities = calibrator.predict_proba(probabilities)
    historical_probabilities = model.predict_proba(typed_historical[model_features])[:, 1]
    if calibrator is not None:
        historical_probabilities = calibrator.predict_proba(historical_probabilities)

    base_rate = float(evaluation_summary["global_holdout_metrics"]["observed_churn_rate"])
    recommended_threshold = float(evaluation_summary["recommended_threshold_strategy"]["threshold"])
    threshold_by_group = evaluation_summary["recommended_threshold_strategy"].get("threshold_by_group", {})
    threshold_group_col = evaluation_summary["recommended_threshold_strategy"].get("threshold_group_col")
    reference_f1_threshold = float(evaluation_summary["reference_f1_strategy"]["threshold"])
    decile_edges = build_decile_edges(oof_predictions["oof_probability"])

    scored = build_scored_output(
        new_features=new_features,
        probabilities=probabilities,
        recommended_threshold=recommended_threshold,
        reference_f1_threshold=reference_f1_threshold,
        decile_edges=decile_edges,
        threshold_by_group=threshold_by_group,
        threshold_group_col=threshold_group_col,
    )
    scored = scored.merge(
        latest_customer_records.assign(_keep_latest=True),
        on=["registro_id", "customer_id"],
        how="inner",
        validate="one_to_one",
    ).drop(columns="_keep_latest")

    segment_summary, tienda_summary, modelo_summary = build_summary_tables(scored)
    modelo_summary_estable = modelo_summary[modelo_summary["clientes"] >= 50].copy()
    maintenance_forecast, maintenance_model_summary = estimate_maintenance_counts(
        historical_features,
        historical_preprocessed,
        new_features,
        feature_manifest,
        historical_churn_probabilities=pd.Series(historical_probabilities, index=historical_features.index),
        new_churn_probabilities=pd.Series(probabilities, index=new_features.index),
    )
    business_snapshot = build_business_snapshot(
        scored,
        new_features,
        new_preprocessed,
        maintenance_forecast,
    )
    maintenance_columns = [
        "registro_id",
        "customer_id",
        "any_revision_probability",
        "n_mantenimientos_predicho",
        "revisiones_futuras_esperadas",
        "revisiones_futuras_probables",
        "perfil_revision_futura",
    ]
    scored = scored.merge(
        business_snapshot[maintenance_columns],
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )
    priority_clients = scored.sort_values(
        ["prioridad_contacto", "churn_probability"],
        ascending=[True, False],
    ).copy()

    plot_probability_distribution(
        scored=scored,
        base_rate=base_rate,
        reference_f1_threshold=reference_f1_threshold,
        recommended_threshold=recommended_threshold,
        output_path=OUTPUT_DIR / "probability_distribution_new_clients.png",
    )
    plot_segment_distribution(segment_summary, OUTPUT_DIR / "segment_distribution_new_clients.png")
    plot_top_tiendas(tienda_summary, OUTPUT_DIR / "top_tiendas_riesgo.png")
    plot_cltv_vs_risk_segment(business_snapshot, OUTPUT_DIR / "cltv_vs_risk_segment.png")
    plot_risk_profile(business_snapshot, OUTPUT_DIR / "risk_profile_new_clients.png")
    plot_category_risk_distribution(
        business_snapshot,
        "status_social_plot",
        OUTPUT_DIR / "status_social_risk_distribution.png",
        "Probabilidad media por status social",
    )
    plot_category_risk_distribution(
        business_snapshot,
        "en_garantia",
        OUTPUT_DIR / "en_garantia_risk_distribution.png",
        "Probabilidad media por estado de garantía",
    )

    prediction_summary = {
        "best_model_name": evaluation_summary["best_model_name"],
        "best_model_family": evaluation_summary["best_model_family"],
        "new_clients_scored": int(len(scored)),
        "source_new_client_rows": raw_new_client_rows,
        "duplicate_customer_rows_removed": int(raw_new_client_rows - len(scored)),
        "deduplication_rule": "Se conserva el registro más actual por fecha_venta para cada customer_id.",
        "mean_predicted_churn_probability": float(scored["churn_probability"].mean()),
        "median_predicted_churn_probability": float(scored["churn_probability"].median()),
        "expected_churners_sum_probability": float(scored["churn_probability"].sum()),
        "recommended_threshold": recommended_threshold,
        "recommended_threshold_strategy_type": evaluation_summary["recommended_threshold_strategy"].get("strategy_type", "global_threshold"),
        "recommended_threshold_group_col": threshold_group_col,
        "recommended_threshold_by_group": threshold_by_group,
        "reference_f1_threshold": reference_f1_threshold,
        "clients_above_recommended_threshold": int(scored["expected_churn_flag"].sum()),
        "clients_above_reference_f1_threshold": int(scored["reference_f1_flag"].sum()),
        "mean_estimated_cltv_eur": float(business_snapshot["cltv_total_eur"].mean()),
        "median_estimated_cltv_eur": float(business_snapshot["cltv_total_eur"].median()),
        "maintenance_forecast_model": maintenance_model_summary,
        "segment_distribution": segment_summary.to_dict(orient="records"),
        "top_10_priority_clients": priority_clients.head(10)[
            [
                "registro_id",
                "customer_id",
                "churn_probability",
                "segmento_riesgo",
                "tienda_desc",
                "modelo",
                "any_revision_probability",
                "revisiones_futuras_esperadas",
                "revisiones_futuras_probables",
            ]
        ].to_dict(orient="records"),
        "highest_risk_tiendas": tienda_summary.head(5).to_dict(orient="records"),
        "highest_risk_modelos": modelo_summary_estable.head(5).to_dict(orient="records"),
        "output_files": {
            "probability_distribution_plot": str(OUTPUT_DIR / "probability_distribution_new_clients.png"),
            "segment_distribution_plot": str(OUTPUT_DIR / "segment_distribution_new_clients.png"),
            "top_tiendas_plot": str(OUTPUT_DIR / "top_tiendas_riesgo.png"),
            "cltv_vs_risk_plot": str(OUTPUT_DIR / "cltv_vs_risk_segment.png"),
            "risk_profile_plot": str(OUTPUT_DIR / "risk_profile_new_clients.png"),
            "status_social_risk_distribution_plot": str(OUTPUT_DIR / "status_social_risk_distribution.png"),
            "en_garantia_risk_distribution_plot": str(OUTPUT_DIR / "en_garantia_risk_distribution.png"),
        },
        "key_conclusions": [
            "Las probabilidades se generan con el mismo pipeline validado en entrenamiento y evaluacion, incluyendo la calibracion probabilistica final.",
            f"La politica recomendada usa como base el threshold {recommended_threshold:.2f} para reducir falsos positivos y puede ajustarlo por segmento cuando evaluacion demuestra mejora material.",
            "La segmentacion usa ese threshold recomendado y los deciles del entrenamiento para graduar la intensidad de la accion.",
            "El forecast de revisiones futuras ahora usa un RandomForest regressor sobre cohortes maduras y añade la probabilidad de churn como senal de perfil para evitar salidas planas.",
            "Antes del plan de negocio se estima N, el numero esperado de mantenimientos futuros, para recalcular C(n) y el CLTV en nuevos clientes.",
            "Las nuevas vistas cruzan riesgo con CLTV y con el perfil medio de cliente para priorizar retencion con criterio comercial, no solo probabilistico.",
        ],
    }

    save_outputs(
        scored=scored,
        priority_clients=priority_clients,
        segment_summary=segment_summary,
        tienda_summary=tienda_summary,
        modelo_summary=modelo_summary,
        prediction_summary=prediction_summary,
    )

    print("Prediccion de nuevos clientes completada.")
    print(f"Clientes unicos puntuados: {len(scored)}")
    print(f"Probabilidad media: {scored['churn_probability'].mean():.4f}")
    print(f"Clientes por encima de {recommended_threshold:.2f}: {int(scored['expected_churn_flag'].sum())}")


if __name__ == "__main__":
    main()
