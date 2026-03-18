"""Validacion indirecta del scoring nuevo frente al historico maduro."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.project_paths import (  # noqa: E402
    FEATURE_ENGINEERING_TABLES_DIR,
    PREDICTION_ARTIFACTS_DIR,
    PREDICTION_VALIDATION_DIR,
    PREDICTION_VALIDATION_TABLES_DIR,
    PREDICTION_TABLES_DIR,
    PREPROCESSING_TABLES_DIR,
    STRATEGY_TABLES_DIR,
)

FEATURE_FILE = FEATURE_ENGINEERING_TABLES_DIR / "historico_features.csv"
SUPPORT_FILE = PREPROCESSING_TABLES_DIR / "historico_preprocesado.csv"
PREDICTIONS_FILE = PREDICTION_TABLES_DIR / "predicciones_nuevos.csv"
PREDICTION_SUMMARY_FILE = PREDICTION_ARTIFACTS_DIR / "prediction_summary.json"
STRATEGY_FILE = STRATEGY_TABLES_DIR / "estrategia_clientes.csv"
OUTPUT_DIR = PREDICTION_VALIDATION_DIR
TABLES_DIR = PREDICTION_VALIDATION_TABLES_DIR


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    historical = pd.read_csv(FEATURE_FILE)
    support = pd.read_csv(
        SUPPORT_FILE,
        usecols=["registro_id", "customer_id", "target_mature_400_flag"],
    )
    historical = historical.merge(
        support,
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )
    historical = historical[historical["target_mature_400_flag"].eq(1)].copy()
    predictions = pd.read_csv(PREDICTIONS_FILE)
    strategy = pd.read_csv(STRATEGY_FILE)
    prediction_summary = json.loads(PREDICTION_SUMMARY_FILE.read_text(encoding="utf-8"))
    return historical, predictions, strategy, prediction_summary


def build_dimension_summary(
    historical: pd.DataFrame,
    predictions: pd.DataFrame,
    column: str,
    threshold: float,
    *,
    min_hist_rows: int = 100,
    min_new_rows: int = 30,
) -> tuple[pd.DataFrame, dict[str, float | str]]:
    hist_summary = (
        historical.groupby(column, dropna=False)
        .agg(hist_rows=("churn_400", "size"), hist_churn_rate=("churn_400", "mean"))
        .reset_index()
    )
    pred_summary = (
        predictions.groupby(column, dropna=False)
        .agg(
            new_rows=("churn_probability", "size"),
            pred_mean=("churn_probability", "mean"),
            pred_high_risk_share=("churn_probability", lambda s: (s >= threshold).mean()),
        )
        .reset_index()
    )
    merged = hist_summary.merge(pred_summary, on=column, how="inner")
    merged = merged[(merged["hist_rows"] >= min_hist_rows) & (merged["new_rows"] >= min_new_rows)].copy()
    merged = merged.sort_values("hist_churn_rate", ascending=False).reset_index(drop=True)

    if len(merged) >= 3:
        mean_corr = spearmanr(merged["hist_churn_rate"], merged["pred_mean"])
        high_corr = spearmanr(merged["hist_churn_rate"], merged["pred_high_risk_share"])
        metrics = {
            "column": column,
            "spearman_hist_vs_pred_mean": float(mean_corr.statistic),
            "spearman_hist_vs_pred_mean_pvalue": float(mean_corr.pvalue),
            "spearman_hist_vs_high_risk_share": float(high_corr.statistic),
            "spearman_hist_vs_high_risk_share_pvalue": float(high_corr.pvalue),
        }
    else:
        metrics = {
            "column": column,
            "spearman_hist_vs_pred_mean": float("nan"),
            "spearman_hist_vs_pred_mean_pvalue": float("nan"),
            "spearman_hist_vs_high_risk_share": float("nan"),
            "spearman_hist_vs_high_risk_share_pvalue": float("nan"),
        }
    return merged, metrics


def build_bucket_summary(
    historical: pd.DataFrame,
    predictions: pd.DataFrame,
    raw_col: str,
    bucket_col: str,
    threshold: float,
) -> tuple[pd.DataFrame, dict[str, float | str]]:
    quantiles = historical[raw_col].quantile([0, 0.2, 0.4, 0.6, 0.8, 1.0]).to_numpy()
    edges = np.unique(quantiles)
    historical = historical.copy()
    predictions = predictions.copy()
    historical[bucket_col] = pd.cut(historical[raw_col], bins=edges, include_lowest=True, duplicates="drop")
    predictions[bucket_col] = pd.cut(predictions[raw_col], bins=edges, include_lowest=True, duplicates="drop")

    hist_summary = (
        historical.groupby(bucket_col, observed=False)
        .agg(hist_rows=("churn_400", "size"), hist_churn_rate=("churn_400", "mean"))
        .reset_index()
    )
    pred_summary = (
        predictions.groupby(bucket_col, observed=False)
        .agg(
            new_rows=("churn_probability", "size"),
            pred_mean=("churn_probability", "mean"),
            pred_high_risk_share=("churn_probability", lambda s: (s >= threshold).mean()),
        )
        .reset_index()
    )
    merged = hist_summary.merge(pred_summary, on=bucket_col, how="inner").dropna().reset_index(drop=True)
    mean_corr = spearmanr(merged["hist_churn_rate"], merged["pred_mean"])
    metrics = {
        "column": bucket_col,
        "spearman_hist_vs_pred_mean": float(mean_corr.statistic),
        "spearman_hist_vs_pred_mean_pvalue": float(mean_corr.pvalue),
    }
    return merged, metrics


def build_topk_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    ranked = predictions.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    total_expected = float(ranked["churn_probability"].sum())
    rows = []
    for pct in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
        n_clients = int(len(ranked) * pct)
        top_slice = ranked.head(n_clients)
        expected = float(top_slice["churn_probability"].sum())
        rows.append(
            {
                "top_share": pct,
                "clients": n_clients,
                "mean_probability": float(top_slice["churn_probability"].mean()),
                "expected_churners": expected,
                "share_expected_churners": expected / total_expected,
            }
        )
    return pd.DataFrame(rows)


def build_segment_economics(strategy: pd.DataFrame) -> pd.DataFrame:
    return (
        strategy.groupby("segmento_riesgo", dropna=False)
        .agg(
            clientes=("registro_id", "size"),
            campanas_activas=("campaign_active", "sum"),
            prob_media=("churn_probability", "mean"),
            margen_incremental=("expected_incremental_margin_eur", "sum"),
            margen_campana_medio=("margen_pct_campana", "mean"),
        )
        .reset_index()
        .sort_values("prob_media", ascending=False)
    )


def plot_aggregate_comparison(hist_rate: float, pred_mean: float, pred_high_risk_share: float, threshold: float) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#f7f4ec")
    ax.set_facecolor("#fffdf8")
    labels = ["Churn historico maduro", "Prob. media predicha", f"Share > threshold {threshold:.2f}"]
    values = [hist_rate, pred_mean, pred_high_risk_share]
    colors = ["#1d4ed8", "#0f766e", "#b45309"]
    bars = ax.bar(labels, values, color=colors, width=0.62)
    ax.set_ylim(0, max(values) * 1.35)
    ax.set_ylabel("Proporcion")
    ax.set_title("Validacion agregada de las predicciones nuevas", fontsize=14, fontweight="bold")
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.008, f"{value:.1%}", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "aggregate_rate_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_dimension_scatter(dimension_payloads: dict[str, pd.DataFrame], dimension_metrics: list[dict[str, float | str]]) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#f7f4ec")
    metrics_by_col = {item["column"]: item for item in dimension_metrics}

    for ax, (column, df) in zip(axes.flat, dimension_payloads.items(), strict=True):
        ax.set_facecolor("#fffdf8")
        sns.regplot(
            data=df,
            x="hist_churn_rate",
            y="pred_mean",
            ci=None,
            scatter_kws={"s": df["new_rows"] / 6, "alpha": 0.8, "color": "#1d4ed8"},
            line_kws={"color": "#b45309", "linewidth": 1.8},
            ax=ax,
        )
        for _, row in df.iterrows():
            label = str(row[column])
            ax.annotate(label, (row["hist_churn_rate"], row["pred_mean"]), fontsize=8, alpha=0.85)
        metric = metrics_by_col[column]
        ax.set_title(f"{column} | Spearman={metric['spearman_hist_vs_pred_mean']:.2f}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Tasa de churn historica")
        ax.set_ylabel("Probabilidad media predicha")

    fig.suptitle("Coherencia historico vs prediccion por dimension", fontsize=16, fontweight="bold", color="#111827")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(OUTPUT_DIR / "consistency_scatter_dimensions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_bucket_alignment(pvp_summary: pd.DataFrame, margin_summary: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.patch.set_facecolor("#f7f4ec")

    for ax, df, title in zip(
        axes,
        [pvp_summary, margin_summary],
        ["Alineacion por bucket de PVP", "Alineacion por bucket de margen"],
        strict=True,
    ):
        ax.set_facecolor("#fffdf8")
        x = np.arange(len(df))
        ax.plot(x, df["hist_churn_rate"], marker="o", linewidth=2.4, color="#1d4ed8", label="Historico")
        ax.plot(x, df["pred_mean"], marker="o", linewidth=2.4, color="#0f766e", label="Prediccion nueva")
        ax.set_xticks(x)
        ax.set_xticklabels([str(item) for item in df.iloc[:, 0]], rotation=20, ha="right")
        ax.set_ylabel("Tasa / probabilidad")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "bucket_alignment_price_margin.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_topk_capture(topk_summary: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 5.3))
    fig.patch.set_facecolor("#f7f4ec")
    ax.set_facecolor("#fffdf8")
    ax.plot(topk_summary["top_share"], topk_summary["share_expected_churners"], color="#1d4ed8", marker="o", linewidth=2.6)
    ax.plot([0, 0.5], [0, 0.5], linestyle="--", color="#6b7280", linewidth=1.2, label="Azar")
    for _, row in topk_summary.iterrows():
        ax.text(row["top_share"], row["share_expected_churners"] + 0.015, f"{row['share_expected_churners']:.1%}", ha="center", fontsize=9)
    ax.set_title("Concentracion de churn esperado en el top del ranking", fontsize=14, fontweight="bold")
    ax.set_xlabel("Top % de clientes ordenados por riesgo")
    ax.set_ylabel("Share de churn esperado capturado")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "topk_expected_churn_capture.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_segment_economics(segment_summary: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.patch.set_facecolor("#f7f4ec")

    left, right = axes
    for ax in axes:
        ax.set_facecolor("#fffdf8")

    sns.barplot(
        data=segment_summary,
        x="segmento_riesgo",
        y="prob_media",
        hue="segmento_riesgo",
        palette="crest",
        legend=False,
        ax=left,
    )
    left.set_title("Probabilidad media por segmento", fontsize=13, fontweight="bold")
    left.set_xlabel("")
    left.set_ylabel("Probabilidad de churn")

    sns.barplot(
        data=segment_summary,
        x="segmento_riesgo",
        y="margen_incremental",
        hue="segmento_riesgo",
        palette="flare",
        legend=False,
        ax=right,
    )
    right.set_title("Margen incremental esperado por segmento", fontsize=13, fontweight="bold")
    right.set_xlabel("")
    right.set_ylabel("EUR")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "segment_economics_validation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_outputs(
    aggregate_summary: dict[str, float],
    dimension_tables: dict[str, pd.DataFrame],
    dimension_metrics: list[dict[str, float | str]],
    pvp_summary: pd.DataFrame,
    margin_summary: pd.DataFrame,
    topk_summary: pd.DataFrame,
    segment_summary: pd.DataFrame,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in dimension_tables.items():
        table.to_csv(TABLES_DIR / f"{name}_consistency.csv", index=False)
    pvp_summary.to_csv(TABLES_DIR / "pvp_bucket_alignment.csv", index=False)
    margin_summary.to_csv(TABLES_DIR / "margin_bucket_alignment.csv", index=False)
    topk_summary.to_csv(TABLES_DIR / "topk_capture_summary.csv", index=False)
    segment_summary.to_csv(TABLES_DIR / "segment_economics_summary.csv", index=False)

    payload = {
        "aggregate_summary": aggregate_summary,
        "dimension_metrics": dimension_metrics,
        "topk_summary": topk_summary.to_dict(orient="records"),
        "segment_summary": segment_summary.to_dict(orient="records"),
        "output_dir": str(OUTPUT_DIR.resolve()),
    }
    with open(OUTPUT_DIR / "validation_summary.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def main() -> None:
    historical, predictions, strategy, prediction_summary = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    recommended_threshold = float(prediction_summary["recommended_threshold"])

    aggregate_summary = {
        "historical_mature_churn_rate": float(historical["churn_400"].mean()),
        "new_mean_predicted_probability": float(predictions["churn_probability"].mean()),
        "recommended_threshold": recommended_threshold,
        "new_share_above_recommended_threshold": float((predictions["churn_probability"] >= recommended_threshold).mean()),
    }

    dimension_tables: dict[str, pd.DataFrame] = {}
    dimension_metrics: list[dict[str, float | str]] = []
    for column in ["modelo", "forma_pago", "equipamiento", "tienda_desc"]:
        table, metrics = build_dimension_summary(historical, predictions, column, threshold=recommended_threshold)
        dimension_tables[column] = table
        dimension_metrics.append(metrics)

    pvp_summary, pvp_metrics = build_bucket_summary(
        historical,
        predictions,
        "pvp",
        "pvp_bucket",
        threshold=recommended_threshold,
    )
    margin_summary, margin_metrics = build_bucket_summary(
        historical,
        predictions,
        "margen_eur",
        "margen_bucket",
        threshold=recommended_threshold,
    )
    dimension_metrics.extend([pvp_metrics, margin_metrics])
    topk_summary = build_topk_summary(predictions)
    segment_summary = build_segment_economics(strategy)

    plot_aggregate_comparison(
        aggregate_summary["historical_mature_churn_rate"],
        aggregate_summary["new_mean_predicted_probability"],
        aggregate_summary["new_share_above_recommended_threshold"],
        recommended_threshold,
    )
    plot_dimension_scatter(dimension_tables, dimension_metrics)
    plot_bucket_alignment(pvp_summary, margin_summary)
    plot_topk_capture(topk_summary)
    plot_segment_economics(segment_summary)
    write_outputs(
        aggregate_summary,
        dimension_tables,
        dimension_metrics,
        pvp_summary,
        margin_summary,
        topk_summary,
        segment_summary,
    )
    print(f"Validation outputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
