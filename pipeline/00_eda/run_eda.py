"""EDA reproducible sobre historico y nuevos clientes antes de transformar datos."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.project_paths import EDA_ARTIFACTS_DIR, EDA_TABLES_DIR, RAW_DATA_DIR  # noqa: E402


HISTORICAL_FILE = RAW_DATA_DIR / "bq-results-20260211-093843-1770799837095.csv"
NEW_CLIENTS_FILE = RAW_DATA_DIR / "nuevos_clientes.csv"
COSTS_FILE = RAW_DATA_DIR / "Costes.csv"

OUTPUT_DIR = EDA_ARTIFACTS_DIR
TABLES_DIR = EDA_TABLES_DIR
TARGET_COL = "Churn_400"

NUMERIC_EDA_COLUMNS = [
    "Edad",
    "PVP",
    "RENTA_MEDIA_ESTIMADA",
    "Kw",
    "Revisiones",
    "km_ultima_revision",
    "Km_medio_por_revision",
    "Margen_eur",
    "Margen_eur_bruto",
    "DAYS_LAST_SERVICE",
    "ENCUESTA_CLIENTE_ZONA_TALLER",
    "MANTENIMIENTO_GRATUITO",
]
CATEGORICAL_EDA_COLUMNS = [
    "MOTIVO_VENTA",
    "FORMA_PAGO",
    "EXTENSION_GARANTIA",
    "SEGURO_BATERIA_LARGO_PLAZO",
    "EN_GARANTIA",
    "GENERO",
    "STATUS_SOCIAL",
    "Modelo",
    "TIPO_CARROCERIA",
    "Fuel",
    "TRANSMISION_ID",
    "Equipamiento",
    "QUEJA",
    "TIENDA_DESC",
    "PROV_DESC",
    "ZONA",
    "Origen",
]
ZERO_RELEVANT_COLUMNS = [
    "COSTE_VENTA_NO_IMPUESTOS",
    "RENTA_MEDIA_ESTIMADA",
    "ENCUESTA_CLIENTE_ZONA_TALLER",
    "MANTENIMIENTO_GRATUITO",
    "Revisiones",
    "Km_medio_por_revision",
    "km_ultima_revision",
]
def load_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def coerce_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def available_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    return [column for column in columns if column in df.columns]


def build_column_profile(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    total_rows = len(df)
    for column in df.columns:
        series = df[column]
        non_null = int(series.notna().sum())
        missing = int(series.isna().sum())
        top_values = series.astype("string").fillna("<NA>").value_counts(dropna=False).head(5)
        rows.append(
            {
                "dataset": dataset_name,
                "column": column,
                "dtype": str(series.dtype),
                "rows": total_rows,
                "non_null_rows": non_null,
                "missing_rows": missing,
                "missing_pct": missing / total_rows if total_rows else 0.0,
                "nunique": int(series.nunique(dropna=True)),
                "sample_top_values": " | ".join(f"{idx}:{int(value)}" for idx, value in top_values.items()),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["missing_pct", "nunique"], ascending=[False, False])
        .reset_index(drop=True)
    )


def build_numeric_summary(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    numeric = df.select_dtypes(include=["number"]).copy()
    if numeric.empty:
        return pd.DataFrame(
            columns=[
                "dataset",
                "column",
                "count",
                "mean",
                "std",
                "min",
                "p25",
                "median",
                "p75",
                "max",
            ]
        )
    summary = (
        numeric.describe(percentiles=[0.25, 0.5, 0.75])
        .T.reset_index()
        .rename(columns={"index": "column", "50%": "median", "25%": "p25", "75%": "p75"})
    )
    summary.insert(0, "dataset", dataset_name)
    return summary


def build_schema_comparison(historical: pd.DataFrame, new_clients: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    all_columns = sorted(set(historical.columns).union(new_clients.columns))
    for column in all_columns:
        rows.append(
            {
                "column": column,
                "in_historical": column in historical.columns,
                "in_new_clients": column in new_clients.columns,
                "historical_dtype": str(historical[column].dtype) if column in historical.columns else "",
                "new_clients_dtype": str(new_clients[column].dtype) if column in new_clients.columns else "",
                "dtype_match": (
                    str(historical[column].dtype) == str(new_clients[column].dtype)
                    if column in historical.columns and column in new_clients.columns
                    else False
                ),
            }
        )
    return pd.DataFrame(rows)


def build_top_categories(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    categorical_columns = df.select_dtypes(exclude=["number"]).columns.tolist()
    for column in categorical_columns:
        counts = df[column].astype("string").fillna("<NA>").value_counts(dropna=False).head(10)
        for rank, (value, count) in enumerate(counts.items(), start=1):
            rows.append(
                {
                    "dataset": dataset_name,
                    "column": column,
                    "rank": rank,
                    "value": value,
                    "rows": int(count),
                    "share": float(count / len(df)) if len(df) else 0.0,
                }
            )
    return pd.DataFrame(rows)


def plot_missingness(profile: pd.DataFrame, title: str, output_path: Path) -> None:
    top = profile.sort_values("missing_pct", ascending=False).head(20).sort_values("missing_pct")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["column"], top["missing_pct"], color="#b45309")
    ax.set_title(title)
    ax.set_xlabel("Missing share")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_pvp_comparison(historical: pd.DataFrame, new_clients: pd.DataFrame, output_path: Path) -> None:
    hist_pvp = coerce_numeric(historical, "PVP").dropna()
    new_pvp = coerce_numeric(new_clients, "PVP").dropna()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(hist_pvp, bins=30, alpha=0.55, label="historical", color="#0f766e", density=True)
    ax.hist(new_pvp, bins=30, alpha=0.55, label="new_clients", color="#1d4ed8", density=True)
    ax.set_title("PVP distribution: historical vs new clients")
    ax.set_xlabel("PVP")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_target_distribution(historical: pd.DataFrame, output_path: Path) -> dict[str, float]:
    target = historical[TARGET_COL].astype("string").fillna("<NA>").value_counts(dropna=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(target.index.astype(str), target.values, color=["#0b6e4f", "#b91c1c", "#6b7280"][: len(target)])
    ax.set_title("Historical target distribution")
    ax.set_xlabel(TARGET_COL)
    ax.set_ylabel("Rows")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    total = int(target.sum())
    return {str(label): float(value / total) for label, value in target.items()} if total else {}


def plot_top_models(historical: pd.DataFrame, new_clients: pd.DataFrame, output_path: Path) -> None:
    hist_counts = historical["Modelo"].astype("string").fillna("<NA>").value_counts().head(12)
    new_counts = new_clients["Modelo"].astype("string").fillna("<NA>").value_counts().head(12)
    models = sorted(set(hist_counts.index).union(new_counts.index))
    plot_df = pd.DataFrame(
        {
            "Modelo": models,
            "historical": [int(hist_counts.get(model, 0)) for model in models],
            "new_clients": [int(new_counts.get(model, 0)) for model in models],
        }
    ).sort_values("historical", ascending=False)
    fig, ax = plt.subplots(figsize=(12, 6))
    x = range(len(plot_df))
    ax.bar([idx - 0.2 for idx in x], plot_df["historical"], width=0.4, label="historical", color="#0f766e")
    ax.bar([idx + 0.2 for idx in x], plot_df["new_clients"], width=0.4, label="new_clients", color="#1d4ed8")
    ax.set_xticks(list(x))
    ax.set_xticklabels(plot_df["Modelo"], rotation=35, ha="right")
    ax.set_title("Top model mix before preprocessing")
    ax.set_ylabel("Rows")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_missing_zero_matrix(historical: pd.DataFrame, new_clients: pd.DataFrame) -> pd.DataFrame:
    rows = []
    candidate_columns = sorted(
        set(historical.columns).intersection(new_clients.columns).intersection(ZERO_RELEVANT_COLUMNS + NUMERIC_EDA_COLUMNS)
    )
    for column in candidate_columns:
        hist_series = coerce_numeric(historical, column)
        new_series = coerce_numeric(new_clients, column)
        rows.append(
            {
                "column": column,
                "historical_missing_pct": float(hist_series.isna().mean()),
                "historical_zero_pct": float(hist_series.fillna(np.nan).eq(0).mean()),
                "new_clients_missing_pct": float(new_series.isna().mean()),
                "new_clients_zero_pct": float(new_series.fillna(np.nan).eq(0).mean()),
                "relevance_score": float(
                    hist_series.isna().mean()
                    + new_series.isna().mean()
                    + hist_series.fillna(np.nan).eq(0).mean()
                    + new_series.fillna(np.nan).eq(0).mean()
                ),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "column",
                "historical_missing_pct",
                "historical_zero_pct",
                "new_clients_missing_pct",
                "new_clients_zero_pct",
                "relevance_score",
            ]
        )
    return pd.DataFrame(rows).sort_values("relevance_score", ascending=False)


def plot_missing_zero_overview(missing_zero_df: pd.DataFrame, output_path: Path) -> None:
    top = missing_zero_df.head(12).copy()
    if top.empty:
        return
    heatmap = top.set_index("column")[
        [
            "historical_missing_pct",
            "historical_zero_pct",
            "new_clients_missing_pct",
            "new_clients_zero_pct",
        ]
    ]
    heatmap.columns = [
        "Hist missing",
        "Hist zero",
        "New missing",
        "New zero",
    ]
    fig, ax = plt.subplots(figsize=(10, max(5, len(top) * 0.52)))
    sns.heatmap(heatmap, annot=True, fmt=".0%", cmap="YlOrBr", linewidths=0.5, cbar=True, ax=ax)
    ax.set_title("Missing y ceros en variables sensibles")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_numeric_distributions(historical: pd.DataFrame, output_path: Path) -> None:
    columns = available_columns(historical, NUMERIC_EDA_COLUMNS)
    if not columns:
        return
    n_cols = 3
    n_rows = math.ceil(len(columns) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4.2 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    fig.suptitle("Distribuciones de Variables Numéricas", fontsize=17, fontweight="bold")

    for ax, column in zip(axes_flat, columns):
        series = coerce_numeric(historical, column).dropna()
        if series.empty:
            ax.set_visible(False)
            continue
        bins = min(35, max(10, int(series.nunique() ** 0.5)))
        ax.hist(series, bins=bins, color="#60a5fa", alpha=0.85, edgecolor="white", linewidth=0.5)
        mean_value = float(series.mean())
        median_value = float(series.median())
        ax.axvline(mean_value, color="#ef4444", linestyle="--", linewidth=1.6, label=f"Media={mean_value:.0f}")
        ax.axvline(median_value, color="#f59e0b", linestyle="-", linewidth=1.6, label=f"Mediana={median_value:.0f}")
        ax.set_title(column, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.18)
        ax.legend(loc="upper right", fontsize=7, frameon=False)

    for ax in axes_flat[len(columns) :]:
        ax.set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_categorical_distributions(historical: pd.DataFrame, output_path: Path) -> None:
    columns = available_columns(historical, CATEGORICAL_EDA_COLUMNS)
    if not columns:
        return
    n_cols = 3
    n_rows = math.ceil(len(columns) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3.8 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    fig.suptitle("Distribuciones de Variables Categóricas", fontsize=17, fontweight="bold")

    for ax, column in zip(axes_flat, columns):
        counts = historical[column].astype("string").fillna("<NA>").value_counts(dropna=False).head(8)
        order = counts.sort_values().index
        ordered_counts = counts.reindex(order)
        ax.barh(order.astype(str), ordered_counts.values, color="#4ea1df")
        ax.set_title(column, fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.18)
        for idx, value in enumerate(ordered_counts.values):
            ax.text(value, idx, f" {int(value):,}", va="center", fontsize=7, color="#334155")

    for ax in axes_flat[len(columns) :]:
        ax.set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_numeric_bivariate(historical: pd.DataFrame, output_path: Path) -> None:
    columns = available_columns(historical, NUMERIC_EDA_COLUMNS)
    target = historical[TARGET_COL].astype("string").map({"N": "No Churn", "Y": "Churn"})
    valid_target = target.dropna()
    if valid_target.nunique() < 2:
        return

    n_cols = 4
    n_rows = math.ceil(len(columns) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4.0 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    fig.suptitle("Distribución por Grupo: No Churn vs Churn", fontsize=17, fontweight="bold")

    for ax, column in zip(axes_flat, columns):
        series = coerce_numeric(historical, column)
        plot_df = pd.DataFrame({"target": target, "value": series}).dropna()
        if plot_df.empty or plot_df["target"].nunique() < 2:
            ax.set_visible(False)
            continue
        sns.boxplot(
            data=plot_df,
            x="target",
            y="value",
            hue="target",
            order=["No Churn", "Churn"],
            palette=["#34d399", "#f87171"],
            ax=ax,
            width=0.55,
            fliersize=3,
            legend=False,
        )
        ax.set_title(column, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.grid(axis="y", alpha=0.15)

    for ax in axes_flat[len(columns) :]:
        ax.set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_categorical_bivariate(historical: pd.DataFrame, output_path: Path) -> None:
    columns = available_columns(historical, CATEGORICAL_EDA_COLUMNS[:12])
    target = historical[TARGET_COL].astype("string").map({"N": 0, "Y": 1})
    if target.dropna().nunique() < 2:
        return

    n_cols = 3
    n_rows = math.ceil(len(columns) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4.2 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    fig.suptitle("Tasa de Churn por Categoría", fontsize=17, fontweight="bold")

    for ax, column in zip(axes_flat, columns):
        plot_df = pd.DataFrame(
            {
                "category": historical[column].astype("string").fillna("<NA>"),
                "target": target,
            }
        ).dropna()
        if plot_df.empty:
            ax.set_visible(False)
            continue
        top_categories = plot_df["category"].value_counts().head(8).index
        summary = (
            plot_df[plot_df["category"].isin(top_categories)]
            .groupby("category", observed=False)
            .agg(rows=("target", "size"), churn_rate=("target", "mean"))
            .reset_index()
            .sort_values("churn_rate", ascending=True)
        )
        sns.barplot(data=summary, x="churn_rate", y="category", color="#fb923c", ax=ax)
        ax.set_title(column, fontsize=10, fontweight="bold")
        ax.set_xlabel("Tasa de churn")
        ax.set_ylabel("")
        ax.grid(axis="x", alpha=0.15)
        for idx, row in enumerate(summary.itertuples(index=False)):
            ax.text(float(row.churn_rate), idx, f"  n={int(row.rows):,}", va="center", fontsize=7, color="#475569")

    for ax in axes_flat[len(columns) :]:
        ax.set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(historical: pd.DataFrame, output_path: Path) -> None:
    columns = available_columns(historical, NUMERIC_EDA_COLUMNS)
    numeric_df = historical[columns].apply(pd.to_numeric, errors="coerce")
    numeric_df["Churn"] = historical[TARGET_COL].map({"N": 0, "Y": 1})
    corr = numeric_df.corr(numeric_only=True)
    if corr.empty or "Churn" not in corr.columns:
        return
    chosen = corr["Churn"].abs().sort_values(ascending=False).head(12).index.tolist()
    matrix = corr.loc[chosen, chosen]
    mask = np.triu(np.ones_like(matrix, dtype=bool))
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(
        matrix,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Matriz de Correlación con foco en churn", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def build_outlier_summary(historical: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in available_columns(historical, NUMERIC_EDA_COLUMNS):
        series = coerce_numeric(historical, column).dropna()
        if len(series) < 10:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (series < lower) | (series > upper)
        rows.append(
            {
                "column": column,
                "outlier_rows": int(outlier_mask.sum()),
                "outlier_share": float(outlier_mask.mean()),
                "lower_bound": lower,
                "upper_bound": upper,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["column", "outlier_rows", "outlier_share", "lower_bound", "upper_bound"])
    return pd.DataFrame(rows).sort_values("outlier_share", ascending=False)


def plot_outlier_overview(outlier_summary: pd.DataFrame, output_path: Path) -> None:
    top = outlier_summary.head(12).sort_values("outlier_share")
    if top.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["column"], top["outlier_share"], color="#f97316")
    ax.set_title("Share de outliers por variable numérica")
    ax.set_xlabel("Outlier share (IQR)")
    ax.set_xlim(0, min(1.0, top["outlier_share"].max() * 1.15))
    ax.grid(axis="x", alpha=0.18)
    for idx, row in enumerate(top.itertuples(index=False)):
        ax.text(float(row.outlier_share), idx, f" {row.outlier_share:.1%}", va="center", fontsize=8, color="#7c2d12")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_temporal_patterns(historical: pd.DataFrame, output_path: Path) -> None:
    dates = pd.to_datetime(historical["Sales_Date"], dayfirst=True, errors="coerce")
    base_dates = pd.to_datetime(historical["BASE_DATE"], dayfirst=True, errors="coerce")
    target = historical[TARGET_COL].map({"N": 0, "Y": 1})
    valid = pd.DataFrame({"fecha_venta": dates, "fecha_base": base_dates, "target": target}).dropna()
    if valid.empty:
        return
    valid["anio_venta"] = valid["fecha_venta"].dt.year
    valid["antiguedad_anios"] = ((valid["fecha_base"] - valid["fecha_venta"]).dt.days / 365.25).clip(lower=0)
    valid["antiguedad_bucket"] = pd.cut(
        valid["antiguedad_anios"],
        bins=[-0.01, 1, 2, 3, 4, 5, np.inf],
        labels=["0-1a", "1-2a", "2-3a", "3-4a", "4-5a", "5+a"],
    )
    baseline = float(valid["target"].mean())

    by_year = (
        valid.groupby("anio_venta", observed=False)
        .agg(churn_rate=("target", "mean"), rows=("target", "size"))
        .reset_index()
        .sort_values("anio_venta")
    )
    by_age = (
        valid.groupby("antiguedad_bucket", observed=False)
        .agg(churn_rate=("target", "mean"), rows=("target", "size"))
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=by_year, x="anio_venta", y="churn_rate", color="#4ea1df", ax=axes[0])
    axes[0].axhline(baseline, color="#f87171", linestyle="--", linewidth=1.8)
    axes[0].set_title("Tasa de churn por año de venta")
    axes[0].set_xlabel("Año de venta")
    axes[0].set_ylabel("Tasa de churn")
    axes[0].grid(axis="y", alpha=0.18)

    sns.barplot(data=by_age, x="antiguedad_bucket", y="churn_rate", color="#f59e0b", ax=axes[1])
    axes[1].axhline(baseline, color="#f87171", linestyle="--", linewidth=1.8)
    axes[1].set_title("Tasa de churn por antigüedad")
    axes[1].set_xlabel("Antigüedad vehículo")
    axes[1].set_ylabel("Tasa de churn")
    axes[1].grid(axis="y", alpha=0.18)

    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_model_churn_overview(historical: pd.DataFrame, new_clients: pd.DataFrame, output_path: Path) -> None:
    hist_counts = historical["Modelo"].astype("string").fillna("<NA>").value_counts().head(10)
    new_counts = new_clients["Modelo"].astype("string").fillna("<NA>").value_counts().head(10)
    top_models = hist_counts.index.tolist()
    mix_df = pd.DataFrame(
        {
            "Modelo": top_models,
            "Histórico": [int(hist_counts.get(model, 0)) for model in top_models],
            "Nuevos": [int(new_counts.get(model, 0)) for model in top_models],
        }
    )
    target = historical[TARGET_COL].map({"N": 0, "Y": 1})
    rate_df = (
        historical.assign(_target=target)
        .loc[historical["Modelo"].astype("string").isin(top_models)]
        .groupby("Modelo", observed=False)
        .agg(rows=("_target", "size"), churn_rate=("_target", "mean"))
        .reset_index()
        .sort_values("churn_rate")
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    x = np.arange(len(mix_df))
    axes[0].bar(x - 0.18, mix_df["Histórico"], width=0.36, color="#0f766e", label="Histórico")
    axes[0].bar(x + 0.18, mix_df["Nuevos"], width=0.36, color="#2563eb", label="Nuevos")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mix_df["Modelo"], rotation=35, ha="right")
    axes[0].set_title("Mix de modelos más frecuentes")
    axes[0].set_ylabel("Clientes")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.15)

    axes[1].barh(rate_df["Modelo"], rate_df["churn_rate"], color="#ef4444")
    axes[1].set_title("Tasa histórica de churn por modelo")
    axes[1].set_xlabel("Tasa de churn")
    axes[1].grid(axis="x", alpha=0.15)
    for idx, row in enumerate(rate_df.itertuples(index=False)):
        axes[1].text(float(row.churn_rate), idx, f" {row.churn_rate:.1%}", va="center", fontsize=8, color="#7f1d1d")

    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_outputs(
    historical_profile: pd.DataFrame,
    new_profile: pd.DataFrame,
    schema_comparison: pd.DataFrame,
    historical_numeric: pd.DataFrame,
    new_numeric: pd.DataFrame,
    historical_categories: pd.DataFrame,
    new_categories: pd.DataFrame,
    summary: dict[str, object],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    historical_profile.to_csv(TABLES_DIR / "historical_column_profile.csv", index=False)
    new_profile.to_csv(TABLES_DIR / "new_clients_column_profile.csv", index=False)
    schema_comparison.to_csv(TABLES_DIR / "schema_comparison.csv", index=False)
    historical_numeric.to_csv(TABLES_DIR / "historical_numeric_summary.csv", index=False)
    new_numeric.to_csv(TABLES_DIR / "new_clients_numeric_summary.csv", index=False)
    historical_categories.to_csv(TABLES_DIR / "historical_top_categories.csv", index=False)
    new_categories.to_csv(TABLES_DIR / "new_clients_top_categories.csv", index=False)
    with open(OUTPUT_DIR / "eda_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)


def main() -> None:
    historical = load_dataset(HISTORICAL_FILE)
    new_clients = load_dataset(NEW_CLIENTS_FILE)
    costs = load_dataset(COSTS_FILE)

    historical_profile = build_column_profile(historical, "historical")
    new_profile = build_column_profile(new_clients, "new_clients")
    schema_comparison = build_schema_comparison(historical, new_clients)
    historical_numeric = build_numeric_summary(historical, "historical")
    new_numeric = build_numeric_summary(new_clients, "new_clients")
    historical_categories = build_top_categories(historical, "historical")
    new_categories = build_top_categories(new_clients, "new_clients")
    missing_zero_df = build_missing_zero_matrix(historical, new_clients)
    outlier_summary = build_outlier_summary(historical)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_missingness(historical_profile, "Historical raw data missingness", OUTPUT_DIR / "historical_missingness_top20.png")
    plot_missingness(new_profile, "New clients raw data missingness", OUTPUT_DIR / "new_clients_missingness_top20.png")
    plot_pvp_comparison(historical, new_clients, OUTPUT_DIR / "pvp_distribution_raw.png")
    target_distribution = plot_target_distribution(historical, OUTPUT_DIR / "historical_target_distribution.png")
    plot_top_models(historical, new_clients, OUTPUT_DIR / "top_models_raw.png")

    plot_missing_zero_overview(missing_zero_df, OUTPUT_DIR / "missing_zero_overview.png")
    plot_numeric_distributions(historical, OUTPUT_DIR / "numeric_distributions_grid.png")
    plot_categorical_distributions(historical, OUTPUT_DIR / "categorical_distributions_grid.png")
    plot_numeric_bivariate(historical, OUTPUT_DIR / "numeric_bivariate_churn.png")
    plot_categorical_bivariate(historical, OUTPUT_DIR / "categorical_bivariate_churn.png")
    plot_correlation_heatmap(historical, OUTPUT_DIR / "correlation_heatmap_churn.png")
    plot_outlier_overview(outlier_summary, OUTPUT_DIR / "outlier_overview.png")
    plot_temporal_patterns(historical, OUTPUT_DIR / "temporal_churn_patterns.png")
    plot_model_churn_overview(historical, new_clients, OUTPUT_DIR / "model_churn_overview.png")

    summary = {
        "historical_rows": int(len(historical)),
        "new_clients_rows": int(len(new_clients)),
        "cost_rows": int(len(costs)),
        "historical_columns": int(len(historical.columns)),
        "new_clients_columns": int(len(new_clients.columns)),
        "cost_columns": int(len(costs.columns)),
        "historical_duplicate_code_rows": int(historical["CODE"].duplicated().sum()) if "CODE" in historical.columns else 0,
        "new_clients_duplicate_code_rows": int(new_clients["CODE"].duplicated().sum()) if "CODE" in new_clients.columns else 0,
        "shared_columns_between_historical_and_new": int(schema_comparison["in_historical"].eq(True).mul(schema_comparison["in_new_clients"].eq(True)).sum()),
        "historical_only_columns": schema_comparison.loc[schema_comparison["in_historical"] & ~schema_comparison["in_new_clients"], "column"].tolist(),
        "new_only_columns": schema_comparison.loc[~schema_comparison["in_historical"] & schema_comparison["in_new_clients"], "column"].tolist(),
        "historical_target_distribution": target_distribution,
        "highest_missing_columns_historical": historical_profile.head(10)[["column", "missing_pct"]].to_dict(orient="records"),
        "highest_missing_columns_new_clients": new_profile.head(10)[["column", "missing_pct"]].to_dict(orient="records"),
        "highest_zero_or_missing_columns": missing_zero_df.head(10)[
            ["column", "historical_missing_pct", "historical_zero_pct", "new_clients_missing_pct", "new_clients_zero_pct"]
        ].to_dict(orient="records"),
        "highest_outlier_share_columns": outlier_summary.head(10)[["column", "outlier_share"]].to_dict(orient="records"),
        "output_files": {
            "historical_column_profile": str(TABLES_DIR / "historical_column_profile.csv"),
            "new_clients_column_profile": str(TABLES_DIR / "new_clients_column_profile.csv"),
            "schema_comparison": str(TABLES_DIR / "schema_comparison.csv"),
            "historical_numeric_summary": str(TABLES_DIR / "historical_numeric_summary.csv"),
            "new_clients_numeric_summary": str(TABLES_DIR / "new_clients_numeric_summary.csv"),
            "historical_top_categories": str(TABLES_DIR / "historical_top_categories.csv"),
            "new_clients_top_categories": str(TABLES_DIR / "new_clients_top_categories.csv"),
            "historical_missingness_plot": str(OUTPUT_DIR / "historical_missingness_top20.png"),
            "new_clients_missingness_plot": str(OUTPUT_DIR / "new_clients_missingness_top20.png"),
            "missing_zero_overview_plot": str(OUTPUT_DIR / "missing_zero_overview.png"),
            "numeric_distributions_plot": str(OUTPUT_DIR / "numeric_distributions_grid.png"),
            "categorical_distributions_plot": str(OUTPUT_DIR / "categorical_distributions_grid.png"),
            "numeric_bivariate_plot": str(OUTPUT_DIR / "numeric_bivariate_churn.png"),
            "categorical_bivariate_plot": str(OUTPUT_DIR / "categorical_bivariate_churn.png"),
            "correlation_heatmap_plot": str(OUTPUT_DIR / "correlation_heatmap_churn.png"),
            "outlier_overview_plot": str(OUTPUT_DIR / "outlier_overview.png"),
            "temporal_patterns_plot": str(OUTPUT_DIR / "temporal_churn_patterns.png"),
            "pvp_distribution_plot": str(OUTPUT_DIR / "pvp_distribution_raw.png"),
            "historical_target_distribution_plot": str(OUTPUT_DIR / "historical_target_distribution.png"),
            "top_models_plot": str(OUTPUT_DIR / "top_models_raw.png"),
            "model_churn_overview_plot": str(OUTPUT_DIR / "model_churn_overview.png"),
        },
        "key_findings": [
            "El EDA ahora cubre estructura, distribuciones, relación con churn, correlaciones, outliers y patrones temporales en una sola ejecución.",
            "Las vistas de missing y ceros separan problemas de dato ausente frente a señales plausibles pero degeneradas por ceros estructurales.",
            "Las bivariantes y la vista temporal permiten validar si el churn cambia con antigüedad, año de venta o por categorías comerciales antes del modelado.",
        ],
    }

    save_outputs(
        historical_profile=historical_profile,
        new_profile=new_profile,
        schema_comparison=schema_comparison,
        historical_numeric=historical_numeric,
        new_numeric=new_numeric,
        historical_categories=historical_categories,
        new_categories=new_categories,
        summary=summary,
    )

    print("EDA completado.")
    print(f"Histórico: {len(historical)} filas | Nuevos clientes: {len(new_clients)} filas")


if __name__ == "__main__":
    main()
