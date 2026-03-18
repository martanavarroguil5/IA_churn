"""Explicabilidad agrupada y drivers direccionales del modelo operativo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.project_paths import (  # noqa: E402
    FEATURE_ENGINEERING_TABLES_DIR,
    PREPROCESSING_TABLES_DIR,
    TRAINING_ARTIFACTS_DIR,
    TRAINING_EXPLAINABILITY_DIR,
    TRAINING_EXPLAINABILITY_TABLES_DIR,
)

MODEL_PATH = TRAINING_ARTIFACTS_DIR / "best_model.joblib"
HIST_FILE = FEATURE_ENGINEERING_TABLES_DIR / "historico_features.csv"
SUPPORT_FILE = PREPROCESSING_TABLES_DIR / "historico_preprocesado.csv"
OUTPUT_DIR = TRAINING_EXPLAINABILITY_DIR
TABLES_DIR = TRAINING_EXPLAINABILITY_TABLES_DIR

GROUP_PRIORITY = [
    "modelo",
    "forma_pago",
    "equipamiento",
    "fuel",
    "origen",
    "tienda_desc",
    "valor_cliente_segmento",
    "perfil_postventa_segmento",
    "margen_neto_segmento",
    "pvp_segmento",
]


def load_data() -> tuple[object, pd.DataFrame]:
    model = joblib.load(MODEL_PATH)
    historical = pd.read_csv(HIST_FILE)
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
    historical = historical[historical["target_mature_400_flag"].eq(1)].reset_index(drop=True)
    return model, historical


def extract_feature_importance(model: object, historical: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fitted_pipelines = [item.estimator for item in model.calibrated_classifiers_]
    preprocessor = fitted_pipelines[0].named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    calibrated_estimators = [pipeline.named_steps["model"] for pipeline in fitted_pipelines]
    importances = np.mean([est.feature_importances_ for est in calibrated_estimators], axis=0)

    feature_table = pd.DataFrame(
        {
            "feature_name": feature_names,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)

    def collapse_feature(name: str) -> str:
        cleaned = name
        if cleaned.startswith("categorical__"):
            cleaned = cleaned.replace("categorical__", "")
            return cleaned.split("_", 1)[0]
        if cleaned.startswith("numeric__"):
            return cleaned.replace("numeric__", "")
        return cleaned

    feature_table["feature_group"] = feature_table["feature_name"].map(collapse_feature)
    group_table = (
        feature_table.groupby("feature_group", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    return feature_table, group_table


def build_directional_effects(model: object, historical: pd.DataFrame) -> pd.DataFrame:
    model_features = model.calibrated_classifiers_[0].estimator.feature_names_in_.tolist()
    scored = historical.copy()
    scored["predicted_probability"] = model.predict_proba(historical[model_features])[:, 1]
    global_mean = float(scored["predicted_probability"].mean())

    records: list[dict[str, object]] = []
    for column in GROUP_PRIORITY:
        if column not in scored.columns:
            continue
        summary = (
            scored.groupby(column, dropna=False)
            .agg(
                rows=("predicted_probability", "size"),
                mean_probability=("predicted_probability", "mean"),
            )
            .reset_index()
        )
        summary = summary[summary["rows"] >= 250].copy()
        if summary.empty:
            continue
        summary["risk_delta"] = summary["mean_probability"] - global_mean
        summary["feature"] = column
        summary["feature_value"] = summary[column].astype(str)
        records.extend(summary[["feature", "feature_value", "rows", "mean_probability", "risk_delta"]].to_dict(orient="records"))

    directional = pd.DataFrame(records)
    positive = directional.sort_values("risk_delta", ascending=False).head(10)
    negative = directional.sort_values("risk_delta", ascending=True).head(10)
    chart = pd.concat([negative, positive], ignore_index=True)
    chart["label"] = chart["feature"] + " = " + chart["feature_value"]
    return chart, global_mean


def plot_feature_importance(group_table: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    top = group_table.head(15).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor("#f7f4ec")
    ax.set_facecolor("#fffdf8")
    ax.barh(top["feature_group"], top["importance"], color="#1d4ed8")
    ax.set_title("Feature importance del modelo final", fontsize=15, fontweight="bold")
    ax.set_xlabel("Importancia agregada")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance_grouped.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_directional_effects(chart: pd.DataFrame, global_mean: float) -> None:
    sns.set_theme(style="whitegrid")
    chart = chart.sort_values("risk_delta")
    colors = ["#b91c1c" if value > 0 else "#0f766e" for value in chart["risk_delta"]]

    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor("#f7f4ec")
    ax.set_facecolor("#fffdf8")
    ax.barh(chart["label"], chart["risk_delta"], color=colors)
    ax.axvline(0, color="#6b7280", linewidth=1.2)
    ax.set_title("Drivers positivos y negativos de riesgo", fontsize=15, fontweight="bold")
    ax.set_xlabel(f"Delta frente a la probabilidad media del modelo ({global_mean:.1%})")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "directional_risk_drivers.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_outputs(feature_table: pd.DataFrame, group_table: pd.DataFrame, directional_table: pd.DataFrame, global_mean: float) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    feature_table.to_csv(TABLES_DIR / "feature_importance_expanded.csv", index=False)
    group_table.to_csv(TABLES_DIR / "feature_importance_grouped.csv", index=False)
    directional_table.to_csv(TABLES_DIR / "directional_risk_drivers.csv", index=False)
    payload = {
        "global_mean_probability": global_mean,
        "top_feature_groups": group_table.head(15).to_dict(orient="records"),
        "directional_drivers": directional_table.to_dict(orient="records"),
    }
    with open(OUTPUT_DIR / "explainability_summary.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model, historical = load_data()
    feature_table, group_table = extract_feature_importance(model, historical)
    directional_table, global_mean = build_directional_effects(model, historical)
    plot_feature_importance(group_table)
    plot_directional_effects(directional_table, global_mean)
    write_outputs(feature_table, group_table, directional_table, global_mean)
    print(f"Explainability outputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
