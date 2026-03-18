"""Conversion del scoring en una estrategia comercial con restricciones economicas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.common.business_logic import (  # noqa: E402
    HORIZON_YEARS,
    SEGMENT_POLICY,
    UPLIFT_DOWNSIDE_FACTOR,
    UPLIFT_UPSIDE_FACTOR,
    apply_campaign_policy,
    enrich_business_inputs,
    summarise_business_metrics,
)
from src.project_paths import (  # noqa: E402
    PREDICTION_ARTIFACTS_DIR,
    FEATURE_ENGINEERING_TABLES_DIR,
    PREDICTION_TABLES_DIR,
    PREPROCESSING_TABLES_DIR,
    STRATEGY_ARTIFACTS_DIR,
    STRATEGY_TABLES_DIR,
)

FEATURE_DIR = FEATURE_ENGINEERING_TABLES_DIR
PREPROCESSING_DIR = PREPROCESSING_TABLES_DIR
PREDICTION_DIR = PREDICTION_TABLES_DIR
OUTPUT_DIR = STRATEGY_ARTIFACTS_DIR
TABLES_DIR = STRATEGY_TABLES_DIR

NEW_FEATURES_FILE = FEATURE_DIR / "nuevos_clientes_features.csv"
NEW_PREPROCESSED_FILE = PREPROCESSING_DIR / "nuevos_clientes_preprocesado.csv"
PREDICTIONS_FILE = PREDICTION_DIR / "predicciones_nuevos.csv"
PREDICTION_SUMMARY_FILE = PREDICTION_ARTIFACTS_DIR / "prediction_summary.json"


def require_file(path: Path, producer_step: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecuta antes el paso {producer_step} para regenerar este artefacto."
        )


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    require_file(NEW_FEATURES_FILE, "02_feature_engineering")
    require_file(NEW_PREPROCESSED_FILE, "01_preprocessing")
    require_file(PREDICTIONS_FILE, "05_prediccion_nuevos")
    require_file(PREDICTION_SUMMARY_FILE, "05_prediccion_nuevos")
    new_features = pd.read_csv(NEW_FEATURES_FILE)
    new_preprocessed = pd.read_csv(NEW_PREPROCESSED_FILE, usecols=["registro_id", "customer_id", "revisiones"])
    predictions = pd.read_csv(PREDICTIONS_FILE)
    prediction_summary = json.loads(PREDICTION_SUMMARY_FILE.read_text(encoding="utf-8"))
    return new_features, new_preprocessed, predictions, prediction_summary


def build_summary_tables(strategy: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    segment_summary = (
        strategy.groupby("segmento_riesgo", observed=False)
        .agg(
            clientes=("registro_id", "size"),
            campanas_activas=("campaign_active", "sum"),
            clientes_efectivos_esperados=("expected_clients_effective_probability", "sum"),
            revisiones_efectivas_esperadas=("expected_campaign_effective_revisions", "sum"),
            touchpoints_esperados=("touchpoints_esperados", "sum"),
            probabilidad_media=("churn_probability", "mean"),
            cltv_medio=("cltv_total_eur", "mean"),
            voucher_medio=("voucher_eur", "mean"),
            margen_campana_medio=("margen_eur_campana", "mean"),
            margen_incremental_esperado=("expected_incremental_margin_eur", "sum"),
            ingreso_incremental_esperado=("expected_incremental_revenue_eur", "sum"),
            cltv_retenido_esperado=("expected_retained_cltv_eur", "sum"),
            valor_total_esperado=("expected_total_value_eur", "sum"),
        )
        .reset_index()
        .sort_values("valor_total_esperado", ascending=False)
    )

    tienda_summary = (
        strategy.groupby("tienda_desc", observed=False)
        .agg(
            clientes=("registro_id", "size"),
            campanas_activas=("campaign_active", "sum"),
            clientes_efectivos_esperados=("expected_clients_effective_probability", "sum"),
            revisiones_efectivas_esperadas=("expected_campaign_effective_revisions", "sum"),
            probabilidad_media=("churn_probability", "mean"),
            cltv_medio=("cltv_total_eur", "mean"),
            margen_incremental_esperado=("expected_incremental_margin_eur", "sum"),
            ingreso_incremental_esperado=("expected_incremental_revenue_eur", "sum"),
            cltv_retenido_esperado=("expected_retained_cltv_eur", "sum"),
            valor_total_esperado=("expected_total_value_eur", "sum"),
        )
        .reset_index()
        .sort_values(["valor_total_esperado", "probabilidad_media"], ascending=[False, False])
    )

    campaign_summary = (
        strategy.groupby("campaign_name", observed=False)
        .agg(
            clientes=("registro_id", "size"),
            voucher_medio=("voucher_eur", "mean"),
            campanas_activas=("campaign_active", "sum"),
            clientes_efectivos_esperados=("expected_clients_effective_probability", "sum"),
            revisiones_efectivas_esperadas=("expected_campaign_effective_revisions", "sum"),
            inversion_accion_esperada=("expected_action_cost_eur", "sum"),
            inversion_marketing_esperada=("coste_marketing", "sum"),
            margen_incremental_esperado=("expected_incremental_margin_eur", "sum"),
            cltv_retenido_esperado=("expected_retained_cltv_eur", "sum"),
            valor_total_esperado=("expected_total_value_eur", "sum"),
        )
        .reset_index()
        .sort_values("valor_total_esperado", ascending=False)
    )
    campaign_summary["inversion_total_esperada"] = (
        campaign_summary["inversion_accion_esperada"] + campaign_summary["inversion_marketing_esperada"]
    )

    return segment_summary, tienda_summary, campaign_summary


def build_capacity_scenarios(
    campaign_base: pd.DataFrame,
    *,
    capacities: list[int] | None = None,
) -> pd.DataFrame:
    if capacities is None:
        capacities = [500, 1000, 1500, 2000, 3000]
    if campaign_base.empty:
        return pd.DataFrame(
            [
                {
                    "capacity": 0,
                    "selected_clients": 0,
                    "expected_incremental_margin_total_eur": 0.0,
                    "expected_incremental_revenue_total_eur": 0.0,
                    "avg_expected_margin_per_client_eur": 0.0,
                }
            ]
        )

    rows = []
    ranked = campaign_base.sort_values(
        ["expected_total_value_eur", "expected_incremental_margin_eur", "churn_probability"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    for capacity in capacities:
        selected = ranked.head(min(capacity, len(ranked))).copy()
        rows.append(
                {
                    "capacity": int(capacity),
                    "selected_clients": int(len(selected)),
                    "expected_incremental_margin_total_eur": float(selected["expected_incremental_margin_eur"].sum()),
                    "expected_incremental_revenue_total_eur": float(selected["expected_incremental_revenue_eur"].sum()),
                    "expected_retained_cltv_total_eur": float(selected["expected_retained_cltv_eur"].sum()),
                    "expected_total_value_eur": float(selected["expected_total_value_eur"].sum()),
                    "expected_action_spend_total_eur": float(selected["expected_action_cost_eur"].sum()),
                    "marketing_spend_total_eur": float(selected["coste_marketing"].sum()),
                    "expected_at_risk_spend_total_eur": float(
                        selected["expected_action_cost_eur"].sum() + selected["coste_marketing"].sum()
                    ),
                    "expected_roi": float(
                        selected["expected_incremental_margin_eur"].sum() / selected["coste_marketing"].sum()
                    )
                    if selected["coste_marketing"].sum() > 0
                    else 0.0,
                    "expected_roi_total_spend": float(
                        selected["expected_incremental_margin_eur"].sum()
                        / (selected["expected_action_cost_eur"].sum() + selected["coste_marketing"].sum())
                    )
                    if (selected["expected_action_cost_eur"].sum() + selected["coste_marketing"].sum()) > 0
                    else 0.0,
                    "avg_expected_margin_per_client_eur": float(selected["expected_incremental_margin_eur"].mean()),
                    "avg_cltv_per_client_eur": float(selected["cltv_total_eur"].mean()),
                }
            )
    return pd.DataFrame(rows)


def build_scenario_sensitivity(strategy: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        "downside": summarise_business_metrics(strategy, scenario_name="downside"),
        "base": summarise_business_metrics(strategy, scenario_name="base"),
        "upside": summarise_business_metrics(strategy, scenario_name="upside"),
    }


def build_annual_churn_projection(strategy: pd.DataFrame) -> pd.DataFrame:
    total_clients = float(len(strategy))
    expected_future_revisions = pd.to_numeric(
        strategy["revisiones_futuras_esperadas"],
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0, upper=float(HORIZON_YEARS))
    affinity_factor = (0.75 + 0.50 * pd.to_numeric(strategy["response_affinity_score"], errors="coerce").fillna(0.0)).clip(
        lower=0.75,
        upper=1.25,
    )
    risk_factor = (0.60 + pd.to_numeric(strategy["churn_probability"], errors="coerce").fillna(0.0)).clip(
        lower=0.60,
        upper=1.60,
    )
    uplift_proxy = pd.to_numeric(strategy["uplift_proxy_multiplier"], errors="coerce").fillna(1.0)
    base_effectiveness = pd.to_numeric(strategy["base_effectiveness"], errors="coerce").fillna(0.0)
    channel_effectiveness = pd.to_numeric(strategy["channel_effectiveness"], errors="coerce").fillna(1.0)
    warranty_step = pd.to_numeric(strategy.get("warranty_extension_step", 0), errors="coerce").fillna(0).astype(int)
    second_vehicle_eligible = strategy.get("second_vehicle_offer_eligible", pd.Series(False, index=strategy.index)).astype(bool)

    rows: list[dict[str, float]] = []
    previous_churn_without_strategy = 0.0
    previous_churn_with_strategy = 0.0
    for year in range(1, HORIZON_YEARS + 1):
        reach_probability = (expected_future_revisions - float(year - 1)).clip(lower=0.0, upper=1.0)
        discount_step = pd.Series(0.0, index=strategy.index, dtype="float64")
        if year == 1:
            discount_step = pd.to_numeric(strategy["first_revision_discount_pct"], errors="coerce").fillna(0.0)
        elif year == 2:
            discount_step = pd.to_numeric(strategy["second_revision_discount_pct"], errors="coerce").fillna(0.0)

        action_factor = pd.Series(0.55, index=strategy.index, dtype="float64")
        action_factor = action_factor.mask(discount_step.gt(0), 1.15)
        action_factor = action_factor.mask(strategy["warranty_extension_offer"].astype(bool) & warranty_step.eq(year), 0.95)
        action_factor = action_factor.mask(strategy["second_vehicle_offer_policy"].astype(bool) & second_vehicle_eligible, 0.65)

        incremental_revision_probability = (
            reach_probability
            * base_effectiveness
            * channel_effectiveness
            * uplift_proxy
            * affinity_factor
            * risk_factor
            * action_factor
        ).clip(lower=0.0)
        retained_without_strategy = float(reach_probability.sum())
        retained_with_strategy = float((reach_probability + incremental_revision_probability).clip(upper=1.0).sum())
        churn_without_strategy = max(total_clients - retained_without_strategy, 0.0)
        churn_with_strategy = max(total_clients - retained_with_strategy, 0.0)
        rows.append(
            {
                "year": year,
                "expected_retained_without_strategy": retained_without_strategy,
                "expected_retained_with_strategy": retained_with_strategy,
                "expected_churn_without_strategy": churn_without_strategy,
                "expected_churn_with_strategy": churn_with_strategy,
                "expected_incremental_churn_without_strategy": churn_without_strategy - previous_churn_without_strategy,
                "expected_incremental_churn_with_strategy": churn_with_strategy - previous_churn_with_strategy,
                "expected_churn_rate_without_strategy": churn_without_strategy / total_clients if total_clients > 0 else 0.0,
                "expected_churn_rate_with_strategy": churn_with_strategy / total_clients if total_clients > 0 else 0.0,
                "expected_clients_rescued": retained_with_strategy - retained_without_strategy,
            }
        )
        previous_churn_without_strategy = churn_without_strategy
        previous_churn_with_strategy = churn_with_strategy
    return pd.DataFrame(rows)


def plot_incremental_margin_by_segment(segment_summary: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=segment_summary, x="segmento_riesgo", y="margen_incremental_esperado", hue="segmento_riesgo", dodge=False, legend=False, ax=ax, palette="crest")
    ax.set_title("Margen Incremental Esperado por Segmento")
    ax.set_xlabel("Segmento")
    ax.set_ylabel("Margen incremental esperado (EUR)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_tienda_value(tienda_summary: pd.DataFrame, output_path: Path, top_n: int = 10) -> None:
    top = tienda_summary.head(top_n).sort_values("margen_incremental_esperado")
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(top["tienda_desc"], top["margen_incremental_esperado"], color="#0b6e4f")
    ax.set_title(f"Top {top_n} Tiendas por Valor Esperado")
    ax.set_xlabel("Margen incremental esperado (EUR)")
    ax.set_ylabel("Tienda")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_campaign_mix(campaign_summary: pd.DataFrame, output_path: Path) -> None:
    active = campaign_summary[campaign_summary["campaign_name"] != "Sin accion inmediata"].copy()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=active, x="campaign_name", y="clientes", hue="campaign_name", dodge=False, legend=False, ax=ax, palette="viridis")
    ax.set_title("Mix de Campanas")
    ax.set_xlabel("Campana")
    ax.set_ylabel("Clientes")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_campaign_cost_benefit(campaign_summary: pd.DataFrame, output_path: Path) -> None:
    active = campaign_summary[campaign_summary["campaign_name"] != "Sin accion inmediata"].copy()
    if active.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(active))
    ax.bar([idx - 0.18 for idx in x], active["inversion_total_esperada"], width=0.36, color="#ef4444", label="Coste")
    ax.bar([idx + 0.18 for idx in x], active["margen_incremental_esperado"], width=0.36, color="#166534", label="Beneficio")
    ax.set_xticks(list(x))
    ax.set_xticklabels(active["campaign_name"], rotation=20, ha="right")
    ax.set_title("Coste vs beneficio esperado por tipo de campaña")
    ax.set_ylabel("EUR")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_clients_by_campaign(campaign_summary: pd.DataFrame, output_path: Path) -> None:
    active = campaign_summary[campaign_summary["campaign_name"] != "Sin accion inmediata"].copy()
    if active.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(data=active, x="campaign_name", y="campanas_activas", hue="campaign_name", dodge=False, legend=False, palette="crest", ax=ax)
    ax.set_title("Clientes activados por tipo de campaña")
    ax.set_xlabel("Campaña")
    ax.set_ylabel("Clientes")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.18)
    for idx, row in enumerate(active.itertuples(index=False)):
        ax.text(idx, float(row.campanas_activas), f"{int(row.campanas_activas):,}", ha="center", va="bottom", fontsize=9, color="#334155")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_annual_churn_projection(annual_projection: pd.DataFrame, output_path: Path) -> None:
    if annual_projection.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.plot(
        annual_projection["year"],
        annual_projection["expected_churn_without_strategy"],
        marker="o",
        linewidth=2.6,
        color="#b45309",
        label="Sin estrategia",
    )
    ax.plot(
        annual_projection["year"],
        annual_projection["expected_churn_with_strategy"],
        marker="o",
        linewidth=2.8,
        color="#166534",
        label="Con estrategia",
    )
    ax.fill_between(
        annual_projection["year"],
        annual_projection["expected_churn_with_strategy"],
        annual_projection["expected_churn_without_strategy"],
        color="#bbf7d0",
        alpha=0.35,
    )
    ax.set_title("Proxy de churn acumulado por año: sin estrategia vs con estrategia")
    ax.set_xlabel("Año del horizonte")
    ax.set_ylabel("Clientes esperados en churn")
    ax.set_xticks(annual_projection["year"].tolist())
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_outputs(
    strategy: pd.DataFrame,
    campaign_base: pd.DataFrame,
    segment_summary: pd.DataFrame,
    tienda_summary: pd.DataFrame,
    campaign_summary: pd.DataFrame,
    capacity_scenarios: pd.DataFrame,
    annual_churn_projection: pd.DataFrame,
    strategy_summary: dict[str, object],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    strategy.to_csv(TABLES_DIR / "estrategia_clientes.csv", index=False)
    campaign_base.to_csv(TABLES_DIR / "clientes_campana.csv", index=False)
    segment_summary.to_csv(TABLES_DIR / "segment_strategy_summary.csv", index=False)
    tienda_summary.to_csv(TABLES_DIR / "tienda_strategy_summary.csv", index=False)
    campaign_summary.to_csv(TABLES_DIR / "campaign_mix_summary.csv", index=False)
    capacity_scenarios.to_csv(TABLES_DIR / "capacity_scenarios.csv", index=False)
    annual_churn_projection.to_csv(TABLES_DIR / "annual_churn_projection.csv", index=False)
    with open(OUTPUT_DIR / "strategy_summary.json", "w", encoding="utf-8") as handle:
        json.dump(strategy_summary, handle, ensure_ascii=False, indent=2)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    new_features, new_preprocessed, predictions, prediction_summary = load_inputs()
    if "n_mantenimientos_predicho" not in predictions.columns:
        raise KeyError(
            "Falta 'n_mantenimientos_predicho' en predicciones_nuevos.csv. Ejecuta 05_prediccion_nuevos para regenerar el scoring."
        )
    maintenance_model_summary = prediction_summary.get("maintenance_forecast_model", {})

    strategy_base = predictions.merge(
        new_features[
            [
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
            ]
        ],
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )
    strategy_base = strategy_base.merge(
        new_preprocessed,
        on=["registro_id", "customer_id"],
        how="left",
        validate="one_to_one",
    )

    strategy = enrich_business_inputs(strategy_base, probability_col="churn_probability")
    strategy = apply_campaign_policy(strategy, probability_col="churn_probability")
    strategy = strategy.sort_values(
        ["expected_total_value_eur", "expected_incremental_margin_eur", "churn_probability"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    strategy["economic_priority_rank"] = strategy.index + 1
    campaign_base = strategy[strategy["campaign_active"]].copy()
    scenario_sensitivity = build_scenario_sensitivity(strategy)

    segment_summary, tienda_summary, campaign_summary = build_summary_tables(strategy)
    capacity_scenarios = build_capacity_scenarios(campaign_base)
    annual_churn_projection = build_annual_churn_projection(strategy)

    plot_incremental_margin_by_segment(
        segment_summary,
        OUTPUT_DIR / "incremental_margin_by_segment.png",
    )
    plot_tienda_value(
        tienda_summary,
        OUTPUT_DIR / "top_tiendas_valor_esperado.png",
    )
    plot_campaign_mix(
        campaign_summary,
        OUTPUT_DIR / "campaign_mix.png",
    )
    plot_campaign_cost_benefit(
        campaign_summary,
        OUTPUT_DIR / "campaign_cost_benefit_summary.png",
    )
    plot_clients_by_campaign(
        campaign_summary,
        OUTPUT_DIR / "campaign_clients_activated.png",
    )
    plot_annual_churn_projection(
        annual_churn_projection,
        OUTPUT_DIR / "annual_churn_with_vs_without_strategy.png",
    )

    eligible_second_vehicle = int(strategy["second_vehicle_offer_eligible"].sum())
    viable_second_vehicle = int(strategy["second_vehicle_offer_viable"].sum())
    low_segment_second_vehicle_candidates = int(
        strategy.loc[
            strategy["segmento_riesgo"].eq("BAJO") & strategy["second_vehicle_offer_eligible"],
            "registro_id",
        ].count()
    )
    average_margin_pct = (
        float(strategy.loc[strategy["campaign_active"], "margen_pct_campana"].mean())
        if strategy["campaign_active"].any()
        else 0.0
    )
    expected_action_spend = float(strategy.loc[strategy["campaign_active"], "expected_action_cost_eur"].sum())
    marketing_spend = float(strategy.loc[strategy["campaign_active"], "coste_marketing"].sum())
    at_risk_spend = expected_action_spend + marketing_spend
    expected_retained_cltv = float(strategy.loc[strategy["campaign_active"], "expected_retained_cltv_eur"].sum())
    active_cltv_total = float(strategy.loc[strategy["campaign_active"], "cltv_total_eur"].sum())
    expected_effective_clients = float(
        strategy.loc[strategy["campaign_active"], "expected_clients_effective_probability"].sum()
    )
    expected_effective_revisions = float(
        strategy.loc[strategy["campaign_active"], "expected_campaign_effective_revisions"].sum()
    )
    clients_scored = int(len(strategy))
    expected_value_per_scored_client = (
        float(strategy.loc[strategy["campaign_active"], "expected_total_value_eur"].sum()) / clients_scored
        if clients_scored > 0
        else 0.0
    )
    expected_margin_per_scored_client = (
        float(strategy.loc[strategy["campaign_active"], "expected_incremental_margin_eur"].sum()) / clients_scored
        if clients_scored > 0
        else 0.0
    )
    expected_marketing_spend_per_scored_client = marketing_spend / clients_scored if clients_scored > 0 else 0.0
    expected_total_spend_per_scored_client = at_risk_spend / clients_scored if clients_scored > 0 else 0.0
    expected_value_per_effective_client = (
        float(strategy.loc[strategy["campaign_active"], "expected_total_value_eur"].sum()) / expected_effective_clients
        if expected_effective_clients > 0
        else 0.0
    )
    expected_margin_per_effective_revision = (
        float(strategy.loc[strategy["campaign_active"], "expected_incremental_margin_eur"].sum()) / expected_effective_revisions
        if expected_effective_revisions > 0
        else 0.0
    )
    focus_segment_active_clients = int(
        strategy.loc[
            strategy["campaign_active"] & strategy["segmento_riesgo"].isin({"CRITICO", "ALTO"}),
            "registro_id",
        ].count()
    )
    expected_roi_marketing_only = (
        float(strategy.loc[strategy["campaign_active"], "expected_incremental_margin_eur"].sum()) / marketing_spend
        if marketing_spend > 0
        else 0.0
    )
    expected_roi_total_spend = (
        float(strategy.loc[strategy["campaign_active"], "expected_incremental_margin_eur"].sum()) / at_risk_spend
        if at_risk_spend > 0
        else 0.0
    )
    strategy_summary = {
        "recommended_threshold": prediction_summary["recommended_threshold"],
        "clients_scored": clients_scored,
        "campaign_active_clients": int(strategy["campaign_active"].sum()),
        "clients_without_action": int((~strategy["campaign_active"]).sum()),
        "expected_incremental_margin_total_eur": float(strategy.loc[strategy["campaign_active"], "expected_incremental_margin_eur"].sum()),
        "expected_incremental_revenue_total_eur": float(strategy.loc[strategy["campaign_active"], "expected_incremental_revenue_eur"].sum()),
        "expected_retained_cltv_total_eur": expected_retained_cltv,
        "active_cltv_total_eur": active_cltv_total,
        "expected_total_value_eur": float(
            strategy.loc[strategy["campaign_active"], "expected_total_value_eur"].sum()
        ),
        "expected_action_spend_total_eur": expected_action_spend,
        "marketing_spend_total_eur": marketing_spend,
        "expected_at_risk_spend_total_eur": at_risk_spend,
        "expected_effective_clients": expected_effective_clients,
        "expected_effective_revisions": expected_effective_revisions,
        "expected_value_per_scored_client_eur": expected_value_per_scored_client,
        "expected_margin_per_scored_client_eur": expected_margin_per_scored_client,
        "expected_marketing_spend_per_scored_client_eur": expected_marketing_spend_per_scored_client,
        "expected_total_spend_per_scored_client_eur": expected_total_spend_per_scored_client,
        "expected_value_per_effective_client_eur": expected_value_per_effective_client,
        "expected_margin_per_effective_revision_eur": expected_margin_per_effective_revision,
        "expected_roi": expected_roi_marketing_only,
        "expected_roi_total_spend": expected_roi_total_spend,
        "average_campaign_margin_pct": average_margin_pct,
        "average_active_cltv_eur": float(
            strategy.loc[strategy["campaign_active"], "cltv_total_eur"].mean()
            if strategy["campaign_active"].any()
            else 0.0
        ),
        "premium_active_clients": int(
            strategy.loc[strategy["campaign_active"], "cltv_tier"].eq("PREMIUM").sum()
        ),
        "focus_segment_active_clients": focus_segment_active_clients,
        "maintenance_forecast_model": maintenance_model_summary,
        "eligible_second_vehicle_offer": eligible_second_vehicle,
        "viable_second_vehicle_offer": viable_second_vehicle,
        "low_segment_second_vehicle_candidates": low_segment_second_vehicle_candidates,
        "second_vehicle_offer_note": (
            "No hay clientes con N >= 5 para mencionar la oferta informativa de 1000 EUR en segundo vehiculo."
            if low_segment_second_vehicle_candidates == 0
            else (
                f"En BAJO hay {low_segment_second_vehicle_candidates} clientes con N >= 5 a los que se puede mencionar "
                f"la oferta informativa de 1000 EUR para segundo vehiculo. Esta oferta se muestra en la app, "
                f"pero no se incluye como coste en el ROI."
            )
        ),
        "low_risk_discount_pct": 0.0,
        "low_risk_discount_note": "BAJO no usa descuento de mantenimiento: recibe nurture omnicanal y solo activa segundo vehiculo si alcanza N >= 5 con margen viable.",
        "activation_policy_note": "La base depurada por customer_id entra en el journey comercial; el gasto y el valor se calculan revision a revision dentro de 5 anos usando probabilidades esperadas de llegada y efectividad.",
        "strategy_objective_note": "El objetivo operativo no es retener al cliente indefinidamente, sino aumentar la probabilidad de conseguir al menos una revision adicional rentable dentro del horizonte de 5 anos.",
        "strategy_detail": [
            "Todos los clientes entran en un journey base de WhatsApp y email. Eso da cobertura total, pero con un coste muy bajo en BAJO para no destruir ROI.",
            "CRITICO recibe la intervencion mas fuerte porque es donde el riesgo de fuga es inmediato: 20% de descuento en la primera revision y contacto humano mas intenso.",
            "ALTO trabaja un doble intento de rescate: 10% en la primera revision y 8% en la segunda, porque el objetivo es recuperar una visita adicional sin subvencionar toda la vida del cliente.",
            "MEDIO_ALTO no necesita un descuento tan agresivo. La propuesta es extender garantia en la ultima revision cubierta por la garantia observada de 4 anos para empujar una revision mas en ese punto de decision.",
            "BAJO no recibe descuentos de mantenimiento. Solo nurture omnicanal y una mencion comercial de 1000 EUR para segundo vehiculo si N >= 5; esa mencion se enseña en la app, pero no se mete como coste en el ROI.",
            "La economia se calcula sumando C(n) para cada revision esperada hasta N. No se valora solo la siguiente revision: se agrega el potencial postventa revision a revision dentro del horizonte de 5 anos.",
            "La efectividad de campaña no se trata como una certeza. Se modela como valor esperado: clientes efectivos esperados y revisiones efectivas esperadas.",
            "La grafica anual no es una prediccion de retencion validada con un modelo survival. Es un proxy acumulado derivado de N y de la efectividad esperada de campaña para visualizar orden de magnitud.",
        ],
        "scenario_assumptions": {
            "downside_uplift_factor": UPLIFT_DOWNSIDE_FACTOR,
            "base_uplift_factor": 1.0,
            "upside_uplift_factor": UPLIFT_UPSIDE_FACTOR,
        },
        "scenario_sensitivity": scenario_sensitivity,
        "annual_churn_projection": annual_churn_projection.to_dict(orient="records"),
        "campaign_policies": {
            segment: {
                "campaign_name": policy.campaign_name,
                "channel": policy.channel,
                "base_effectiveness": policy.base_effectiveness,
                "channel_effectiveness": policy.channel_effectiveness,
                "first_revision_discount_pct": policy.first_revision_discount_pct,
                "second_revision_discount_pct": policy.second_revision_discount_pct,
                "warranty_extension_offer": policy.warranty_extension_offer,
                "second_vehicle_offer": policy.second_vehicle_offer,
                "priority": policy.priority,
            }
            for segment, policy in SEGMENT_POLICY.items()
        },
        "cltv_tier_distribution": (
            strategy["cltv_tier"].value_counts(dropna=False).rename_axis("cltv_tier").reset_index(name="clientes")
        ).to_dict(orient="records"),
        "segment_summary": segment_summary.to_dict(orient="records"),
        "capacity_scenarios": capacity_scenarios.to_dict(orient="records"),
        "output_files": {
            "incremental_margin_plot": str(OUTPUT_DIR / "incremental_margin_by_segment.png"),
            "campaign_mix_plot": str(OUTPUT_DIR / "campaign_mix.png"),
            "campaign_cost_benefit_plot": str(OUTPUT_DIR / "campaign_cost_benefit_summary.png"),
            "campaign_clients_plot": str(OUTPUT_DIR / "campaign_clients_activated.png"),
            "top_tiendas_plot": str(OUTPUT_DIR / "top_tiendas_valor_esperado.png"),
            "annual_churn_projection_plot": str(OUTPUT_DIR / "annual_churn_with_vs_without_strategy.png"),
        },
        "top_10_clients_by_economic_priority": campaign_base.head(10)[
            [
                "registro_id",
                "customer_id",
                "segmento_riesgo",
                "cltv_tier",
                "campaign_name",
                "churn_probability",
                "voucher_eur",
                "expected_incremental_margin_eur",
                "cltv_total_eur",
                "expected_total_value_eur",
                "tienda_desc",
                "modelo",
            ]
        ].to_dict(orient="records"),
        "top_5_tiendas_valor": tienda_summary.head(5).to_dict(orient="records"),
        "key_conclusions": [
            "La base comercial pasa a ser universal: email y WhatsApp para todos los clientes, con oferta distinta por segmento.",
            "N se interpreta como numero esperado de revisiones futuras y el valor economico se suma revision a revision hasta el horizonte de 5 anos.",
            "La rentabilidad usa el 63% controlable de C(n); el 7% de marca no se vuelve a descontar para no penalizar doblemente el ROI.",
            "CRITICO aplica 20% en la primera revision y ALTO aplica 10% en la primera y 8% en la segunda.",
            "MEDIO_ALTO usa una extension de garantia en la ultima revision cubierta por los 4 anos de garantia observados en los datos.",
            "BAJO no subvenciona mantenimiento: mantiene nurture omnicanal y solo abre segundo vehiculo si N >= 5 y el margen del vehiculo es viable.",
            "La efectividad se estima como probabilidad esperada por revision, no como conteo seguro; por eso se reportan clientes efectivos esperados y revisiones efectivas esperadas.",
            "La curva anual de churn debe leerse como proxy acumulado, no como una prediccion survival validada año a año.",
            "Si la capacidad comercial es limitada, la base se puede recortar por expected_total_value_eur sin tocar la logica de journey universal.",
        ],
    }

    save_outputs(
        strategy=strategy,
        campaign_base=campaign_base,
        segment_summary=segment_summary,
        tienda_summary=tienda_summary,
        campaign_summary=campaign_summary,
        capacity_scenarios=capacity_scenarios,
        annual_churn_projection=annual_churn_projection,
        strategy_summary=strategy_summary,
    )

    print("Estrategia comercial completada.")
    print(f"Clientes con campana activa: {int(strategy['campaign_active'].sum())}")
    print(f"Margen incremental esperado total: {strategy['expected_incremental_margin_eur'].sum():.2f} EUR")


if __name__ == "__main__":
    main()
