"""Funciones de negocio para scoring, CLTV y activacion comercial."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


BRAND_FEE_RATE = 0.07
MIN_MARGIN_RATE = 0.30
CONTROLABLE_VALUE_RATE = 0.63
MARKETING_COST_RATE = 0.01
CLTV_DISCOUNT_FACTOR = 0.92
HORIZON_YEARS = 5
WARRANTY_YEARS = 4
MIN_CLIENT_ROI_MARKETING = 0.25
MIN_CLIENT_ROI_TOTAL_SPEND = 0.0
UPLIFT_DOWNSIDE_FACTOR = 0.70
UPLIFT_UPSIDE_FACTOR = 1.20
ACTIVE_RISK_SEGMENTS = {"CRITICO", "ALTO", "MEDIO_ALTO", "VIGILANCIA"}

DEFAULT_THRESHOLDS = np.round(np.arange(0.01, 0.801, 0.005), 3)


@dataclass(frozen=True)
class CampaignPolicy:
    campaign_name: str
    channel: str
    priority: int
    base_effectiveness: float
    channel_effectiveness: float
    first_revision_discount_pct: float = 0.0
    second_revision_discount_pct: float = 0.0
    marketing_cost_rate: float = MARKETING_COST_RATE
    warranty_extension_offer: bool = False
    second_vehicle_offer: bool = False


SEGMENT_POLICY: dict[str, CampaignPolicy] = {
    "CRITICO": CampaignPolicy(
        campaign_name="Plan Rescate 20% Primera Revision",
        channel="Llamada + WhatsApp + email",
        priority=1,
        base_effectiveness=0.18,
        channel_effectiveness=1.15,
        first_revision_discount_pct=0.20,
        marketing_cost_rate=0.0100,
    ),
    "ALTO": CampaignPolicy(
        campaign_name="Plan Fideliza 10% + 8%",
        channel="WhatsApp + email",
        priority=2,
        base_effectiveness=0.14,
        channel_effectiveness=1.05,
        first_revision_discount_pct=0.10,
        second_revision_discount_pct=0.08,
        marketing_cost_rate=0.0085,
    ),
    "MEDIO_ALTO": CampaignPolicy(
        campaign_name="Plan Extension de Garantia",
        channel="WhatsApp + email",
        priority=3,
        base_effectiveness=0.10,
        channel_effectiveness=1.00,
        marketing_cost_rate=0.0035,
        warranty_extension_offer=True,
    ),
    "VIGILANCIA": CampaignPolicy(
        campaign_name="Plan Nurture Omnicanal",
        channel="WhatsApp + email",
        priority=4,
        base_effectiveness=0.08,
        channel_effectiveness=0.95,
        marketing_cost_rate=0.0015,
    ),
    "BAJO": CampaignPolicy(
        campaign_name="Plan Nurture + Segundo Vehiculo",
        channel="WhatsApp + email",
        priority=5,
        base_effectiveness=0.07,
        channel_effectiveness=0.90,
        marketing_cost_rate=0.00025,
        second_vehicle_offer=True,
    ),
}

DECILE_LABELS_ASC = [f"D{i}" for i in range(10, 0, -1)]
HIGH_RISK_DECILES = {"D1"}
MEDIUM_HIGH_DECILES = {"D2", "D3"}
MEDIUM_DECILES = {"D4", "D5"}
CLTV_TIER_RANK = {
    "SIN_VALOR": 0,
    "BAJO": 1,
    "MEDIO": 2,
    "ALTO": 3,
    "PREMIUM": 4,
}
CLTV_INTENSITY_MULTIPLIER = {
    "SIN_VALOR": 0.0,
    "BAJO": 0.85,
    "MEDIO": 1.00,
    "ALTO": 1.10,
    "PREMIUM": 1.20,
}
CLTV_CONTACT_INTENSITY = {
    "SIN_VALOR": "Nula",
    "BAJO": "Baja",
    "MEDIO": "Media",
    "ALTO": "Alta",
    "PREMIUM": "Premium",
}
MIN_CLTV_TIER_BY_RISK = {
    "CRITICO": "BAJO",
    "ALTO": "BAJO",
    "MEDIO_ALTO": "MEDIO",
    "VIGILANCIA": "ALTO",
    "BAJO": "PREMIUM",
}


def build_decile_edges(probabilities: pd.Series | np.ndarray) -> list[float]:
    probs = np.asarray(probabilities, dtype=float)
    quantiles = np.linspace(0, 1, 11)
    edges = np.quantile(probs, quantiles)
    edges[0] = min(edges[0], 0.0)
    edges[-1] = max(edges[-1], 1.0)
    for idx in range(1, len(edges)):
        if edges[idx] <= edges[idx - 1]:
            edges[idx] = edges[idx - 1] + 1e-8
    return edges.tolist()


def assign_deciles(probabilities: pd.Series, decile_edges: list[float]) -> pd.Series:
    return pd.cut(
        probabilities,
        bins=decile_edges,
        labels=DECILE_LABELS_ASC,
        include_lowest=True,
    ).astype("string")


def assign_risk_segments(
    probabilities: pd.Series,
    recommended_threshold: float | pd.Series,
    deciles: pd.Series,
) -> pd.Series:
    if isinstance(recommended_threshold, pd.Series):
        thresholds = pd.to_numeric(recommended_threshold, errors="coerce").reindex(probabilities.index).fillna(1.0)
    else:
        thresholds = pd.Series(float(recommended_threshold), index=probabilities.index, dtype="float64")
    segments = pd.Series("BAJO", index=probabilities.index, dtype="string")
    active_mask = probabilities >= thresholds
    segments.loc[active_mask] = "VIGILANCIA"
    segments.loc[active_mask & deciles.isin(MEDIUM_DECILES)] = "MEDIO_ALTO"
    segments.loc[active_mask & deciles.isin(MEDIUM_HIGH_DECILES)] = "ALTO"
    segments.loc[active_mask & deciles.isin(HIGH_RISK_DECILES)] = "CRITICO"
    return segments


def resolve_threshold_series(
    df: pd.DataFrame,
    *,
    default_threshold: float,
    threshold_by_group: dict[str, float] | None = None,
    group_col: str | None = None,
) -> pd.Series:
    thresholds = pd.Series(float(default_threshold), index=df.index, dtype="float64")
    if threshold_by_group and group_col and group_col in df.columns:
        mapped = df[group_col].astype("string").map(
            {str(key): float(value) for key, value in threshold_by_group.items()}
        )
        thresholds = mapped.fillna(float(default_threshold)).astype("float64")
    return thresholds


def maintenance_alpha(modelo: pd.Series) -> pd.Series:
    return pd.Series(np.where(modelo.isin(["A", "B"]), 0.07, 0.10), index=modelo.index, dtype="float64")


def next_maintenance_number(revisiones: pd.Series) -> pd.Series:
    clean = pd.to_numeric(revisiones, errors="coerce").fillna(0).clip(lower=0)
    return clean.add(1.0)


def _series_or_default(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype="float64")


def _scenario_column(base_name: str, scenario_name: str | None = None) -> str:
    if scenario_name in (None, "", "base"):
        return base_name
    return f"{base_name}_{scenario_name}"


def _expected_future_revisions(df: pd.DataFrame) -> pd.Series:
    expected = _series_or_default(
        df,
        "revisiones_futuras_esperadas",
        _series_or_default(df, "n_mantenimientos_predicho", 0.0),
    )
    return expected.clip(lower=0.0, upper=float(HORIZON_YEARS))


def _future_revision_reach_probability(expected_future_revisions: pd.Series, step: int) -> pd.Series:
    return (expected_future_revisions - float(step - 1)).clip(lower=0.0, upper=1.0)


def _future_absolute_maintenance_number(df: pd.DataFrame, step: int) -> pd.Series:
    current_revisions = _series_or_default(df, "revisiones", 0.0).clip(lower=0.0)
    return current_revisions + float(step)


def _revision_discount_pct(strategy: pd.DataFrame, step: int) -> pd.Series:
    if step == 1:
        return strategy["first_revision_discount_pct"].astype(float)
    if step == 2:
        return strategy["second_revision_discount_pct"].astype(float)
    return pd.Series(0.0, index=strategy.index, dtype="float64")


def compute_response_affinity_score(df: pd.DataFrame) -> pd.Series:
    survey = _series_or_default(df, "encuesta_cliente_zona_taller", 75.0).clip(lower=0, upper=100) / 100.0
    lead = _series_or_default(df, "lead_compra", 0.0).clip(lower=0, upper=1)
    financing_brand = _series_or_default(df, "financiacion_marca_flag", 0.0).clip(lower=0, upper=1)
    extension_financed = _series_or_default(df, "extension_financiada_flag", 0.0).clip(lower=0, upper=1)
    online = _series_or_default(df, "origen_online_flag", 0.0).clip(lower=0, upper=1)
    battery = _series_or_default(df, "seguro_bateria_flag", 0.0).clip(lower=0, upper=1)
    bundle = _series_or_default(df, "bundle_postventa_score", 0.0).clip(lower=0, upper=3) / 3.0

    score = (
        0.28 * survey
        + 0.18 * lead
        + 0.16 * financing_brand
        + 0.12 * extension_financed
        + 0.10 * online
        + 0.06 * battery
        + 0.10 * bundle
    )
    return score.clip(lower=0.0, upper=1.0)


def compute_service_retention_rate(df: pd.DataFrame) -> pd.Series:
    lead = _series_or_default(df, "lead_compra", 0.0).clip(lower=0, upper=1)
    financing_brand = _series_or_default(df, "financiacion_marca_flag", 0.0).clip(lower=0, upper=1)
    bundle = _series_or_default(df, "bundle_postventa_score", 0.0).clip(lower=0, upper=3) / 3.0
    retention = (
        0.38
        + 0.37 * df["response_affinity_score"]
        + 0.10 * lead
        + 0.08 * financing_brand
        + 0.07 * bundle
    )
    return retention.clip(lower=0.25, upper=0.85)


def compute_future_service_cltv(df: pd.DataFrame) -> pd.Series:
    base_cost = _series_or_default(df, "mantenimiento_medio_coste", 0.0).clip(lower=0.0)
    alpha = _series_or_default(df, "alpha_mantenimiento", 0.0).clip(lower=0.0)
    expected_future_revisions = _expected_future_revisions(df)
    free_maintenances = _series_or_default(df, "mantenimientos_gratuitos", 0.0).clip(lower=0.0)
    future_cltv = pd.Series(0.0, index=df.index, dtype="float64")
    if expected_future_revisions.empty or expected_future_revisions.max() <= 0:
        return future_cltv

    for step in range(1, HORIZON_YEARS + 1):
        reach_probability = _future_revision_reach_probability(expected_future_revisions, step)
        maintenance_number = _future_absolute_maintenance_number(df, step)
        future_value = CONTROLABLE_VALUE_RATE * base_cost * (1 + alpha) ** maintenance_number
        future_value = future_value.where(maintenance_number > free_maintenances, 0.0)
        future_cltv = future_cltv.add(
            future_value * reach_probability * (CLTV_DISCOUNT_FACTOR ** step),
            fill_value=0.0,
        )

    return future_cltv.clip(lower=0.0)


def compute_cross_sell_propensity(df: pd.DataFrame) -> pd.Series:
    lead = _series_or_default(df, "lead_compra", 0.0).clip(lower=0, upper=1)
    financing_brand = _series_or_default(df, "financiacion_marca_flag", 0.0).clip(lower=0, upper=1)
    online = _series_or_default(df, "origen_online_flag", 0.0).clip(lower=0, upper=1)
    battery = _series_or_default(df, "seguro_bateria_flag", 0.0).clip(lower=0, upper=1)
    bundle = _series_or_default(df, "bundle_postventa_score", 0.0).clip(lower=0, upper=3) / 3.0
    propensity = (
        0.01
        + 0.05 * lead
        + 0.04 * financing_brand
        + 0.03 * online
        + 0.02 * battery
        + 0.04 * bundle
        + 0.03 * df["response_affinity_score"]
    )
    return propensity.clip(lower=0.01, upper=0.18)


def assign_cltv_tiers(cltv_values: pd.Series) -> pd.Series:
    cltv = pd.to_numeric(cltv_values, errors="coerce").fillna(0.0)
    tiers = pd.Series("SIN_VALOR", index=cltv.index, dtype="string")
    positive = cltv[cltv > 0]
    if positive.empty:
        return tiers

    q40, q70, q90 = positive.quantile([0.40, 0.70, 0.90]).tolist()
    tiers.loc[cltv > 0] = "BAJO"
    tiers.loc[cltv >= q40] = "MEDIO"
    tiers.loc[cltv >= q70] = "ALTO"
    tiers.loc[cltv >= q90] = "PREMIUM"
    return tiers


def enrich_business_inputs(
    df: pd.DataFrame,
    *,
    probability_col: str,
    revisions_col: str = "revisiones",
    maintenance_count_col: str = "n_mantenimientos_predicho",
) -> pd.DataFrame:
    enriched = df.copy()
    enriched[probability_col] = pd.to_numeric(enriched[probability_col], errors="coerce").fillna(0.0)
    enriched["alpha_mantenimiento"] = maintenance_alpha(enriched["modelo"])
    current_revisions = _series_or_default(enriched, revisions_col, 0.0).clip(lower=0.0)
    if maintenance_count_col in enriched.columns:
        predicted_n = pd.to_numeric(enriched[maintenance_count_col], errors="coerce").fillna(0).clip(
            lower=0,
            upper=HORIZON_YEARS,
        )
    else:
        predicted_n = next_maintenance_number(current_revisions)
    predicted_n = predicted_n.round().astype("float64")
    expected_revisions = _expected_future_revisions(enriched)
    reference_n = np.where(predicted_n.gt(0), current_revisions + 1.0, 0.0)
    base_cost = _series_or_default(enriched, "mantenimiento_medio_coste", 0.0).clip(lower=0.0)
    alpha = enriched["alpha_mantenimiento"]
    free_maintenances = _series_or_default(enriched, "mantenimientos_gratuitos", 0.0).clip(lower=0.0)
    total_expected_maintenance_cost = pd.Series(0.0, index=enriched.index, dtype="float64")
    total_expected_controlable_value = pd.Series(0.0, index=enriched.index, dtype="float64")
    expected_free_revisions = pd.Series(0.0, index=enriched.index, dtype="float64")

    for step in range(1, HORIZON_YEARS + 1):
        reach_probability = _future_revision_reach_probability(expected_revisions, step)
        absolute_n = current_revisions + float(step)
        maintenance_cost_step = base_cost * (1 + alpha) ** absolute_n
        controlable_value_step = CONTROLABLE_VALUE_RATE * maintenance_cost_step
        included_step = absolute_n.le(free_maintenances)
        total_expected_maintenance_cost = total_expected_maintenance_cost.add(
            reach_probability * maintenance_cost_step,
            fill_value=0.0,
        )
        total_expected_controlable_value = total_expected_controlable_value.add(
            reach_probability * controlable_value_step.where(~included_step, 0.0),
            fill_value=0.0,
        )
        expected_free_revisions = expected_free_revisions.add(
            reach_probability * included_step.astype(float),
            fill_value=0.0,
        )

    enriched["n_mantenimientos_predicho"] = predicted_n
    enriched["revisiones_futuras_esperadas"] = expected_revisions
    enriched["n_mantenimiento_referencia"] = pd.Series(reference_n, index=enriched.index, dtype="float64")
    enriched["coste_mantenimiento_estimado"] = total_expected_maintenance_cost
    enriched["coste_marketing_base"] = MARKETING_COST_RATE * total_expected_maintenance_cost
    enriched["coste_marketing"] = enriched["coste_marketing_base"]
    enriched["valor_controlable_eur"] = total_expected_controlable_value
    enriched["precio_base_mantenimiento"] = np.where(
        predicted_n.gt(0),
        base_cost * (1 + alpha) ** (current_revisions + 1.0),
        0.0,
    )
    enriched["mantenimiento_incluido"] = (
        free_maintenances.ge(current_revisions + 1.0)
        & predicted_n.gt(0)
    )
    enriched["precio_base_mantenimiento"] = np.where(
        enriched["mantenimiento_incluido"],
        0.0,
        enriched["precio_base_mantenimiento"],
    )
    enriched["margen_servicio_base_eur"] = enriched["valor_controlable_eur"]
    enriched["revisiones_gratuitas_esperadas"] = expected_free_revisions
    enriched["touchpoints_esperados"] = expected_revisions
    enriched["response_affinity_score"] = compute_response_affinity_score(enriched)
    enriched["uplift_proxy_multiplier"] = 0.80 + 0.40 * enriched["response_affinity_score"]
    enriched["service_retention_rate"] = compute_service_retention_rate(enriched)
    enriched["second_vehicle_offer_eligible"] = predicted_n >= 5
    vehicle_revenue = (enriched["pvp"] - 1000.0).clip(lower=0.0)
    vehicle_cost = (enriched["pvp"] - enriched["margen_eur"]).clip(lower=0.0)
    enriched["second_vehicle_margin_eur"] = (
        vehicle_revenue * (1 - BRAND_FEE_RATE)
        - vehicle_cost
    )
    enriched["second_vehicle_margin_pct"] = np.where(
        vehicle_revenue > 0,
        enriched["second_vehicle_margin_eur"] / vehicle_revenue,
        0.0,
    )
    enriched["second_vehicle_offer_viable"] = (
        enriched["second_vehicle_offer_eligible"]
        & enriched["second_vehicle_margin_pct"].ge(MIN_MARGIN_RATE)
    )
    remaining_warranty_reviews = (WARRANTY_YEARS - current_revisions).clip(lower=0.0)
    remaining_warranty_reviews = remaining_warranty_reviews.round().astype(int)
    enriched["warranty_extension_step"] = np.where(
        remaining_warranty_reviews.gt(0),
        remaining_warranty_reviews,
        0,
    )
    enriched["future_service_cltv_eur"] = compute_future_service_cltv(enriched)
    enriched["cross_sell_propensity"] = compute_cross_sell_propensity(enriched)
    enriched["cross_sell_cltv_eur"] = (
        enriched["second_vehicle_margin_eur"].clip(lower=0.0)
        * enriched["cross_sell_propensity"]
        * 0.35
        * enriched["second_vehicle_offer_viable"].astype(float)
    )
    enriched["cltv_total_eur"] = (
        enriched["future_service_cltv_eur"] + enriched["cross_sell_cltv_eur"]
    ).clip(lower=0.0)
    enriched["cltv_tier"] = assign_cltv_tiers(enriched["cltv_total_eur"])
    enriched["cltv_tier_rank"] = enriched["cltv_tier"].map(CLTV_TIER_RANK).fillna(0).astype(int)
    return enriched


def apply_campaign_policy(
    df: pd.DataFrame,
    *,
    probability_col: str,
    segment_col: str = "segmento_riesgo",
) -> pd.DataFrame:
    strategy = df.copy()
    strategy["campaign_name"] = strategy[segment_col].map(
        {segment: values.campaign_name for segment, values in SEGMENT_POLICY.items()}
    )
    strategy["channel"] = strategy[segment_col].map(
        {segment: values.channel for segment, values in SEGMENT_POLICY.items()}
    )
    strategy["base_effectiveness"] = strategy[segment_col].map(
        {segment: values.base_effectiveness for segment, values in SEGMENT_POLICY.items()}
    ).astype(float)
    strategy["channel_effectiveness"] = strategy[segment_col].map(
        {segment: values.channel_effectiveness for segment, values in SEGMENT_POLICY.items()}
    ).astype(float)
    strategy["marketing_cost_rate"] = strategy[segment_col].map(
        {segment: values.marketing_cost_rate for segment, values in SEGMENT_POLICY.items()}
    ).astype(float)
    strategy["campaign_priority"] = strategy[segment_col].map(
        {segment: values.priority for segment, values in SEGMENT_POLICY.items()}
    ).astype(int)
    strategy["first_revision_discount_pct"] = strategy[segment_col].map(
        {segment: values.first_revision_discount_pct for segment, values in SEGMENT_POLICY.items()}
    ).astype(float)
    strategy["second_revision_discount_pct"] = strategy[segment_col].map(
        {segment: values.second_revision_discount_pct for segment, values in SEGMENT_POLICY.items()}
    ).astype(float)
    strategy["warranty_extension_offer"] = strategy[segment_col].map(
        {segment: values.warranty_extension_offer for segment, values in SEGMENT_POLICY.items()}
    ).fillna(False).astype(bool)
    strategy["second_vehicle_offer_policy"] = strategy[segment_col].map(
        {segment: values.second_vehicle_offer for segment, values in SEGMENT_POLICY.items()}
    ).fillna(False).astype(bool)
    strategy["action_discount_pct"] = strategy["first_revision_discount_pct"].where(
        strategy["first_revision_discount_pct"].gt(0),
        strategy["second_revision_discount_pct"],
    ).astype(float)
    strategy["cltv_intensity_multiplier"] = strategy["cltv_tier"].map(CLTV_INTENSITY_MULTIPLIER).fillna(1.0)
    strategy["contact_intensity"] = strategy["cltv_tier"].map(CLTV_CONTACT_INTENSITY).fillna("Media")
    strategy["minimum_cltv_tier_for_segment"] = strategy[segment_col].map(MIN_CLTV_TIER_BY_RISK).fillna("PREMIUM")
    strategy["minimum_cltv_rank_for_segment"] = (
        strategy["minimum_cltv_tier_for_segment"].map(CLTV_TIER_RANK).fillna(4).astype(int)
    )
    strategy["cltv_eligible_for_action"] = True
    strategy["offer_type"] = np.select(
        [
            strategy[segment_col].eq("CRITICO"),
            strategy[segment_col].eq("ALTO"),
            strategy[segment_col].eq("MEDIO_ALTO"),
            strategy[segment_col].eq("BAJO") & strategy["second_vehicle_offer_viable"],
        ],
        [
            "20% en la primera revision",
            "10% en la primera y 8% en la segunda",
            "Extension de garantia en la ultima revision cubierta",
            "Nurture omnicanal + 1000 EUR segundo vehiculo si llega a N=5",
        ],
        default="Nurture omnicanal de bajo coste",
    )
    strategy["campaign_active"] = True
    strategy["campaign_assigned"] = True
    strategy["coste_marketing"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["voucher_requested_eur"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["max_incentivo_viable"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["voucher_eur"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["action_discount_pct_applied"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["ingreso_estimado_post_descuento"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["margen_servicio_eur"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["margen_eur_campana"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["margen_pct_campana"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["cumple_restriccion_margen"] = False
    strategy["expected_action_cost_eur"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_action_cost_eur_downside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_action_cost_eur_upside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_incremental_margin_eur"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_incremental_margin_eur_downside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_incremental_margin_eur_upside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_incremental_revenue_eur"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_incremental_revenue_eur_downside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_incremental_revenue_eur_upside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_retained_cltv_eur"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_retained_cltv_eur_downside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_retained_cltv_eur_upside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_campaign_effective_revisions"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_campaign_effective_revisions_downside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_campaign_effective_revisions_upside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_warranty_extension_events"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_second_vehicle_events"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_clients_effective_probability"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_clients_effective_probability_downside"] = pd.Series(0.0, index=strategy.index, dtype="float64")
    strategy["expected_clients_effective_probability_upside"] = pd.Series(0.0, index=strategy.index, dtype="float64")

    expected_future_revisions = _expected_future_revisions(strategy)
    current_revisions = _series_or_default(strategy, "revisiones", 0.0).clip(lower=0.0)
    base_cost = _series_or_default(strategy, "mantenimiento_medio_coste", 0.0).clip(lower=0.0)
    alpha = _series_or_default(strategy, "alpha_mantenimiento", 0.0).clip(lower=0.0)
    free_maintenances = _series_or_default(strategy, "mantenimientos_gratuitos", 0.0).clip(lower=0.0)
    affinity_factor = (0.75 + 0.50 * strategy["response_affinity_score"]).clip(lower=0.75, upper=1.25)
    risk_factor = (0.60 + strategy[probability_col]).clip(lower=0.60, upper=1.60)
    not_effective_base = pd.Series(1.0, index=strategy.index, dtype="float64")
    not_effective_downside = pd.Series(1.0, index=strategy.index, dtype="float64")
    not_effective_upside = pd.Series(1.0, index=strategy.index, dtype="float64")

    for step in range(1, HORIZON_YEARS + 1):
        reach_probability = _future_revision_reach_probability(expected_future_revisions, step)
        absolute_n = current_revisions + float(step)
        maintenance_cost_step = base_cost * (1 + alpha) ** absolute_n
        controlable_value_step = CONTROLABLE_VALUE_RATE * maintenance_cost_step
        included_step = absolute_n.le(free_maintenances)
        controlable_value_step = controlable_value_step.where(~included_step, 0.0)
        discount_pct_step = _revision_discount_pct(strategy, step)
        discount_cost_step = discount_pct_step * maintenance_cost_step
        warranty_extension_step = (
            strategy["warranty_extension_offer"]
            & strategy["warranty_extension_step"].eq(step)
            & reach_probability.gt(0)
        )
        second_vehicle_step = (
            strategy["second_vehicle_offer_policy"]
            & strategy["second_vehicle_offer_viable"]
            & absolute_n.ge(5)
            & reach_probability.gt(0)
        )
        action_factor = pd.Series(0.55, index=strategy.index, dtype="float64")
        action_factor = action_factor.mask(discount_pct_step.gt(0), 1.15)
        action_factor = action_factor.mask(warranty_extension_step, 0.95)
        action_factor = action_factor.mask(second_vehicle_step, 0.65)
        effective_revision_probability = (
            reach_probability
            * strategy["base_effectiveness"]
            * strategy["channel_effectiveness"]
            * strategy["uplift_proxy_multiplier"]
            * affinity_factor
            * risk_factor
            * action_factor
        ).clip(lower=0.0)
        effective_revision_probability = np.minimum(effective_revision_probability, reach_probability)
        effective_revision_probability = pd.Series(
            effective_revision_probability,
            index=strategy.index,
            dtype="float64",
        )
        effective_revision_probability_downside = np.minimum(
            effective_revision_probability * UPLIFT_DOWNSIDE_FACTOR,
            reach_probability,
        )
        effective_revision_probability_upside = np.minimum(
            effective_revision_probability * UPLIFT_UPSIDE_FACTOR,
            reach_probability,
        )
        effective_revision_probability_downside = pd.Series(
            effective_revision_probability_downside,
            index=strategy.index,
            dtype="float64",
        )
        effective_revision_probability_upside = pd.Series(
            effective_revision_probability_upside,
            index=strategy.index,
            dtype="float64",
        )

        marketing_cost_step = reach_probability * strategy["marketing_cost_rate"] * maintenance_cost_step
        service_value_per_effective = (controlable_value_step - discount_cost_step).clip(lower=0.0)
        cross_sell_value_per_effective = pd.Series(
            np.where(
                second_vehicle_step,
                strategy["second_vehicle_margin_eur"].clip(lower=0.0) * strategy["cross_sell_propensity"],
                0.0,
            ),
            index=strategy.index,
            dtype="float64",
        )

        strategy["coste_marketing"] = strategy["coste_marketing"].add(marketing_cost_step, fill_value=0.0)
        strategy["voucher_requested_eur"] = strategy["voucher_requested_eur"].add(
            reach_probability * discount_cost_step,
            fill_value=0.0,
        )
        strategy["voucher_eur"] = strategy["voucher_eur"].add(
            effective_revision_probability * discount_cost_step,
            fill_value=0.0,
        )
        strategy["expected_campaign_effective_revisions"] = strategy["expected_campaign_effective_revisions"].add(
            effective_revision_probability,
            fill_value=0.0,
        )
        strategy["expected_campaign_effective_revisions_downside"] = strategy[
            "expected_campaign_effective_revisions_downside"
        ].add(
            effective_revision_probability_downside,
            fill_value=0.0,
        )
        strategy["expected_campaign_effective_revisions_upside"] = strategy[
            "expected_campaign_effective_revisions_upside"
        ].add(
            effective_revision_probability_upside,
            fill_value=0.0,
        )
        strategy["expected_warranty_extension_events"] = strategy["expected_warranty_extension_events"].add(
            effective_revision_probability.where(warranty_extension_step, 0.0),
            fill_value=0.0,
        )
        strategy["expected_second_vehicle_events"] = strategy["expected_second_vehicle_events"].add(
            effective_revision_probability.where(second_vehicle_step, 0.0),
            fill_value=0.0,
        )

        for suffix, scenario_probability in (
            ("", effective_revision_probability),
            ("_downside", effective_revision_probability_downside),
            ("_upside", effective_revision_probability_upside),
        ):
            strategy[f"expected_action_cost_eur{suffix}"] = strategy[f"expected_action_cost_eur{suffix}"].add(
                scenario_probability * discount_cost_step,
                fill_value=0.0,
            )
            strategy[f"expected_incremental_margin_eur{suffix}"] = strategy[
                f"expected_incremental_margin_eur{suffix}"
            ].add(
                scenario_probability * service_value_per_effective - marketing_cost_step,
                fill_value=0.0,
            )
            strategy[f"expected_incremental_revenue_eur{suffix}"] = strategy[
                f"expected_incremental_revenue_eur{suffix}"
            ].add(
                scenario_probability * service_value_per_effective,
                fill_value=0.0,
            )
            strategy[f"expected_retained_cltv_eur{suffix}"] = strategy[
                f"expected_retained_cltv_eur{suffix}"
            ].add(
                scenario_probability * cross_sell_value_per_effective,
                fill_value=0.0,
            )

        not_effective_base = not_effective_base * (1.0 - effective_revision_probability)
        not_effective_downside = not_effective_downside * (1.0 - effective_revision_probability_downside)
        not_effective_upside = not_effective_upside * (1.0 - effective_revision_probability_upside)

    strategy["expected_rescue_probability"] = 1.0 - not_effective_base
    strategy["expected_rescue_probability_downside"] = 1.0 - not_effective_downside
    strategy["expected_rescue_probability_upside"] = 1.0 - not_effective_upside
    strategy["expected_clients_effective_probability"] = strategy["expected_rescue_probability"]
    strategy["expected_clients_effective_probability_downside"] = strategy["expected_rescue_probability_downside"]
    strategy["expected_clients_effective_probability_upside"] = strategy["expected_rescue_probability_upside"]
    strategy["max_incentivo_viable"] = strategy["valor_controlable_eur"].clip(lower=0.0)
    safe_controlable_base = strategy["valor_controlable_eur"].replace(0, np.nan)
    strategy["action_discount_pct_applied"] = (
        strategy["voucher_eur"] / safe_controlable_base
    ).fillna(0.0)
    strategy["ingreso_estimado_post_descuento"] = (
        strategy["valor_controlable_eur"] - strategy["voucher_eur"]
    ).clip(lower=0.0)
    strategy["margen_servicio_eur"] = (
        strategy["expected_incremental_margin_eur"] + strategy["coste_marketing"]
    ).clip(lower=0.0)
    strategy["margen_eur_campana"] = strategy["expected_incremental_margin_eur"]
    strategy["margen_pct_campana"] = np.where(
        strategy["valor_controlable_eur"] > 0,
        strategy["margen_eur_campana"] / strategy["valor_controlable_eur"],
        0.0,
    )
    strategy["cumple_restriccion_margen"] = strategy["margen_eur_campana"] > 0
    strategy["preliminary_client_roi_marketing"] = np.where(
        strategy["coste_marketing"] > 0,
        strategy["expected_incremental_margin_eur"] / strategy["coste_marketing"],
        0.0,
    )
    strategy["preliminary_client_roi_marketing_downside"] = np.where(
        strategy["coste_marketing"] > 0,
        strategy["expected_incremental_margin_eur_downside"] / strategy["coste_marketing"],
        0.0,
    )
    strategy["preliminary_client_roi_marketing_upside"] = np.where(
        strategy["coste_marketing"] > 0,
        strategy["expected_incremental_margin_eur_upside"] / strategy["coste_marketing"],
        0.0,
    )
    preliminary_total_spend = strategy["coste_marketing"] + strategy["expected_action_cost_eur"]
    preliminary_total_spend_downside = strategy["coste_marketing"] + strategy["expected_action_cost_eur_downside"]
    preliminary_total_spend_upside = strategy["coste_marketing"] + strategy["expected_action_cost_eur_upside"]
    strategy["preliminary_client_roi_total_spend"] = np.where(
        preliminary_total_spend > 0,
        strategy["expected_incremental_margin_eur"] / preliminary_total_spend,
        0.0,
    )
    strategy["preliminary_client_roi_total_spend_downside"] = np.where(
        preliminary_total_spend_downside > 0,
        strategy["expected_incremental_margin_eur_downside"] / preliminary_total_spend_downside,
        0.0,
    )
    strategy["preliminary_client_roi_total_spend_upside"] = np.where(
        preliminary_total_spend_upside > 0,
        strategy["expected_incremental_margin_eur_upside"] / preliminary_total_spend_upside,
        0.0,
    )
    strategy["expected_total_value_eur"] = (
        strategy["expected_incremental_margin_eur"] + strategy["expected_retained_cltv_eur"]
    )
    strategy["expected_total_value_eur_downside"] = (
        strategy["expected_incremental_margin_eur_downside"] + strategy["expected_retained_cltv_eur_downside"]
    )
    strategy["expected_total_value_eur_upside"] = (
        strategy["expected_incremental_margin_eur_upside"] + strategy["expected_retained_cltv_eur_upside"]
    )
    strategy["client_roi_marketing"] = strategy["preliminary_client_roi_marketing"]
    strategy["client_roi_marketing_downside"] = strategy["preliminary_client_roi_marketing_downside"]
    strategy["client_roi_marketing_upside"] = strategy["preliminary_client_roi_marketing_upside"]
    strategy["client_roi_total_spend"] = np.where(
        preliminary_total_spend > 0,
        strategy["expected_total_value_eur"] / preliminary_total_spend,
        0.0,
    )
    strategy["client_roi_total_spend_downside"] = np.where(
        preliminary_total_spend_downside > 0,
        strategy["expected_total_value_eur_downside"] / preliminary_total_spend_downside,
        0.0,
    )
    strategy["client_roi_total_spend_upside"] = np.where(
        preliminary_total_spend_upside > 0,
        strategy["expected_total_value_eur_upside"] / preliminary_total_spend_upside,
        0.0,
    )
    strategy["offer_type"] = np.select(
        [
            strategy["cltv_tier"].eq("PREMIUM") & strategy["second_vehicle_offer_viable"],
            strategy["cltv_tier"].eq("PREMIUM"),
            strategy["cltv_tier"].eq("ALTO"),
            strategy["cltv_tier"].eq("MEDIO"),
        ],
        [
            "Oferta premium dual: mantenimiento + propuesta segundo vehiculo",
            "Oferta premium con cita prioritaria y seguimiento humano",
            "Pack fidelizacion con reserva prioritaria",
            "Descuento tactico de mantenimiento",
        ],
        default=strategy["offer_type"],
    )
    strategy["low_risk_discount_pct"] = 0.0
    strategy["second_vehicle_discount_eur"] = np.where(
        strategy["second_vehicle_offer_viable"],
        1000.0,
        0.0,
    )
    strategy["recommended_action"] = (
        strategy["campaign_name"] + " | " + strategy["offer_type"] + " | " + strategy["channel"]
    )
    return strategy


def build_business_snapshot(
    df: pd.DataFrame,
    *,
    probability_col: str,
    threshold: float,
    decile_edges: list[float],
    threshold_by_group: dict[str, float] | None = None,
    threshold_group_col: str | None = None,
) -> pd.DataFrame:
    snapshot = enrich_business_inputs(df, probability_col=probability_col)
    applied_threshold = resolve_threshold_series(
        snapshot,
        default_threshold=threshold,
        threshold_by_group=threshold_by_group,
        group_col=threshold_group_col,
    )
    deciles = assign_deciles(snapshot[probability_col], decile_edges)
    snapshot["decil_riesgo_entrenamiento"] = deciles
    snapshot["applied_threshold"] = applied_threshold
    snapshot["segmento_riesgo"] = assign_risk_segments(
        snapshot[probability_col],
        recommended_threshold=applied_threshold,
        deciles=deciles,
    )
    snapshot = apply_campaign_policy(snapshot, probability_col=probability_col)
    return snapshot


def summarise_business_metrics(
    snapshot: pd.DataFrame,
    *,
    scenario_name: str | None = None,
) -> dict[str, float]:
    margin_col = _scenario_column("expected_incremental_margin_eur", scenario_name)
    revenue_col = _scenario_column("expected_incremental_revenue_eur", scenario_name)
    cltv_col = _scenario_column("expected_retained_cltv_eur", scenario_name)
    action_cost_col = _scenario_column("expected_action_cost_eur", scenario_name)
    active = snapshot["campaign_active"]
    active_clients = int(active.sum())
    expected_margin = float(snapshot.loc[active, margin_col].sum())
    expected_revenue = float(snapshot.loc[active, revenue_col].sum())
    expected_retained_cltv = float(snapshot.loc[active, cltv_col].sum())
    effective_clients_col = _scenario_column("expected_clients_effective_probability", scenario_name)
    effective_revisions_col = _scenario_column("expected_campaign_effective_revisions", scenario_name)
    marketing_spend = float(snapshot.loc[active, "coste_marketing"].sum())
    action_spend = float(snapshot.loc[active, action_cost_col].sum())
    at_risk_spend = action_spend + marketing_spend
    roi_marketing_only = expected_margin / marketing_spend if marketing_spend > 0 else 0.0
    roi_total_spend = expected_margin / at_risk_spend if at_risk_spend > 0 else 0.0
    return {
        "campaign_active_clients": active_clients,
        "campaign_active_share": float(active.mean()),
        "expected_incremental_margin_total_eur": expected_margin,
        "expected_incremental_revenue_total_eur": expected_revenue,
        "expected_retained_cltv_total_eur": expected_retained_cltv,
        "expected_total_value_eur": expected_margin + expected_retained_cltv,
        "marketing_spend_total_eur": marketing_spend,
        "expected_action_spend_total_eur": action_spend,
        "expected_at_risk_spend_total_eur": at_risk_spend,
        "expected_effective_clients": float(snapshot.loc[active, effective_clients_col].sum()),
        "expected_effective_revisions": float(snapshot.loc[active, effective_revisions_col].sum()),
        "expected_roi": float(roi_marketing_only),
        "expected_roi_total_spend": float(roi_total_spend),
        "average_campaign_margin_pct": float(
            snapshot.loc[active, "margen_pct_campana"].mean() if active_clients else 0.0
        ),
        "average_active_cltv_eur": float(snapshot.loc[active, "cltv_total_eur"].mean() if active_clients else 0.0),
        "premium_active_clients": int(snapshot.loc[active, "cltv_tier"].eq("PREMIUM").sum()),
        "profitable_target_share": float(
            snapshot.loc[active, margin_col].gt(0).mean() if active_clients else 0.0
        ),
    }
