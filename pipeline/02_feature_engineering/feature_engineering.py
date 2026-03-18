"""Construccion del set de variables production-safe para entrenamiento e inferencia."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.project_paths import (  # noqa: E402
    FEATURE_ENGINEERING_ARTIFACTS_DIR,
    FEATURE_ENGINEERING_TABLES_DIR,
    PREPROCESSING_TABLES_DIR,
)

PREPROCESSING_OUTPUT_DIR = PREPROCESSING_TABLES_DIR
OUTPUT_DIR = FEATURE_ENGINEERING_ARTIFACTS_DIR
TABLES_DIR = FEATURE_ENGINEERING_TABLES_DIR

HISTORICAL_FILE = PREPROCESSING_OUTPUT_DIR / "historico_preprocesado.csv"
NEW_CLIENTS_FILE = PREPROCESSING_OUTPUT_DIR / "nuevos_clientes_preprocesado.csv"

ID_COLUMNS = ["registro_id", "customer_id"]
TARGET_COLUMN = "churn_400"

EXCLUSION_REASONS = {
    "registro_id": "Identificador unico sin valor predictivo estable.",
    "customer_id": "Identificador de cliente con alto riesgo de fuga entre splits.",
    "id_producto": "Alta cardinalidad y catalogo distinto en scoring 2024.",
    "codigo_postal": "Demasiada cardinalidad; se usa solo el prefijo.",
    "fecha_base": "Fecha fija de corte; no representa una caracteristica del cliente.",
    "fecha_venta": "Introduce sesgo temporal por ventana de observacion incompleta.",
    "followup_days": "Se usa solo para filtrar cohortes maduras del target, no como feature de scoring.",
    "target_mature_400_flag": "Bandera de soporte para entrenamiento; no esta disponible como señal productiva estable.",
    "fecha_fin_garantia": "Se reemplaza por rasgos estables no dependientes de fecha base.",
    "en_garantia": "Deriva de fecha base y no es consistente entre historico y scoring.",
    "revisiones": "En nuevos clientes vale 0 para todos; no aporta variacion en scoring.",
    "km_medio_por_revision": "No disponible en nuevos clientes al momento de la prediccion.",
    "km_ultima_revision": "No disponible en nuevos clientes al momento de la prediccion.",
    "queja": "No disponible en scoring; llega 100% vacia en nuevos clientes.",
    "days_last_service": "Leakage directo respecto a la definicion del target.",
    "dataset": "Marca tecnica de procedencia, no una caracteristica del cliente.",
    "sin_revisiones_flag": "En nuevos clientes vale 1 para todos; no discrimina en scoring.",
    "km_medio_por_revision_missing_flag": "Derivada de variable no disponible en scoring.",
    "km_ultima_revision_missing_flag": "Derivada de variable no disponible en scoring.",
    "days_last_service_missing_flag": "Derivada de variable excluida por leakage.",
    "queja_informada_flag": "Derivada de variable no disponible en scoring.",
    "antiguedad_vehiculo_dias": "Inconsistente en scoring porque fecha_venta es posterior a fecha_base.",
    "antiguedad_vehiculo_anios": "Inconsistente en scoring porque fecha_venta es posterior a fecha_base.",
    "anio_venta": "Captura cohortes temporales y censura de observacion, no comportamiento.",
    "mes_venta": "Captura cohortes temporales y censura de observacion, no comportamiento.",
    "trimestre_venta": "Captura cohortes temporales y censura de observacion, no comportamiento.",
    "dias_hasta_fin_garantia": "Inconsistente en scoring por fecha base desalineada con ventas 2024.",
    "garantia_vencida_flag": "Derivada de fecha base desalineada con scoring.",
    "origen_internet_flag": "Redundante con la variable categorica origen.",
    "extension_garantia_flag": "Redundante; se conserva el detalle de extension_garantia.",
    "queja_flag": "Redundante y no disponible en scoring.",
    "prov_desc": "Jerarquia determinista de tienda_desc; redundante.",
    "zona": "Jerarquia determinista de tienda_desc; redundante.",
    "transmision": "Duplicada exacta de fuel en este dataset.",
    "coste_transporte": "Constante en todos los registros.",
    "margen_distribuidor_pct": "Constante en todos los registros.",
    "costes_modelo_missing_flag": "No hay modelos faltantes en costes; columna constante.",
    "mantenimiento_gratuito_flag": "Redundante; la intensidad ya queda recogida en mantenimientos_gratuitos.",
    "margen_bruto_pct": "Redundante; coincide exactamente con margen_pct_catalogo en este dataset.",
}

RARE_GROUPING_CONFIG = {
    "modelo": {"min_share": 0.015, "other_label": "OTROS_MODELOS"},
    "status_social": {"min_share": 0.02, "other_label": "OTROS_STATUS"},
    "extension_garantia": {"min_share": 0.005, "other_label": "OTROS_EXTENSION"},
}

FEATURE_COLUMNS = [
    "registro_id",
    "customer_id",
    "pvp",
    "coste_venta_no_impuestos",
    "edad",
    "renta_media_estimada",
    "encuesta_cliente_zona_taller",
    "kw",
    "mantenimientos_gratuitos",
    "lead_compra",
    "motivo_venta",
    "forma_pago",
    "extension_garantia",
    "seguro_bateria_largo_plazo",
    "genero",
    "codigo_postal_prefijo",
    "status_social",
    "modelo",
    "tipo_carroceria",
    "fuel",
    "equipamiento",
    "tienda_desc",
    "origen",
    "margen_eur_bruto",
    "margen_eur",
    "coste_venta_no_impuestos_missing_flag",
    "renta_media_estimada_missing_flag",
    "encuesta_cliente_zona_taller_missing_flag",
    "genero_missing_flag",
    "status_social_missing_flag",
    "seguro_bateria_flag",
    "margen_pct_catalogo",
    "gastos_marketing_pct_catalogo",
    "mantenimiento_medio_coste",
    "comision_marca_pct",
    "motivo_no_particular_flag",
    "venta_financiada_flag",
    "financiacion_marca_flag",
    "prestamo_bancario_flag",
    "origen_online_flag",
    "extension_financiada_flag",
    "extension_regalo_flag",
    "bundle_postventa_score",
    "equipamiento_nivel",
    "engagement_score",
    "mantenimiento_sobre_pvp_pct",
    "marketing_sobre_margen_pct",
    "comision_sobre_margen_pct",
    "precio_por_kw",
    "descuento_por_kw",
    "margen_por_kw",
    "bundle_por_precio_pct",
    "residuo_renta_vehiculo",
    "valor_financiado_estimado",
    "presion_costes_pct",
    "modelo_grupo",
    "status_social_grupo",
    "extension_garantia_grupo",
    "modelo_equipamiento_combo",
    "modelo_origen_combo",
    "pago_motivo_combo",
    "pago_origen_combo",
    "valor_cliente_segmento",
    "perfil_postventa_segmento",
    "pvp_segmento",
    "edad_segmento",
    "renta_segmento",
    "margen_neto_segmento",
    "margen_neto_pct",
    "descuento_implicito_eur",
    "descuento_implicito_pct",
    "coste_venta_pct",
    "ratio_pvp_renta",
    "kw_por_1000eur",
    "margen_neto_sobre_bruto",
    "indice_valor_producto",
]

MODEL_FEATURE_COLUMNS = [column for column in FEATURE_COLUMNS if column not in ID_COLUMNS]
CATEGORICAL_FEATURE_COLUMNS = [
    "motivo_venta",
    "forma_pago",
    "extension_garantia",
    "seguro_bateria_largo_plazo",
    "genero",
    "codigo_postal_prefijo",
    "status_social",
    "modelo",
    "tipo_carroceria",
    "fuel",
    "equipamiento",
    "tienda_desc",
    "origen",
    "modelo_grupo",
    "status_social_grupo",
    "extension_garantia_grupo",
    "modelo_equipamiento_combo",
    "modelo_origen_combo",
    "pago_motivo_combo",
    "pago_origen_combo",
    "valor_cliente_segmento",
    "perfil_postventa_segmento",
    "pvp_segmento",
    "edad_segmento",
    "renta_segmento",
    "margen_neto_segmento",
]


def load_dataframe(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["fecha_venta", "fecha_fin_garantia", "fecha_base"])


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def build_rare_category_maps(historical_df: pd.DataFrame) -> dict[str, dict[str, object]]:
    maps: dict[str, dict[str, object]] = {}
    for column, config in RARE_GROUPING_CONFIG.items():
        shares = historical_df[column].value_counts(normalize=True, dropna=False)
        keep_values = shares[shares >= config["min_share"]].index.tolist()
        maps[column] = {
            "keep_values": keep_values,
            "other_label": config["other_label"],
        }
    return maps


def apply_rare_group(series: pd.Series, keep_values: Iterable[object], other_label: str) -> pd.Series:
    keep_values = set(keep_values)
    return series.where(series.isin(keep_values), other_label)


def build_reference_artifacts(historical_df: pd.DataFrame) -> dict[str, object]:
    artifacts: dict[str, object] = {}

    artifacts["rare_category_maps"] = build_rare_category_maps(historical_df)

    renta_non_missing = historical_df["renta_media_estimada"].dropna()
    pvp_non_missing = historical_df["pvp"].dropna()
    margin_pct_non_missing = safe_divide(
        historical_df["margen_eur"], historical_df["pvp"]
    ).dropna()

    artifacts["segments"] = {
        "pvp_segmento": {
            "bins": [
                float("-inf"),
                float(pvp_non_missing.quantile(0.25)),
                float(pvp_non_missing.quantile(0.50)),
                float(pvp_non_missing.quantile(0.75)),
                float("inf"),
            ],
            "labels": ["ENTRY", "CORE", "UPPER", "PREMIUM"],
        },
        "edad_segmento": {
            "bins": [float("-inf"), 30.0, 40.0, 50.0, 65.0, float("inf")],
            "labels": ["JOVEN", "ADULTO_JOVEN", "ADULTO", "MADURO", "SENIOR"],
        },
        "renta_segmento": {
            "bins": [
                float("-inf"),
                float(renta_non_missing.quantile(0.25)),
                float(renta_non_missing.quantile(0.50)),
                float(renta_non_missing.quantile(0.75)),
                float("inf"),
            ],
            "labels": ["RENTA_BAJA", "RENTA_MEDIA", "RENTA_MEDIA_ALTA", "RENTA_ALTA"],
        },
        "margen_neto_segmento": {
            "bins": [
                float("-inf"),
                0.0,
                float(margin_pct_non_missing.quantile(0.50)),
                float(margin_pct_non_missing.quantile(0.80)),
                float("inf"),
            ],
            "labels": ["PERDIDA", "MARGEN_BAJO", "MARGEN_MEDIO", "MARGEN_ALTO"],
        },
    }

    artifacts["winsor_limits"] = {
        "ratio_pvp_renta": [
            float(historical_df["pvp"].div(historical_df["renta_media_estimada"].replace(0, np.nan)).quantile(0.01)),
            float(historical_df["pvp"].div(historical_df["renta_media_estimada"].replace(0, np.nan)).quantile(0.99)),
        ],
        "kw_por_1000eur": [
            float((historical_df["kw"] / (historical_df["pvp"] / 1000.0)).quantile(0.01)),
            float((historical_df["kw"] / (historical_df["pvp"] / 1000.0)).quantile(0.99)),
        ],
        "margen_neto_sobre_bruto": [
            float(safe_divide(historical_df["margen_eur"], historical_df["margen_eur_bruto"]).quantile(0.01)),
            float(safe_divide(historical_df["margen_eur"], historical_df["margen_eur_bruto"]).quantile(0.99)),
        ],
        "indice_valor_producto": [
            float((historical_df["margen_eur_bruto"] / historical_df["kw"].replace(0, np.nan)).quantile(0.01)),
            float((historical_df["margen_eur_bruto"] / historical_df["kw"].replace(0, np.nan)).quantile(0.99)),
        ],
        "precio_por_kw": [
            float(safe_divide(historical_df["pvp"], historical_df["kw"]).quantile(0.01)),
            float(safe_divide(historical_df["pvp"], historical_df["kw"]).quantile(0.99)),
        ],
        "descuento_por_kw": [
            float(safe_divide(historical_df["margen_eur_bruto"] - historical_df["margen_eur"], historical_df["kw"]).quantile(0.01)),
            float(safe_divide(historical_df["margen_eur_bruto"] - historical_df["margen_eur"], historical_df["kw"]).quantile(0.99)),
        ],
        "margen_por_kw": [
            float(safe_divide(historical_df["margen_eur"], historical_df["kw"]).quantile(0.01)),
            float(safe_divide(historical_df["margen_eur"], historical_df["kw"]).quantile(0.99)),
        ],
    }

    return artifacts


def clip_series(series: pd.Series, lower: float, upper: float) -> pd.Series:
    return series.clip(lower=lower, upper=upper)


def assign_segment(series: pd.Series, bins: list[float], labels: list[str], missing_label: str) -> pd.Series:
    segmented = pd.cut(series, bins=bins, labels=labels, include_lowest=True)
    return segmented.astype("string").fillna(missing_label)


def create_features(df: pd.DataFrame, artifacts: dict[str, object]) -> pd.DataFrame:
    feature_df = pd.DataFrame(index=df.index)
    feature_df["registro_id"] = df["registro_id"]
    feature_df["customer_id"] = df["customer_id"]

    feature_df["pvp"] = df["pvp"]
    feature_df["coste_venta_no_impuestos"] = df["coste_venta_no_impuestos"]
    feature_df["edad"] = df["edad"]
    feature_df["renta_media_estimada"] = df["renta_media_estimada"]
    feature_df["encuesta_cliente_zona_taller"] = df["encuesta_cliente_zona_taller"]
    feature_df["kw"] = df["kw"]
    feature_df["mantenimientos_gratuitos"] = df["mantenimientos_gratuitos"]
    feature_df["lead_compra"] = df["lead_compra"]
    feature_df["motivo_venta"] = df["motivo_venta"]
    feature_df["forma_pago"] = df["forma_pago"]
    feature_df["extension_garantia"] = df["extension_garantia"]
    feature_df["seguro_bateria_largo_plazo"] = df["seguro_bateria_largo_plazo"]
    feature_df["genero"] = df["genero"]
    feature_df["codigo_postal_prefijo"] = df["codigo_postal_prefijo"]
    feature_df["status_social"] = df["status_social"]
    feature_df["modelo"] = df["modelo"]
    feature_df["tipo_carroceria"] = df["tipo_carroceria"]
    feature_df["fuel"] = df["fuel"]
    feature_df["equipamiento"] = df["equipamiento"]
    feature_df["tienda_desc"] = df["tienda_desc"]
    feature_df["origen"] = df["origen"]
    feature_df["margen_eur_bruto"] = df["margen_eur_bruto"]
    feature_df["margen_eur"] = df["margen_eur"]
    feature_df["coste_venta_no_impuestos_missing_flag"] = df["coste_venta_no_impuestos_missing_flag"]
    feature_df["renta_media_estimada_missing_flag"] = df["renta_media_estimada_missing_flag"]
    feature_df["encuesta_cliente_zona_taller_missing_flag"] = df[
        "encuesta_cliente_zona_taller_missing_flag"
    ]
    feature_df["genero_missing_flag"] = df["genero_missing_flag"]
    feature_df["status_social_missing_flag"] = df["status_social_missing_flag"]
    feature_df["seguro_bateria_flag"] = df["seguro_bateria_flag"]
    feature_df["margen_pct_catalogo"] = df["margen_pct_catalogo"]
    feature_df["gastos_marketing_pct_catalogo"] = df["gastos_marketing_pct_catalogo"]
    feature_df["mantenimiento_medio_coste"] = df["mantenimiento_medio_coste"]
    feature_df["comision_marca_pct"] = df["comision_marca_pct"]

    feature_df["motivo_no_particular_flag"] = df["motivo_venta"].eq("No Particular").astype("int8")
    feature_df["venta_financiada_flag"] = df["forma_pago"].isin(
        ["Financiera Marca", "Prestamo Bancario"]
    ).astype("int8")
    feature_df["financiacion_marca_flag"] = df["forma_pago"].eq("Financiera Marca").astype("int8")
    feature_df["prestamo_bancario_flag"] = df["forma_pago"].eq("Prestamo Bancario").astype("int8")
    feature_df["origen_online_flag"] = df["origen"].eq("Internet").astype("int8")
    feature_df["extension_financiada_flag"] = df["extension_garantia"].eq("SI, Financiera").astype("int8")
    feature_df["extension_regalo_flag"] = df["extension_garantia"].eq("SI, Campa a Regalo").astype("int8")
    feature_df["bundle_postventa_score"] = (
        df["mantenimientos_gratuitos"].fillna(0)
        + df["extension_garantia"].ne("NO").astype("int8")
        + df["seguro_bateria_flag"].fillna(0)
    )
    feature_df["engagement_score"] = (
        0.30 * df["lead_compra"].fillna(0)
        + 0.20 * feature_df["financiacion_marca_flag"]
        + 0.15 * feature_df["extension_financiada_flag"]
        + 0.10 * feature_df["origen_online_flag"]
        + 0.10 * feature_df["seguro_bateria_flag"].fillna(0)
        + 0.15 * feature_df["bundle_postventa_score"].fillna(0).clip(0, 3).div(3.0)
    )

    equipamiento_map = {"Low": 0, "Mid": 1, "Mid-High": 2, "High": 3}
    feature_df["equipamiento_nivel"] = df["equipamiento"].map(equipamiento_map).astype("Int64")

    feature_df["modelo_grupo"] = apply_rare_group(
        df["modelo"],
        artifacts["rare_category_maps"]["modelo"]["keep_values"],
        artifacts["rare_category_maps"]["modelo"]["other_label"],
    )
    feature_df["status_social_grupo"] = apply_rare_group(
        df["status_social"],
        artifacts["rare_category_maps"]["status_social"]["keep_values"],
        artifacts["rare_category_maps"]["status_social"]["other_label"],
    )
    feature_df["extension_garantia_grupo"] = apply_rare_group(
        df["extension_garantia"],
        artifacts["rare_category_maps"]["extension_garantia"]["keep_values"],
        artifacts["rare_category_maps"]["extension_garantia"]["other_label"],
    )

    feature_df["pvp_segmento"] = assign_segment(
        df["pvp"],
        artifacts["segments"]["pvp_segmento"]["bins"],
        artifacts["segments"]["pvp_segmento"]["labels"],
        missing_label="PVP_DESCONOCIDO",
    )
    feature_df["edad_segmento"] = assign_segment(
        df["edad"],
        artifacts["segments"]["edad_segmento"]["bins"],
        artifacts["segments"]["edad_segmento"]["labels"],
        missing_label="EDAD_DESCONOCIDA",
    )
    feature_df["renta_segmento"] = assign_segment(
        df["renta_media_estimada"],
        artifacts["segments"]["renta_segmento"]["bins"],
        artifacts["segments"]["renta_segmento"]["labels"],
        missing_label="RENTA_DESCONOCIDA",
    )

    margen_neto_pct = safe_divide(df["margen_eur"], df["pvp"])
    feature_df["margen_neto_segmento"] = assign_segment(
        margen_neto_pct,
        artifacts["segments"]["margen_neto_segmento"]["bins"],
        artifacts["segments"]["margen_neto_segmento"]["labels"],
        missing_label="MARGEN_DESCONOCIDO",
    )

    feature_df["margen_neto_pct"] = margen_neto_pct
    feature_df["descuento_implicito_eur"] = df["margen_eur_bruto"] - df["margen_eur"]
    feature_df["descuento_implicito_pct"] = safe_divide(
        feature_df["descuento_implicito_eur"], df["pvp"]
    )
    feature_df["coste_venta_pct"] = safe_divide(df["coste_venta_no_impuestos"], df["pvp"])
    feature_df["mantenimiento_sobre_pvp_pct"] = safe_divide(df["mantenimiento_medio_coste"], df["pvp"])
    feature_df["marketing_sobre_margen_pct"] = safe_divide(df["gastos_marketing_pct_catalogo"], df["margen_pct_catalogo"])
    feature_df["comision_sobre_margen_pct"] = safe_divide(df["comision_marca_pct"], df["margen_pct_catalogo"])

    ratio_pvp_renta = safe_divide(df["pvp"], df["renta_media_estimada"])
    feature_df["ratio_pvp_renta"] = clip_series(
        ratio_pvp_renta,
        *artifacts["winsor_limits"]["ratio_pvp_renta"],
    )

    kw_por_1000eur = df["kw"] / (df["pvp"] / 1000.0)
    feature_df["kw_por_1000eur"] = clip_series(
        kw_por_1000eur,
        *artifacts["winsor_limits"]["kw_por_1000eur"],
    )
    feature_df["precio_por_kw"] = clip_series(
        safe_divide(df["pvp"], df["kw"]),
        *artifacts["winsor_limits"]["precio_por_kw"],
    )
    feature_df["descuento_por_kw"] = clip_series(
        safe_divide(feature_df["descuento_implicito_eur"], df["kw"]),
        *artifacts["winsor_limits"]["descuento_por_kw"],
    )
    feature_df["margen_por_kw"] = clip_series(
        safe_divide(df["margen_eur"], df["kw"]),
        *artifacts["winsor_limits"]["margen_por_kw"],
    )

    margen_neto_sobre_bruto = safe_divide(df["margen_eur"], df["margen_eur_bruto"])
    feature_df["margen_neto_sobre_bruto"] = clip_series(
        margen_neto_sobre_bruto,
        *artifacts["winsor_limits"]["margen_neto_sobre_bruto"],
    )

    indice_valor_producto = safe_divide(df["margen_eur_bruto"], df["kw"])
    feature_df["indice_valor_producto"] = clip_series(
        indice_valor_producto,
        *artifacts["winsor_limits"]["indice_valor_producto"],
    )
    feature_df["bundle_por_precio_pct"] = safe_divide(
        feature_df["bundle_postventa_score"] * df["mantenimiento_medio_coste"],
        df["pvp"],
    )
    feature_df["residuo_renta_vehiculo"] = df["renta_media_estimada"] - df["pvp"]
    feature_df["valor_financiado_estimado"] = np.where(
        feature_df["venta_financiada_flag"].eq(1),
        df["pvp"] - feature_df["descuento_implicito_eur"].fillna(0),
        0.0,
    )
    feature_df["presion_costes_pct"] = (
        feature_df["mantenimiento_sobre_pvp_pct"].fillna(0)
        + df["comision_marca_pct"].fillna(0).div(100.0)
        + df["gastos_marketing_pct_catalogo"].fillna(0).div(100.0)
    )

    feature_df["modelo_equipamiento_combo"] = (
        feature_df["modelo_grupo"].astype("string") + "|" + df["equipamiento"].astype("string")
    )
    feature_df["modelo_origen_combo"] = (
        feature_df["modelo_grupo"].astype("string") + "|" + df["origen"].astype("string")
    )
    feature_df["pago_motivo_combo"] = (
        df["forma_pago"].astype("string") + "|" + df["motivo_venta"].astype("string")
    )
    feature_df["pago_origen_combo"] = (
        df["forma_pago"].astype("string") + "|" + df["origen"].astype("string")
    )
    feature_df["valor_cliente_segmento"] = (
        feature_df["pvp_segmento"].astype("string")
        + "|"
        + feature_df["renta_segmento"].astype("string")
        + "|"
        + feature_df["margen_neto_segmento"].astype("string")
    )
    feature_df["perfil_postventa_segmento"] = (
        feature_df["extension_garantia_grupo"].astype("string")
        + "|"
        + feature_df["seguro_bateria_largo_plazo"].astype("string")
        + "|"
        + feature_df["forma_pago"].astype("string")
    )

    for column in CATEGORICAL_FEATURE_COLUMNS + ["registro_id"]:
        feature_df[column] = feature_df[column].astype("string")

    return feature_df[FEATURE_COLUMNS]


def build_governance_table(historical_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for column in historical_df.columns:
        if column == TARGET_COLUMN:
            rows.append(
                {
                    "column": column,
                    "status": "target",
                    "reason": "Variable objetivo del problema.",
                }
            )
        elif column in ID_COLUMNS:
            rows.append(
                {
                    "column": column,
                    "status": "traceability_only",
                    "reason": "Se conserva para trazabilidad y validacion por grupos, no para modelar.",
                }
            )
        elif column in FEATURE_COLUMNS:
            rows.append(
                {
                    "column": column,
                    "status": "selected_raw",
                    "reason": "Feature retenida para modelado production-safe.",
                }
            )
        else:
            rows.append(
                {
                    "column": column,
                    "status": "excluded",
                    "reason": EXCLUSION_REASONS.get(
                        column,
                        "Excluida por redundancia, falta de estabilidad o falta de disponibilidad.",
                    ),
                }
            )

    derived_only = [column for column in FEATURE_COLUMNS if column not in historical_df.columns]
    for column in derived_only:
        rows.append(
            {
                "column": column,
                "status": "derived_feature",
                "reason": "Feature derivada en 02_feature_engineering.",
            }
        )

    governance = pd.DataFrame(rows).sort_values(["status", "column"]).reset_index(drop=True)
    return governance


def build_manifest(
    historical_features: pd.DataFrame,
    new_features: pd.DataFrame,
    governance: pd.DataFrame,
    artifacts: dict[str, object],
) -> dict[str, object]:
    selected_features = MODEL_FEATURE_COLUMNS
    categorical_features = CATEGORICAL_FEATURE_COLUMNS
    numeric_features = [column for column in selected_features if column not in categorical_features]

    return {
        "source_files": {
            "historical": str(HISTORICAL_FILE),
            "new_clients": str(NEW_CLIENTS_FILE),
        },
        "output_files": {
            "historical_features": str(TABLES_DIR / "historico_features.csv"),
            "new_clients_features": str(TABLES_DIR / "nuevos_clientes_features.csv"),
            "governance": str(TABLES_DIR / "feature_governance.csv"),
        },
        "row_counts": {
            "historical": int(len(historical_features)),
            "new_clients": int(len(new_features)),
        },
        "selected_feature_count": len(selected_features),
        "categorical_feature_count": len(categorical_features),
        "numeric_feature_count": len(numeric_features),
        "selected_features": selected_features,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "excluded_columns": governance.loc[governance["status"] == "excluded", "column"].tolist(),
        "critical_assumptions": [
            "El modelo final debe entrenarse solo con features disponibles en scoring sobre nuevos clientes.",
            "Se excluyen variables de taller y temporalidad relativa porque el scoring real ocurre sin historial postventa y con fecha_base desalineada.",
            "La validacion del modelo posterior debe hacerse por grupos de customer_id para evitar fuga entre cliente repetido y split aleatorio.",
        ],
        "reference_artifacts": artifacts,
    }


def save_outputs(
    historical_features: pd.DataFrame,
    new_features: pd.DataFrame,
    governance: pd.DataFrame,
    manifest: dict[str, object],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    historical_features.to_csv(TABLES_DIR / "historico_features.csv", index=False)
    new_features.to_csv(TABLES_DIR / "nuevos_clientes_features.csv", index=False)
    governance.to_csv(TABLES_DIR / "feature_governance.csv", index=False)
    with open(OUTPUT_DIR / "feature_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


def main() -> None:
    historical_df = load_dataframe(HISTORICAL_FILE)
    new_df = load_dataframe(NEW_CLIENTS_FILE)

    reference_artifacts = build_reference_artifacts(historical_df)

    historical_features = create_features(historical_df, reference_artifacts)
    historical_features[TARGET_COLUMN] = historical_df[TARGET_COLUMN]

    new_features = create_features(new_df, reference_artifacts)

    governance = build_governance_table(historical_df)
    manifest = build_manifest(historical_features, new_features, governance, reference_artifacts)

    save_outputs(historical_features, new_features, governance, manifest)

    print("Feature engineering completado.")
    print(f"Historico features: {TABLES_DIR / 'historico_features.csv'}")
    print(f"Nuevos clientes features: {TABLES_DIR / 'nuevos_clientes_features.csv'}")
    print(f"Governance: {TABLES_DIR / 'feature_governance.csv'}")
    print(f"Manifest: {OUTPUT_DIR / 'feature_manifest.json'}")


if __name__ == "__main__":
    main()
