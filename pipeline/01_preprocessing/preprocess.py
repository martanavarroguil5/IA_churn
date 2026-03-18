"""Limpieza, homologacion y enriquecimiento base previos al feature engineering."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.project_paths import PREPROCESSING_ARTIFACTS_DIR, PREPROCESSING_TABLES_DIR, RAW_DATA_DIR  # noqa: E402

RAW_DIR = RAW_DATA_DIR
OUTPUT_DIR = PREPROCESSING_ARTIFACTS_DIR
TABLES_DIR = PREPROCESSING_TABLES_DIR

HISTORICAL_FILE = RAW_DIR / "bq-results-20260211-093843-1770799837095.csv"
NEW_CLIENTS_FILE = RAW_DIR / "nuevos_clientes.csv"
COSTS_FILE = RAW_DIR / "Costes.csv"

COLUMN_RENAME_MAP = {
    "CODE": "registro_id",
    "Sales_Date": "fecha_venta",
    "Id_Producto": "id_producto",
    "Customer_ID": "customer_id",
    "PVP": "pvp",
    "MOTIVO_VENTA": "motivo_venta",
    "FORMA_PAGO": "forma_pago",
    "EXTENSION_GARANTIA": "extension_garantia",
    "SEGURO_BATERIA_LARGO_PLAZO": "seguro_bateria_largo_plazo",
    "MANTENIMIENTO_GRATUITO": "mantenimientos_gratuitos",
    "FIN_GARANTIA": "fecha_fin_garantia",
    "BASE_DATE": "fecha_base",
    "EN_GARANTIA": "en_garantia",
    "COSTE_VENTA_NO_IMPUESTOS": "coste_venta_no_impuestos",
    "GENERO": "genero",
    "CODIGO_POSTAL": "codigo_postal",
    "Edad": "edad",
    "RENTA_MEDIA_ESTIMADA": "renta_media_estimada",
    "ENCUESTA_CLIENTE_ZONA_TALLER": "encuesta_cliente_zona_taller",
    "STATUS_SOCIAL": "status_social",
    "Modelo": "modelo",
    "TIPO_CARROCERIA": "tipo_carroceria",
    "Fuel": "fuel",
    "TRANSMISION_ID": "transmision",
    "Equipamiento": "equipamiento",
    "Kw": "kw",
    "Revisiones": "revisiones",
    "Km_medio_por_revision": "km_medio_por_revision",
    "km_ultima_revision": "km_ultima_revision",
    "QUEJA": "queja",
    "Lead_compra": "lead_compra",
    "Lead_compra_1": "lead_compra_duplicado",
    "Fue_Lead": "fue_lead",
    "TIENDA_DESC": "tienda_desc",
    "PROV_DESC": "prov_desc",
    "ZONA": "zona",
    "Origen": "origen",
    "Margen_eur_bruto": "margen_eur_bruto",
    "Margen_eur": "margen_eur",
    "DAYS_LAST_SERVICE": "days_last_service",
    "Churn_400": "churn_400",
}

DATE_COLUMNS = ["fecha_venta", "fecha_fin_garantia", "fecha_base"]
TEXT_COLUMNS = [
    "motivo_venta",
    "forma_pago",
    "extension_garantia",
    "seguro_bateria_largo_plazo",
    "en_garantia",
    "genero",
    "codigo_postal",
    "status_social",
    "modelo",
    "tipo_carroceria",
    "fuel",
    "transmision",
    "equipamiento",
    "queja",
    "tienda_desc",
    "prov_desc",
    "zona",
    "origen",
]
NUMERIC_COLUMNS = [
    "customer_id",
    "pvp",
    "mantenimientos_gratuitos",
    "coste_venta_no_impuestos",
    "edad",
    "renta_media_estimada",
    "encuesta_cliente_zona_taller",
    "kw",
    "revisiones",
    "km_medio_por_revision",
    "km_ultima_revision",
    "lead_compra",
    "fue_lead",
    "margen_eur_bruto",
    "margen_eur",
    "days_last_service",
]
ZERO_AS_MISSING_COLUMNS = [
    "coste_venta_no_impuestos",
    "renta_media_estimada",
    "encuesta_cliente_zona_taller",
]
SPECIAL_NOTES = {
    "registro_id": "Identificador operativo. Conservar para trazabilidad, excluir del modelo.",
    "customer_id": "Cliente repetido en 11.562 casos historicos; usar con cuidado en train/test.",
    "codigo_postal": "Se conserva como string y se deriva el prefijo postal.",
    "days_last_service": "Variable casi definicional respecto al target; reservar fuera del modelo base.",
    "followup_days": "Se usa para identificar cohortes maduras y evitar censura temporal en el target.",
    "target_mature_400_flag": "Bandera de observacion suficiente para entrenar churn_400 sin negativos artificiales por falta de tiempo.",
    "lead_compra_duplicado": "Columna duplicada en nuevos clientes; se elimina tras validacion.",
    "fue_lead": "Redundante con origen en historico; se sustituye por una bandera derivada de origen.",
    "queja": "Los nuevos clientes llegan sin informacion de quejas; se marca como DESCONOCIDO.",
}


def load_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_costs(path: Path) -> pd.DataFrame:
    costs = pd.read_csv(path).rename(
        columns={
            "Modelo": "modelo",
            "Margen": "margen_pct_catalogo",
            "Costetransporte": "coste_transporte",
            "Margendistribuidor": "margen_distribuidor_pct",
            "GastosMarketing": "gastos_marketing_pct_catalogo",
            "Mantenimiento_medio": "mantenimiento_medio_coste",
            "Comisión_Marca": "comision_marca_pct",
        }
    )
    return costs


def clean_text(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if not text:
        return pd.NA
    return " ".join(text.split())


def harmonize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=COLUMN_RENAME_MAP).copy()
    if "lead_compra_duplicado" in df.columns:
        df = df.drop(columns=["lead_compra_duplicado"])
    if "days_last_service" not in df.columns:
        df["days_last_service"] = np.nan
    return df


def cast_and_standardize(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    df = harmonize_columns(df)

    for column in DATE_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], dayfirst=True, errors="coerce")

    for column in TEXT_COLUMNS:
        if column in df.columns:
            df[column] = df[column].map(clean_text).astype("string")

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "churn_400" in df.columns:
        df["churn_400"] = df["churn_400"].map({"Y": 1, "N": 0}).astype("Int64")

    df["dataset"] = dataset_name
    return df


def add_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    for column in ZERO_AS_MISSING_COLUMNS:
        if column in df.columns:
            df[f"{column}_missing_flag"] = (
                df[column].isna() | df[column].eq(0)
            ).astype("int8")
            df[column] = df[column].replace(0, np.nan)

    if "revisiones" in df.columns:
        df["sin_revisiones_flag"] = df["revisiones"].fillna(0).eq(0).astype("int8")

    for column in ["km_medio_por_revision", "km_ultima_revision", "days_last_service"]:
        if column in df.columns:
            df[f"{column}_missing_flag"] = (
                df[column].isna() | df.get("sin_revisiones_flag", 0).eq(1)
            ).astype("int8")
            if "revisiones" in df.columns:
                df[column] = df[column].where(df["revisiones"].fillna(0).gt(0))

    if "queja" in df.columns:
        df["queja_informada_flag"] = df["queja"].notna().astype("int8")
        df["queja"] = df["queja"].fillna("DESCONOCIDO")

    for column in ["genero", "status_social"]:
        if column in df.columns:
            df[f"{column}_missing_flag"] = df[column].isna().astype("int8")
            df[column] = df[column].fillna("DESCONOCIDO")

    return df


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    if {"fecha_base", "fecha_venta"}.issubset(df.columns):
        df["antiguedad_vehiculo_dias"] = (df["fecha_base"] - df["fecha_venta"]).dt.days
        df["antiguedad_vehiculo_anios"] = (
            df["antiguedad_vehiculo_dias"] / 365.25
        ).round(2)
        df["followup_days"] = df["antiguedad_vehiculo_dias"]
        df["anio_venta"] = df["fecha_venta"].dt.year.astype("Int64")
        df["mes_venta"] = df["fecha_venta"].dt.month.astype("Int64")
        df["trimestre_venta"] = df["fecha_venta"].dt.quarter.astype("Int64")

    if {"fecha_fin_garantia", "fecha_base"}.issubset(df.columns):
        df["dias_hasta_fin_garantia"] = (
            df["fecha_fin_garantia"] - df["fecha_base"]
        ).dt.days
        df["garantia_vencida_flag"] = df["dias_hasta_fin_garantia"].lt(0).astype("int8")

    if "origen" in df.columns:
        df["origen_internet_flag"] = df["origen"].eq("Internet").astype("int8")
        if "fue_lead" in df.columns:
            df = df.drop(columns=["fue_lead"])

    if "codigo_postal" in df.columns:
        postal_digits = df["codigo_postal"].str.extract(r"(\d+)")[0]
        df["codigo_postal_prefijo"] = postal_digits.str.zfill(5).str[:2].astype("string")

    if "extension_garantia" in df.columns:
        df["extension_garantia_flag"] = df["extension_garantia"].ne("NO").astype("int8")

    if "seguro_bateria_largo_plazo" in df.columns:
        df["seguro_bateria_flag"] = (
            df["seguro_bateria_largo_plazo"].eq("SI").astype("int8")
        )

    if "queja" in df.columns:
        df["queja_flag"] = df["queja"].eq("SI").astype("int8")

    return df


def add_target_maturity_flags(df: pd.DataFrame) -> pd.DataFrame:
    if "followup_days" not in df.columns:
        return df

    mature_window = 606
    df["target_mature_400_flag"] = df["followup_days"].ge(mature_window).astype("int8")
    return df


def merge_costs(df: pd.DataFrame, costs: pd.DataFrame) -> pd.DataFrame:
    merged = df.merge(costs, how="left", on="modelo", validate="many_to_one")
    merged["costes_modelo_missing_flag"] = (
        merged["margen_pct_catalogo"].isna().astype("int8")
    )
    return merged


def build_column_dictionary(hist: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    all_columns = sorted(set(hist.columns) | set(new.columns))
    rows = []
    for column in all_columns:
        if column == "churn_400":
            role = "target"
        elif column in {
            "registro_id",
            "customer_id",
            "id_producto",
            "codigo_postal",
            "fecha_base",
            "dataset",
        }:
            role = "identifier_or_traceability"
        elif column in {"days_last_service"}:
            role = "leakage_candidate"
        elif column in {"followup_days", "target_mature_400_flag"}:
            role = "target_support"
        else:
            role = "candidate_feature"

        rows.append(
            {
                "column": column,
                "historico": column in hist.columns,
                "nuevos_clientes": column in new.columns,
                "dtype_historico": str(hist[column].dtype) if column in hist.columns else "",
                "dtype_nuevos": str(new[column].dtype) if column in new.columns else "",
                "recommended_role": role,
                "notes": SPECIAL_NOTES.get(column, ""),
            }
        )

    return pd.DataFrame(rows)


def build_report(
    historical_raw: pd.DataFrame,
    historical_clean: pd.DataFrame,
    new_raw: pd.DataFrame,
    new_clean: pd.DataFrame,
) -> dict:
    overlap_customers = len(
        set(new_raw["Customer_ID"]).intersection(set(historical_raw["Customer_ID"]))
    )

    excluded_from_model = [
        "registro_id",
        "customer_id",
        "id_producto",
        "codigo_postal",
        "fecha_base",
        "days_last_service",
    ]
    model_candidate_columns = sorted(
        set(historical_clean.columns)
        .intersection(set(new_clean.columns))
        .difference(excluded_from_model)
    )

    report = {
        "source_files": {
            "historical": HISTORICAL_FILE.name,
            "new_clients": NEW_CLIENTS_FILE.name,
            "costs": COSTS_FILE.name,
        },
        "row_counts": {
            "historical_raw": int(len(historical_raw)),
            "historical_clean": int(len(historical_clean)),
            "new_raw": int(len(new_raw)),
            "new_clean": int(len(new_clean)),
        },
        "schema_alignment": {
            "only_in_historical_raw": sorted(
                set(historical_raw.columns) - set(new_raw.columns)
            ),
            "only_in_new_raw": sorted(set(new_raw.columns) - set(historical_raw.columns)),
        },
        "target_distribution": {
            str(key): int(value)
            for key, value in historical_clean["churn_400"].value_counts(dropna=False).items()
        },
        "key_findings": [
            "DAYS_LAST_SERVICE queda fuera del modelo base por riesgo alto de leakage.",
            "El target churn_400 presenta censura temporal severa: antes de 606 dias de seguimiento no aparecen positivos.",
            "Se crea target_mature_400_flag para entrenar y validar solo sobre cohortes con ventana suficiente.",
            "Fue_Lead es redundante con origen y se sustituye por origen_internet_flag.",
            "Lead_compra_1 aparece solo en nuevos clientes y duplica Lead_compra; se elimina.",
            "Los 10.000 nuevos clientes no tienen revisiones ni kilometraje de taller; esas columnas se marcan como no informadas.",
            "QUEJA llega completamente vacia en nuevos clientes; se normaliza a DESCONOCIDO y se anade una bandera de presencia.",
            "Customer_ID se repite entre filas y tambien entre historico y nuevos clientes; conviene vigilar fugas al validar.",
        ],
        "recommended_exclusions_from_model": excluded_from_model,
        "quality_metrics": {
            "historical_duplicate_rows": int(historical_raw.duplicated().sum()),
            "historical_duplicate_registro_id": int(
                historical_raw["CODE"].duplicated().sum()
            ),
            "historical_duplicate_customer_id": int(
                historical_raw["Customer_ID"].duplicated().sum()
            ),
            "customer_id_overlap_historical_vs_new": overlap_customers,
            "days_last_service_missing_rate_historical": round(
                float(historical_clean["days_last_service"].isna().mean()), 4
            ),
            "queja_missing_rate_new_raw": round(float(new_raw["QUEJA"].isna().mean()), 4),
            "new_clients_without_revisions_rate": round(
                float(new_clean["sin_revisiones_flag"].mean()), 4
            ),
            "min_positive_followup_days_historical": int(
                historical_clean.loc[historical_clean["churn_400"].eq(1), "followup_days"].min()
            ),
            "mature_target_400_share_historical": round(
                float(historical_clean["target_mature_400_flag"].mean()), 4
            ),
        },
        "model_candidate_columns": model_candidate_columns,
    }
    return report


def save_outputs(
    historical_clean: pd.DataFrame,
    new_clean: pd.DataFrame,
    report: dict,
    column_dictionary: pd.DataFrame,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    historical_clean.to_csv(TABLES_DIR / "historico_preprocesado.csv", index=False)
    new_clean.to_csv(TABLES_DIR / "nuevos_clientes_preprocesado.csv", index=False)
    column_dictionary.to_csv(TABLES_DIR / "diccionario_columnas.csv", index=False)
    with open(OUTPUT_DIR / "preprocessing_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


def main() -> None:
    historical_raw = load_dataset(HISTORICAL_FILE)
    new_raw = load_dataset(NEW_CLIENTS_FILE)
    costs = load_costs(COSTS_FILE)

    historical_clean = cast_and_standardize(historical_raw, dataset_name="historico")
    new_clean = cast_and_standardize(new_raw, dataset_name="nuevos_clientes")

    historical_clean = add_quality_flags(historical_clean)
    new_clean = add_quality_flags(new_clean)

    historical_clean = add_base_features(historical_clean)
    new_clean = add_base_features(new_clean)

    historical_clean = add_target_maturity_flags(historical_clean)
    new_clean = add_target_maturity_flags(new_clean)

    historical_clean = merge_costs(historical_clean, costs)
    new_clean = merge_costs(new_clean, costs)

    column_dictionary = build_column_dictionary(historical_clean, new_clean)
    report = build_report(historical_raw, historical_clean, new_raw, new_clean)

    save_outputs(historical_clean, new_clean, report, column_dictionary)

    print("Preprocessing completado.")
    print(f"Historico limpio: {TABLES_DIR / 'historico_preprocesado.csv'}")
    print(f"Nuevos clientes limpios: {TABLES_DIR / 'nuevos_clientes_preprocesado.csv'}")
    print(f"Informe: {OUTPUT_DIR / 'preprocessing_report.json'}")


if __name__ == "__main__":
    main()
