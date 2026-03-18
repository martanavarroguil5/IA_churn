"""Rutas canonicas del proyecto para codigo, datos, docs y artefactos."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_ANALYSIS_DIR = DOCS_DIR / "analysis"
DOCS_BUSINESS_DIR = DOCS_DIR / "business"
DOCS_PRESENTATION_DIR = DOCS_DIR / "presentation"
DOCS_REFERENCE_DIR = DOCS_DIR / "reference"

PIPELINE_DIR = PROJECT_ROOT / "pipeline"
EDA_DIR = PIPELINE_DIR / "00_eda"
PREPROCESSING_DIR = PIPELINE_DIR / "01_preprocessing"
FEATURE_ENGINEERING_DIR = PIPELINE_DIR / "02_feature_engineering"
TRAINING_DIR = PIPELINE_DIR / "03_entrenamiento"
EVALUATION_DIR = PIPELINE_DIR / "04_evaluacion"
PREDICTION_DIR = PIPELINE_DIR / "05_prediccion_nuevos"
STRATEGY_DIR = PIPELINE_DIR / "06_estrategia_comercial"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EDA_ARTIFACTS_DIR = ARTIFACTS_DIR / "00_eda"
EDA_TABLES_DIR = EDA_ARTIFACTS_DIR / "tables"
PREPROCESSING_ARTIFACTS_DIR = ARTIFACTS_DIR / "01_preprocessing"
PREPROCESSING_TABLES_DIR = PREPROCESSING_ARTIFACTS_DIR / "tables"
FEATURE_ENGINEERING_ARTIFACTS_DIR = ARTIFACTS_DIR / "02_feature_engineering"
FEATURE_ENGINEERING_TABLES_DIR = FEATURE_ENGINEERING_ARTIFACTS_DIR / "tables"
TRAINING_ARTIFACTS_DIR = ARTIFACTS_DIR / "03_entrenamiento"
TRAINING_TABLES_DIR = TRAINING_ARTIFACTS_DIR / "tables"
TRAINING_EXPLAINABILITY_DIR = TRAINING_ARTIFACTS_DIR / "model_explainability"
TRAINING_EXPLAINABILITY_TABLES_DIR = TRAINING_EXPLAINABILITY_DIR / "tables"
TRAINING_CV_CURVES_DIR = TRAINING_ARTIFACTS_DIR / "top_model_cv_curves"
TRAINING_CV_CURVES_TABLES_DIR = TRAINING_CV_CURVES_DIR / "tables"
EVALUATION_ARTIFACTS_DIR = ARTIFACTS_DIR / "04_evaluacion"
EVALUATION_TABLES_DIR = EVALUATION_ARTIFACTS_DIR / "tables"
PREDICTION_ARTIFACTS_DIR = ARTIFACTS_DIR / "05_prediccion_nuevos"
PREDICTION_TABLES_DIR = PREDICTION_ARTIFACTS_DIR / "tables"
PREDICTION_VALIDATION_DIR = PREDICTION_ARTIFACTS_DIR / "validation_vs_history"
PREDICTION_VALIDATION_TABLES_DIR = PREDICTION_VALIDATION_DIR / "tables"
STRATEGY_ARTIFACTS_DIR = ARTIFACTS_DIR / "06_estrategia_comercial"
STRATEGY_TABLES_DIR = STRATEGY_ARTIFACTS_DIR / "tables"


def resolve_artifact_path(path: str | Path, preferred_dir: Path | None = None) -> Path:
    """Resuelve una ruta de artefacto absoluta o relativa con fallback opcional."""

    candidate = Path(path)
    if candidate.exists():
        return candidate
    if preferred_dir is not None:
        fallback = preferred_dir / candidate.name
        if fallback.exists():
            return fallback
        return fallback
    return candidate
