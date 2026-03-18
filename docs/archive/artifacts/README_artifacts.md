# Guia De Artifacts

Esta carpeta contiene todos los outputs del pipeline. No todos tienen el mismo peso.

La forma correcta de leerlos es:

- `principal`: evidencia que sostiene la narrativa del proyecto y la app.
- `soporte`: material util si hay que defender una decision o abrir mas detalle.
- `tecnico`: salidas de reproducibilidad, debugging o trazabilidad que no conviene poner en primera linea.

## 00 EDA

### Principal

- `00_eda/eda_summary.json`
- `00_eda/tables/historical_column_profile.csv`
- `00_eda/tables/new_clients_column_profile.csv`
- `00_eda/tables/schema_comparison.csv`
- `00_eda/historical_target_distribution.png`
- `00_eda/top_models_raw.png`
- `00_eda/temporal_churn_patterns.png`

### Soporte

- `00_eda/historical_missingness_top20.png`
- `00_eda/new_clients_missingness_top20.png`
- `00_eda/missing_zero_overview.png`
- `00_eda/model_churn_overview.png`

### Tecnico

- `00_eda/numeric_distributions_grid.png`
- `00_eda/categorical_distributions_grid.png`
- `00_eda/numeric_bivariate_churn.png`
- `00_eda/categorical_bivariate_churn.png`
- `00_eda/correlation_heatmap_churn.png`
- `00_eda/outlier_overview.png`
- `00_eda/pvp_distribution_raw.png`
- `00_eda/tables/historical_numeric_summary.csv`
- `00_eda/tables/new_clients_numeric_summary.csv`
- `00_eda/tables/historical_top_categories.csv`
- `00_eda/tables/new_clients_top_categories.csv`

## 01 Preprocessing

### Principal

- `01_preprocessing/preprocessing_report.json`
- `01_preprocessing/tables/diccionario_columnas.csv`

### Tecnico

- `01_preprocessing/tables/historico_preprocesado.csv`
- `01_preprocessing/tables/nuevos_clientes_preprocesado.csv`

## 02 Feature Engineering

### Principal

- `02_feature_engineering/feature_manifest.json`
- `02_feature_engineering/tables/feature_governance.csv`

### Tecnico

- `02_feature_engineering/tables/historico_features.csv`
- `02_feature_engineering/tables/nuevos_clientes_features.csv`

## 03 Entrenamiento

### Principal

- `03_entrenamiento/training_summary.json`
- `03_entrenamiento/tables/cv_model_comparison.csv`
- `03_entrenamiento/precision_at_k_cv.png`
- `03_entrenamiento/model_explainability/feature_importance_grouped.png`
- `03_entrenamiento/model_explainability/directional_risk_drivers.png`

### Soporte

- `03_entrenamiento/survival_aft_summary.json`
- `03_entrenamiento/top_model_cv_curves/*.png`
- `03_entrenamiento/model_explainability/tables/*.csv`

### Tecnico

- `03_entrenamiento/best_model.joblib`
- `03_entrenamiento/training_artifacts.joblib`
- `03_entrenamiento/survival_aft_booster.json`
- `03_entrenamiento/survival_aft_preprocessor.joblib`
- `03_entrenamiento/survival_aft_calibrator.joblib`
- `03_entrenamiento/tables/*predictions.csv`
- `03_entrenamiento/tables/cv_results_by_fold.csv`

## 04 Evaluacion

### Principal

- `04_evaluacion/evaluation_summary.json`
- `04_evaluacion/threshold_tradeoff_oof.png`
- `04_evaluacion/roc_pr_curves_holdout.png`
- `04_evaluacion/calibration_curve_holdout.png`
- `04_evaluacion/lift_gains_holdout.png`
- `04_evaluacion/tables/threshold_validation_holdout.csv`

### Soporte

- `04_evaluacion/confusion_matrix_recommended_threshold.png`
- `04_evaluacion/tables/decile_analysis_holdout.csv`
- `04_evaluacion/tables/cohort_diagnostics_holdout.csv`

### Tecnico

- `04_evaluacion/tables/threshold_analysis_oof.csv`
- `04_evaluacion/tables/calibration_table_holdout.csv`

## 05 Prediccion Nuevos

### Principal

- `05_prediccion_nuevos/prediction_summary.json`
- `05_prediccion_nuevos/tables/clientes_prioridad.csv`
- `05_prediccion_nuevos/tables/segment_summary.csv`
- `05_prediccion_nuevos/probability_distribution_new_clients.png`
- `05_prediccion_nuevos/cltv_vs_risk_segment.png`
- `05_prediccion_nuevos/validation_vs_history/validation_summary.json`
- `05_prediccion_nuevos/validation_vs_history/topk_expected_churn_capture.png`
- `05_prediccion_nuevos/validation_vs_history/aggregate_rate_comparison.png`

### Soporte

- `05_prediccion_nuevos/top_tiendas_riesgo.png`
- `05_prediccion_nuevos/risk_profile_new_clients.png`
- `05_prediccion_nuevos/segment_distribution_new_clients.png`
- `05_prediccion_nuevos/validation_vs_history/consistency_scatter_dimensions.png`
- `05_prediccion_nuevos/validation_vs_history/bucket_alignment_price_margin.png`
- `05_prediccion_nuevos/validation_vs_history/segment_economics_validation.png`

### Tecnico

- `05_prediccion_nuevos/tables/predicciones_nuevos.csv`
- `05_prediccion_nuevos/tables/tienda_risk_summary.csv`
- `05_prediccion_nuevos/tables/modelo_risk_summary.csv`
- `05_prediccion_nuevos/status_social_risk_distribution.png`
- `05_prediccion_nuevos/en_garantia_risk_distribution.png`
- `05_prediccion_nuevos/validation_vs_history/tables/*.csv`

## 06 Estrategia Comercial

### Principal

- `06_estrategia_comercial/strategy_summary.json`
- `06_estrategia_comercial/tables/clientes_campana.csv`
- `06_estrategia_comercial/tables/capacity_scenarios.csv`
- `06_estrategia_comercial/tables/segment_strategy_summary.csv`
- `06_estrategia_comercial/incremental_margin_by_segment.png`
- `06_estrategia_comercial/campaign_clients_activated.png`

### Soporte

- `06_estrategia_comercial/top_tiendas_valor_esperado.png`
- `06_estrategia_comercial/campaign_mix.png`
- `06_estrategia_comercial/campaign_cost_benefit_summary.png`
- `06_estrategia_comercial/tables/tienda_strategy_summary.csv`
- `06_estrategia_comercial/tables/campaign_mix_summary.csv`

### Tecnico

- `06_estrategia_comercial/tables/estrategia_clientes.csv`

## Regla practica

Si hay que enseñar el proyecto rapido:

1. leer `training_summary.json`, `evaluation_summary.json`, `prediction_summary.json` y `strategy_summary.json`
2. apoyar la explicacion con `threshold_tradeoff_oof.png`, `roc_pr_curves_holdout.png`, `probability_distribution_new_clients.png` e `incremental_margin_by_segment.png`
3. dejar el resto como anexo tecnico o material de defensa
