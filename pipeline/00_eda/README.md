# 00 EDA

Este modulo inspecciona los datos raw antes de cualquier limpieza o feature engineering.

## Objetivo

- Ver el esquema real de entrada antes de transformar nada.
- Detectar faltantes, duplicados y diferencias de columnas entre historico y nuevos clientes.
- Dejar una referencia reproducible de calidad y distribucion del dato base.

## Salidas

### Tablas

- `tables/historical_column_profile.csv`
- `tables/new_clients_column_profile.csv`
- `tables/schema_comparison.csv`
- `tables/historical_numeric_summary.csv`
- `tables/new_clients_numeric_summary.csv`
- `tables/historical_top_categories.csv`
- `tables/new_clients_top_categories.csv`
- `eda_summary.json`

### Graficas principales

- `historical_missingness_top20.png`
- `new_clients_missingness_top20.png`
- `historical_target_distribution.png`
- `top_models_raw.png`
- `temporal_churn_patterns.png`

### Graficas de soporte

- `missing_zero_overview.png`
- `numeric_distributions_grid.png`
- `categorical_distributions_grid.png`
- `numeric_bivariate_churn.png`
- `categorical_bivariate_churn.png`
- `correlation_heatmap_churn.png`
- `outlier_overview.png`
- `pvp_distribution_raw.png`
- `model_churn_overview.png`

## Ejecutar

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/pipeline/00_eda/run_eda.py
```
