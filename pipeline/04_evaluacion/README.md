# 04 Evaluacion

Este modulo traduce el entrenamiento a decisiones operativas.

## Objetivo

- Confirmar que el modelo ganador generaliza en holdout.
- Medir calibracion, lift y capacidad de priorizacion.
- Seleccionar un umbral operativo sin contaminar el holdout.

## Criterio

- La evaluacion se hace sobre una cohorte madura del target (`followup >= 606` dias) para evitar negativos artificiales.
- El umbral recomendado se fija sobre predicciones `OOF` del entrenamiento.
- El holdout se usa solo para validacion final del modelo y del threshold.
- Se revisa tambien la robustez temporal usando la validacion `out-of-time` calculada en entrenamiento.
- La recomendacion principal ya no se fija por `F1`, sino por un compromiso operativo entre negocio y calidad de activacion, usando:
  - probabilidad de churn,
  - coste de mantenimiento `C(n)`,
  - coste de marketing del `1%`,
  - fee de marca del `7%`,
  - y restriccion de margen minimo del `30%`.
- Se mantienen dos referencias secundarias:
  - `reference_f1`: umbral que maximiza `F1` en OOF. En el estado actual coincide con `0.19`.
  - `economic_reference`: umbral que maximiza margen esperado puro. En la corrida actual coincide con `0.205`.
  - `precision_guardrail`: politica operativa conservadora. En la corrida actual tambien fija `0.205`.
- Se exploran thresholds segmentados por `modelo_grupo` y `margen_neto_segmento`, pero solo se recomendan si mejoran negocio de forma material.

## Resultado actual

- El modelo mantiene en holdout `ROC-AUC ~ 0.765`, `PR-AUC ~ 0.292`.
- La calibracion es razonable: la probabilidad media predicha (`14.14%`) queda muy cerca del churn observado (`14.05%`).
- El umbral recomendado actual es `0.205`.
- Con ese umbral, en holdout se marca aproximadamente el `32.8%` de los clientes, con `precision = 28.7%`, `recall = 67.0%` y `F1 = 40.2%`.
- La referencia economica pura coincide con `0.205`, mientras que la referencia `F1` queda en `0.19` y amplia algo la base a costa de precision.
- El decil superior de riesgo multiplica el churn medio por unas `2.31x`.
- La validacion `out-of-time` sobre `2022` deja `ROC-AUC = 0.8296` y `PR-AUC = 0.0261`, lo que confirma que la caida de la tasa base en cohortes recientes cambia mucho la utilidad comercial del score.
- Los thresholds segmentados probados no mejoran de forma material el margen esperado frente al threshold global, asi que la recomendacion principal se mantiene simple.

## Nota sobre tuning

- Se probo un tuning focalizado de hiperparametros sobre `XGBoost`, `RandomForest` calibrado y `CatBoost`.
- La mejora en validacion cruzada y holdout si se consolido en la corrida actual del `XGBoost` conservador.
- Por ello la recomendacion principal sigue apoyandose en el flujo base, que ofrece mejor equilibrio entre rendimiento, estabilidad y coste computacional.

## Lectura de negocio

- El modelo es util para priorizar, aunque no para usar un umbral universal de `0.5`.
- La accion comercial puede concentrarse primero en el decil superior o en los clientes por encima de `0.205`, segun capacidad operativa.
- Los coeficientes del modelo logistico ayudan a interpretar drivers, pero las categorias raras o muy locales deben leerse con cautela.
- El volumen de falsos positivos sigue siendo relevante, pero ya se ha reducido frente a la referencia F1. La recomendacion de `0.205` busca una base mas limpia sin deteriorar de forma material el valor economico.
- La justificacion formal de este punto queda resumida en [docs/defensa_threshold_falsos_positivos.md](/Users/jorgesrab/Desktop/Marta/IA/IA_churn%203/docs/reference/defensa_threshold_falsos_positivos.md).
- Las definiciones rapidas de `threshold`, `precision`, `recall`, `F1` y `ROC-AUC` quedan archivadas en [docs/archive/reference/faq_metricas_y_threshold.md](/Users/jorgesrab/Desktop/Marta/IA/IA_churn%203/docs/archive/reference/faq_metricas_y_threshold.md).

## Salidas

- `evaluation_summary.json`
- `tables/threshold_analysis_oof.csv`
- `tables/threshold_validation_holdout.csv`
- `tables/calibration_table_holdout.csv`
- `tables/decile_analysis_holdout.csv`
- `tables/cohort_diagnostics_holdout.csv`
- `roc_pr_curves_holdout.png`
- `threshold_tradeoff_oof.png`
- `calibration_curve_holdout.png`
- `lift_gains_holdout.png`
- `confusion_matrix_recommended_threshold.png`
- `tables/logistic_coefficients.csv` y `top_logistic_coefficients.png` si el mejor modelo es logistico

## Ejecutar

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/pipeline/04_evaluacion/evaluate_model.py
```
