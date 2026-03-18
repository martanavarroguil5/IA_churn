# 03 Entrenamiento

Este modulo entrena y compara modelos candidatos usando una validacion coherente con la estructura del dato.

## Principios

- El split se hace por `customer_id` para evitar fuga entre registros del mismo cliente.
- Se reserva un `holdout` por grupos antes de la validacion cruzada.
- Se calcula ademas una validacion `out-of-time` sobre la ultima cohorte madura para medir robustez temporal.
- La seleccion del mejor modelo usa `average_precision` como metrica principal por el desbalance de churn.
- Se entrena solo sobre cohortes maduras (`followup >= 606` dias) para evitar censura temporal del target.
- Se comparan candidatos lineales, ensembles de arboles, `XGBoost`, `CatBoost` y un ensemble segmentado por `modelo_grupo`.

## Resultado actual

- El `ranking champion` actual es `xgboost_ohe_balanced_tuned_regularized`.
- El modelo operativo recomendado es `xgboost_ohe_balanced_tuned_conservative`.
- En holdout obtiene `ROC-AUC = 0.7699`, `PR-AUC = 0.2949`, `log_loss = 0.3438` y `brier = 0.1077`.
- En la validacion `out-of-time` sobre `anio_venta = 2022` obtiene `ROC-AUC = 0.8296` y `PR-AUC = 0.0261`.
- La probabilidad media predicha en holdout queda suficientemente cerca de la tasa real de churn, lo que permite usar el modelo para umbrales y estrategia comercial.
- `XGBoost` mejora tanto ranking como robustez temporal, y la variante conservadora se promociona a produccion por ofrecer el mejor equilibrio entre discriminacion, calibracion y negocio esperado.

## Tuning focalizado

- El script incluye un modo activado por defecto y desactivable con `CHURN_ENABLE_FOCUSED_TUNING=0`.
- Ese modo anade variantes adicionales solo sobre las familias con mas potencial:
  - `RandomForest` calibrado con configuraciones alternativas,
  - `XGBoost` mas regularizado o mas conservador,
  - `CatBoost` con variantes mas profundas o mas penalizadas.
- En la corrida actual si aporta valor: el `ranking champion` y el modelo operativo proceden de ese bloque focalizado.
- Por eso se mantiene activo en el flujo base actual, aunque siga siendo un bloque acotado a las familias con mas potencial.

## Benchmark de supervivencia

- Se documenta un experimento separado con `XGBoost survival:aft`.
- Implementa `XGBoost survival:aft` con calibracion isotonic a probabilidad de `churn_400`.
- El experimento usa solo cohortes maduras con `days_last_service` observado, porque la formulacion de supervivencia necesita una senal temporal observada para construir los limites de censura.
- Resultado:
  - holdout survival: `ROC-AUC = 0.6118`, `PR-AUC = 0.2489`
  - margen esperado en nuevos clientes: `9.732 EUR`
- Con estos datos no compensa adoptarlo frente al pipeline principal, que sigue siendo claramente superior en discriminacion y negocio.

## Como leer los ceros

- En `cv_model_comparison.csv`, el mejor modelo muestra `precision/recall/f1 = 0` a umbral `0.5`.
- Esto no significa que el modelo falle; significa que, incluso en la cohorte madura con una tasa base de churn cercana al `14%`, el score esta calibrado para priorizacion y no para un corte arbitrario en `0.5`.
- El modelo esta ordenando bien el riesgo, pero el umbral correcto no puede ser `0.5` en este problema.
- La seleccion del umbral optimo se hara en `04_evaluacion`.

## Implicacion practica

- El modelo actual sirve para rankear y segmentar clientes por riesgo.
- Antes de clasificar clientes como `churn / no churn`, hay que fijar un umbral de negocio con criterio economico y operativo.
- La validacion temporal deja claro que una buena ROC en cohortes recientes no implica buena precision operativa cuando el churn base cae mucho.

## Salidas

- `tables/cv_results_by_fold.csv`: metricas por fold y modelo.
- `tables/cv_model_comparison.csv`: resumen comparativo para elegir modelo.
- `tables/holdout_predictions.csv`: probabilidades del mejor modelo sobre holdout.
- `tables/oot_holdout_predictions.csv`: scoring sobre la cohorte `out-of-time`.
- `precision_at_k_cv.png` y `tables/precision_at_k_cv.csv`: lectura de ranking util para negocio.
- `training_summary.json`: resumen ejecutivo del entrenamiento.
- `survival_aft_summary.json`: benchmark experimental de supervivencia.
- `training_artifacts.joblib`: metadatos para evaluacion y scoring posterior.
- `best_model.joblib`: modelo ganador serializado.

Artefactos complementarios del mismo bloque:

- `top_model_cv_curves/*.png`: diagnosticos de las familias finalistas.
- `model_explainability/*.png` y `model_explainability/tables/*.csv`: explicabilidad agrupada y drivers direccionales del modelo operativo.

Scripts auxiliares fuera del flujo principal:

- [pipeline/support/explain_random_forest_model.py](/Users/jorgesrab/Desktop/Marta/IA/IA_churn%203/pipeline/support/explain_random_forest_model.py): genera explicabilidad visible en la app.

## Ejecutar

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/pipeline/03_entrenamiento/train_models.py
```
