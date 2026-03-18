# IA Churn 3

Proyecto de prediccion de churn en automocion, construido como pipeline reproducible de siete pasos:

1. `00_eda`
2. `01_preprocessing`
3. `02_feature_engineering`
4. `03_entrenamiento`
5. `04_evaluacion`
6. `05_prediccion_nuevos`
7. `06_estrategia_comercial`

## Estructura

- [pipeline](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/pipeline): codigo de los siete pasos del pipeline, con un modulo por etapa y su README.
- [pipeline/support](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/pipeline/support): scripts de soporte que generan anexos visibles en la entrega, pero no forman parte del flujo principal de `run_all.py`.
- [artifacts](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts): salidas generadas por cada paso, separadas del codigo fuente.
- [src](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/src): utilidades compartidas y modulo central de rutas del proyecto.
- [scripts](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/scripts): orquestacion del pipeline completo.
- [apps/streamlit](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/apps/streamlit): aplicacion de entrega para explorar resultados.
- [docs/business](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/docs/business): resumen ejecutivo y narrativa de negocio.
- [docs/presentation](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/docs/presentation): material de defensa o presentacion.
- [docs/reference](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/docs/reference): referencia metodologica activa consumida por la app.
- [docs/archive](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/docs/archive): material secundario, historico o de apoyo archivado.
- [data/raw](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/data/raw): datos de entrada originales.

## Ejecucion rapida

Instalar dependencias:

```bash
python3 -m pip install -r /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/requirements.txt
```

Ejecutar el pipeline completo:

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/scripts/run_all.py
```

Ejecutar desde un punto concreto:

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/scripts/run_all.py --from-step 03 --to-step 06
```

Ejecutar solo el analisis exploratorio inicial:

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/scripts/run_all.py --from-step 00 --to-step 00
```

Regenerar outputs desde cero:

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/scripts/run_all.py --clean
```

Abrir la app de entrega:

```bash
streamlit run /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/apps/streamlit/app.py
```

## Resultado actual

- Modelo campeon para ranking: `xgboost_ohe_balanced_tuned_regularized`
- Modelo operativo recomendado: `xgboost_ohe_balanced_tuned_conservative`
- Holdout del modelo operativo: `ROC-AUC = 0.7699`, `PR-AUC = 0.2949`, `Brier = 0.1077`
- Baseline naive de Brier en train: `0.1206`
- Gap medio absoluto de calibracion en holdout: `0.0112`
- Validacion `out-of-time` sobre `anio_venta = 2022`: `ROC-AUC = 0.8296`, `PR-AUC = 0.0261`
- Threshold operativo recomendado: `0.205`
- Threshold F1 de referencia: `0.19`
- Threshold intermedio de referencia: `0.40`
- Clientes nuevos por encima del threshold recomendado: `3.194`
- Campanas activas propuestas tras filtros de rentabilidad, CLTV y escenario conservador: `2.102`
- Margen incremental esperado en nuevos clientes: `4.530 EUR`
- Valor total esperado en escenario base: `18.561 EUR`
- Valor total esperado en escenario downside: `11.103 EUR`

## Nota sobre tuning

- El `focused tuning` de hiperparametros en [train_models.py](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/pipeline/03_entrenamiento/train_models.py) queda activado por defecto.
- Ese modo prueba variantes adicionales sobre las familias con mas potencial (`RandomForest`, `XGBoost` y `CatBoost`).
- La mejora relevante vino de combinar ese tuning con una seleccion de modelo guiada por valor esperado sobre probabilidades OOF calibradas y una penalizacion explicita por desalineacion temporal reciente.
- El resultado final es que `xgboost_ohe_balanced_tuned_conservative` pasa a produccion porque ofrece el mejor compromiso entre ranking, calibracion, negocio esperado y robustez operativa entre los candidatos top.

## Criterios metodologicos clave

- Validacion por grupos de `customer_id` para evitar fuga entre registros del mismo cliente.
- Exclusion explicita de leakage y de variables no disponibles en inferencia real.
- Entrenamiento restringido a cohortes maduras con `followup >= 606` dias para evitar censura temporal del target.
- Seleccion del threshold sobre predicciones OOF, no sobre holdout.
- La seleccion del modelo se hace sobre probabilidades OOF calibradas, no sobre scores crudos.
- La corrida actual recomienda `0.205` porque coincide con el optimo economico y con el guardrail de precision sobre OOF; ya no se fuerza un corte artificialmente alto.
- Referencias de comparacion en holdout:
  - `0.19` F1 de referencia: `precision = 27.8%`, `recall = 69.9%`, `valor esperado = 13.8k EUR`
  - `0.20` equilibrado: `precision = 28.3%`, `recall = 68.0%`, `valor esperado = 13.8k EUR`
  - `0.205` recomendado y economico: `precision = 28.7%`, `recall = 67.0%`, `valor esperado = 13.8k EUR`
  - `0.40` intermedio: `precision = 40.0%`, `recall = 0.8%`, `valor esperado = 0.27k EUR`
- Se evaluaron thresholds segmentados por grupo, pero no se activan porque no mejoran negocio de forma material frente al threshold global recomendado.
- La estrategia comercial final usa el threshold como puerta real de entrada: no activa clientes por debajo del corte recomendado.
- La activacion final exige margen positivo, elegibilidad por CLTV, ROI minimo sobre marketing y valor positivo incluso en un escenario conservador de uplift.
- La capa de CLTV usa un forecast conservador de mantenimientos por expectativa suavizada (`shrunk_expected_value`) para no inflar valor por una clasificacion discreta demasiado ruidosa.
- El uplift implementado no es causal: se usa solo como proxy operativo y se acompana de sensibilidad `downside/base/upside` para evitar una lectura excesivamente optimista del caso.

## Experimento de supervivencia

- Se documenta un benchmark separado con `XGBoost survival:aft` calibrado a probabilidad binaria.
- El benchmark es tecnicamente viable, pero no mejora el modelo principal:
  - holdout survival: `ROC-AUC = 0.6118`, `PR-AUC = 0.2489`
  - margen esperado en nuevos clientes: `9.732 EUR`
- La razon principal es de dato: el benchmark solo puede entrenarse sobre filas maduras con `days_last_service` observado, y esa submuestra pierde demasiada informacion frente al pipeline principal.
- Por eso queda documentado como experimento util, pero no como candidato recomendado para despliegue.

## Entregables clave

- [training_summary.json](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/03_entrenamiento/training_summary.json)
- [survival_aft_summary.json](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/03_entrenamiento/survival_aft_summary.json)
- [evaluation_summary.json](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/04_evaluacion/evaluation_summary.json)
- [prediction_summary.json](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/05_prediccion_nuevos/prediction_summary.json)
- [strategy_summary.json](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/06_estrategia_comercial/strategy_summary.json)
