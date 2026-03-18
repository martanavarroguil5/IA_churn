# 05 Prediccion Nuevos

Este modulo aplica el modelo ganador a los 10.000 nuevos clientes.

## Objetivo

- Calcular la probabilidad de churn para cada cliente nuevo.
- Asignar segmentos de riesgo operativos.
- Generar una base priorizada lista para accion comercial.

## Criterio

- Se reutiliza exactamente el modelo ganador y el contrato de features del `03`.
- El threshold principal es el recomendado en `04` (`0.205`) y responde a una politica operativa conservadora alineada con el optimo economico actual.
- El modulo admite thresholds segmentados si `04` los recomendase, aunque en el estado actual la politica sigue siendo global.
- La segmentacion de riesgo se apoya en:
  - el threshold operativo recomendado,
  - los deciles de probabilidad aprendidos en entrenamiento,
  - y una referencia secundaria al threshold `F1` (`0.19`).
- Regla operativa:
  - `BAJO`: por debajo del threshold operativo
  - `CRITICO`: por encima del threshold y en el decil `D1`
  - `ALTO`: por encima del threshold y en `D2-D3`
  - `MEDIO_ALTO`: por encima del threshold y en `D4-D5`
  - `VIGILANCIA`: por encima del threshold y fuera de esos deciles

## Resultado actual

- Probabilidad media predicha en nuevos clientes: `13.99%`
- Churners esperados en agregado, por suma de probabilidades: `1.399`
- Clientes por encima del threshold recomendado: `3.194`
- Segmentacion observada:
  - `CRITICO`: `969`
  - `ALTO`: `2.029`
  - `MEDIO_ALTO`: `196`
  - `BAJO`: `6.806`

## Nota metodologica

- El scoring usa el modelo base recomendado; el tuning focalizado no se adopto porque no mejoro el pipeline final.
- La segmentacion esta pensada para operativa comercial, no como clasificacion definitiva: ordena riesgo y prioriza accion.
- El output incluye el threshold aplicado por cliente para soportar futuras politicas segmentadas sin rehacer el paso de scoring.
- La lectura de metricas y threshold queda archivada en [docs/archive/reference/faq_metricas_y_threshold.md](/Users/jorgesrab/Desktop/Marta/IA/IA_churn%203/docs/archive/reference/faq_metricas_y_threshold.md).
- La validacion indirecta de estas predicciones frente al historico queda archivada en [docs/archive/analysis/validacion_predicciones_vs_historico.md](/Users/jorgesrab/Desktop/Marta/IA/IA_churn%203/docs/archive/analysis/validacion_predicciones_vs_historico.md).
- La documentacion especifica del forecast de revisiones futuras queda en [docs/reference/forecast_revisiones_futuras.md](/Users/jorgesrab/Desktop/Marta/IA/IA_churn%203/docs/reference/forecast_revisiones_futuras.md).

## Salidas

### Artefactos principales

- `tables/predicciones_nuevos.csv`
- `tables/clientes_prioridad.csv`
- `tables/segment_summary.csv`
- `prediction_summary.json`
- `probability_distribution_new_clients.png`
- `cltv_vs_risk_segment.png`
- `validation_vs_history/validation_summary.json`
- `validation_vs_history/tables/topk_capture_summary.csv`
- `validation_vs_history/aggregate_rate_comparison.png`

### Artefactos de soporte

- `tables/tienda_risk_summary.csv`
- `tables/modelo_risk_summary.csv`
- `segment_distribution_new_clients.png`
- `top_tiendas_riesgo.png`
- `risk_profile_new_clients.png`
- `status_social_risk_distribution.png`
- `en_garantia_risk_distribution.png`
- `validation_vs_history/tables/*.csv`
- `validation_vs_history/*.png`

## Ejecutar

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/pipeline/05_prediccion_nuevos/score_new_clients.py
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/pipeline/support/validate_predictions_vs_history.py
```
