# FAQ Metricas y Threshold

## Threshold

El threshold es el corte a partir del cual una probabilidad de churn pasa a evaluacion comercial.

- si `probabilidad >= threshold` -> el cliente entra en la politica de activacion
- si `probabilidad < threshold` -> el cliente queda fuera de campana activa

Ejemplo:

- con `threshold = 0.205`, un cliente con `0.24` entra en evaluacion
- con `threshold = 0.205`, un cliente con `0.17` queda fuera

## Metricas actuales del modelo

En holdout, el modelo operativo actual da:

- `ROC-AUC = 0.7699`
- `PR-AUC = 0.2949`
- `Brier = 0.1077`
- baseline naive de Brier: `0.1206`
- gap medio absoluto de calibracion: `0.0112`

Interpretacion:

- `ROC-AUC`: calidad del ranking
- `PR-AUC`: rendimiento sobre la clase minoritaria
- `Brier`: calidad de las probabilidades
- si el `Brier` baja frente al baseline, las probabilidades aportan valor real

## Metricas operativas con el threshold recomendado

Con `threshold = 0.205`, en holdout:

- `precision = 28.7%`
- `recall = 67.0%`
- `F1 = 40.2%`
- `specificity = 72.8%`
- `TP = 682`
- `FP = 1.696`
- `FN = 336`
- `TN = 4.533`

## Que otras opciones habia

Comparativa en holdout:

- `threshold = 0.19` referencia F1
  - `precision = 27.8%`
  - `recall = 69.9%`
  - `valor esperado = 13.8k EUR`
- `threshold = 0.20` equilibrado
  - `precision = 28.3%`
  - `recall = 68.0%`
  - `valor esperado = 13.8k EUR`
- `threshold = 0.205` recomendado y economico
  - `precision = 28.7%`
  - `recall = 67.0%`
  - `valor esperado = 13.8k EUR`
- `threshold = 0.40` intermedio duro
  - `precision = 40.0%`
  - `recall = 0.8%`
  - `valor esperado = 0.27k EUR`

## Por que se recomienda `0.205`

`0.205` se recomienda porque:

- coincide con el mejor valor esperado en OOF,
- cumple el guardrail de precision sobre la tasa base,
- mantiene recall util,
- y no obliga a forzar un corte artificialmente alto que destruya negocio.

La lectura correcta no es que `0.205` sea un numero magico. La lectura correcta es que, con las probabilidades ya calibradas, ese corte da el mejor equilibrio real entre ranking, precision y rentabilidad.

## Que cambió respecto a la version anterior

Antes habia una politica mucho mas dura con threshold alto. Ahora:

- las probabilidades estan calibradas,
- el threshold se decide con el modelo ya calibrado,
- y la politica comercial usa ese corte como puerta real de entrada.

Por eso ya no hace falta defender un `0.65` artificial para “limpiar” la base.

## Conclusion operativa

Si negocio quisiera mas cobertura, se podria bajar ligeramente hacia `0.20` o `0.19`.

Si negocio quisiera mas precision extrema, se puede subir, pero a costa de perder casi todo el valor. Con la calibracion actual, `0.205` es la recomendacion mas defendible.
