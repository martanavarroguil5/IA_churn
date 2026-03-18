# Resumen Ejecutivo

## Objetivo

Construir una solucion de churn para nuevos clientes de automocion que permita:

- estimar riesgo de fuga,
- priorizar a quien actuar,
- y traducir el scoring en una decision comercial defendible.

## Lo que aguanta del trabajo

- El pipeline esta bien planteado metodologicamente: sin leakage, con validacion por `customer_id`, entrenamiento limitado a cohortes maduras con `followup >= 606` dias y threshold decidido sobre OOF.
- El modelo operativo recomendado es `xgboost_ohe_balanced_tuned_conservative`.
- En holdout mantiene:
  - `ROC-AUC = 0.7699`
  - `PR-AUC = 0.2949`
  - `Brier = 0.1077`
  - baseline naive de Brier `= 0.1206`
- La calibracion es buena:
  - probabilidad media predicha `14.14%`
  - churn observado `14.05%`
  - gap medio absoluto `= 0.0112`
- En validacion `out-of-time` sobre `2022` mantiene buen ranking, pero muestra deriva fuerte de tasa base:
  - `ROC-AUC = 0.8296`
  - `PR-AUC = 0.0261`
  - churn real `= 0.6%`
  - probabilidad media calibrada `= 16.0%`

## Decision de threshold

La decision importante ya no es “subir el threshold para limpiar la base”, sino usar un corte coherente con un modelo ya calibrado.

Opciones comparadas en holdout:

- `0.19` referencia F1:
  - `precision = 27.8%`
  - `recall = 69.9%`
  - `valor total esperado = 13.8k EUR`
- `0.20` equilibrado:
  - `precision = 28.3%`
  - `recall = 68.0%`
  - `valor total esperado = 13.8k EUR`
- `0.205` recomendado y economico:
  - `precision = 28.7%`
  - `recall = 67.0%`
  - `valor total esperado = 13.8k EUR`
- `0.40` intermedio duro:
  - `precision = 40.0%`
  - `recall = 0.8%`
  - `valor total esperado = 0.27k EUR`

La eleccion de `0.205` es la mas defendible porque valor y precision apuntan al mismo rango. Ya no hace falta sacrificar casi todo el recall ni el negocio con un threshold artificialmente alto.

## Resultado de scoring y negocio

Sobre `10.000` nuevos clientes:

- probabilidad media estimada: `14.0%`
- clientes por encima del threshold recomendado: `3.194`
- campañas activas finales: `2.102`
- margen incremental esperado escenario base: `4.530 EUR`
- valor total esperado escenario base: `18.561 EUR`
- valor total esperado escenario downside: `11.103 EUR`
- ROI sobre gasto total controlable: `0.591`

Composicion de la base activa:

- `CRITICO`: `953` campañas
- `ALTO`: `1.147`
- `MEDIO_ALTO`: `2`
- `BAJO`: `0`

## Lectura correcta

- El modelo esta bien para ranking y para probabilidad en el holdout principal.
- La estrategia comercial es positiva y mas prudente que antes.
- La capa economica ya no depende tanto de CLTV inflado: el forecast de mantenimientos se ha hecho mas conservador con una expectativa suavizada.
- El principal riesgo sigue siendo la deriva temporal de `2022`.

## Recomendacion ejecutiva

La recomendacion profesional es:

> Aprobar un piloto serio con threshold operativo `0.205`, usando la politica actual de rentabilidad y monitorizando recalibracion por cohorte si la tasa base cambia de forma material.

## Siguiente fase recomendada

- Ejecutar un piloto A/B con `CRITICO` y `ALTO`.
- Medir respuesta observada por campaña, no solo churn evitado modelizado.
- Reestimar uplift y ROI con datos reales de contacto.
- Monitorizar deriva temporal y recalibrar si aparece una cohorte con caida brusca de tasa base como `2022`.
