# Validacion Final Del Modelo

## Veredicto

El modelo principal `xgboost_ohe_balanced_tuned_conservative` es defendible para esta practica como modelo de probabilidad y priorizacion comercial sobre la poblacion madura principal.

La conclusion se apoya en cuatro bloques:

1. Discrimina bien en holdout agrupado.
2. Esta bien calibrado en holdout.
3. La estrategia economica asociada es positiva en holdout y en nuevos clientes.
4. Las predicciones nuevas son coherentes con el historico por dimensiones clave.

Ademas, la seleccion del modelo ya no se apoya en scores brutos: el pipeline compara candidatos sobre probabilidades OOF calibradas y penaliza la desalineacion temporal reciente por cohorte.

No debe venderse como modelo temporalmente robusto sin reservas porque la cohorte 2022 muestra deriva fuerte de tasa base.

## Metricas Principales

- Holdout ROC-AUC: `0.7699`
- Holdout PR-AUC: `0.2949`
- Holdout Brier score: `0.1077`
- Baseline Brier naive: `0.1206`
- Probabilidad media predicha holdout: `0.1414`
- Churn observado holdout: `0.1405`
- Threshold recomendado: `0.205`

## Intervalos Bootstrap 95%

- ROC-AUC: `0.7568` a `0.7831`
- PR-AUC: `0.2737` a `0.3208`
- Brier: `0.1031` a `0.1124`
- Precision @ threshold: `0.2695` a `0.3065`
- Recall @ threshold: `0.6404` a `0.6994`
- F1 @ threshold: `0.3819` a `0.4238`

Lectura:

- Las bandas son relativamente estrechas.
- El modelo no depende de una unica muestra afortunada del holdout.
- La calibracion media se mantiene estable dentro del bootstrap.

## Calibracion

La calibracion post-hoc corrige una sobreestimacion muy fuerte del score bruto.

- Brier bruto: `0.2367`
- Brier calibrado: `0.1077`
- Gap medio absoluto de calibracion: `0.0112`

En los deciles de calibracion, las probabilidades predichas y las tasas observadas quedan proximas. Esto permite usar el score como probabilidad defendible, no solo como ranking.

## Potencia De Ranking

- Decil superior de riesgo: churn observado `32.4%`
- Tasa base holdout: `14.0%`
- Lift top decil: `2.31x`
- Top 20% del ranking: captura `44.8%` del churn del holdout

Esto confirma que el modelo concentra bien el riesgo y sirve para priorizacion operativa.

## Threshold Y Negocio

Con el threshold recomendado `0.205` en holdout:

- Precision: `0.2868`
- Recall: `0.6699`
- F1: `0.4016`
- Clientes con campaña activa: `1583`
- Margen incremental esperado: `3399.26 EUR`
- Valor total esperado: `13755.90 EUR`
- ROI marketing: `0.709`
- ROI total spend: `0.584`

En nuevos clientes:

- Probabilidad media predicha: `0.1399`
- Clientes por encima del threshold: `3194`
- Clientes con campaña activa final: `2102`
- Margen incremental esperado: `4530.27 EUR`
- Valor total esperado: `18561.16 EUR`
- ROI total spend: `0.591`

## Coherencia En Nuevos Clientes

La validacion contra historico es fuerte en dimensiones estructurales:

- `modelo`: Spearman `1.0`
- `equipamiento`: Spearman `1.0`
- `pvp_bucket`: Spearman `1.0`
- `margen_bucket`: Spearman `1.0`

Por tienda la correlacion ordinal es baja, pero el gap absoluto medio por tienda es solo `0.0056`, asi que no parece un fallo grave del score sino una ordenacion muy plana entre tiendas.

## Capa Economica

La estimacion de CLTV futuro se ha vuelto mas conservadora al usar una expectativa suavizada del numero de mantenimientos, en lugar de una clase dura.

- Metodo de forecast: `shrunk_expected_value`
- MAE discreto de revisiones: `1.121`
- MAE esperado suavizado: `1.091`
- Share predicho de clientes con `>= 5` mantenimientos: `0.02%`

Esto reduce el riesgo de inflar CLTV por outliers del modelo de mantenimientos y hace mas creible la estrategia comercial final.

## Riesgos Reales

### Deriva temporal

La cohorte `2022` del holdout por año tiene:

- churn observado `1.1%`
- probabilidad media predicha `13.4%`

Eso rompe la calibracion temporal. La interpretacion correcta es:

- el modelo esta bien validado sobre la distribucion madura principal;
- no esta demostrado que mantenga calibracion bajo una caida extrema de la tasa base.

### Validacion economica

La rentabilidad se basa en supuestos de uplift y CLTV modelado, no en un experimento causal real. Es una simulacion defendible, no una prueba observacional definitiva.

## Conclusión

Se puede defender con confianza que el modelo:

- es bueno para ranking;
- esta bien calibrado en el holdout principal;
- mejora al baseline probabilistico;
- y produce una estrategia comercial rentable bajo los supuestos del caso.

La afirmacion que no conviene hacer es que el modelo sea robusto sin reservas ante deriva temporal fuerte. Para eso haria falta recalibracion por cohorte o monitorizacion en produccion.
