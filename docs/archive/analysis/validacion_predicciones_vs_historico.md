# Validacion de Predicciones Nuevas Frente al Historico

## Objetivo

Validar si las predicciones generadas sobre los `10.000` clientes nuevos son coherentes con los patrones observados en el historico maduro, aun cuando todavia no exista etiqueta real de churn para esa cohorte.

Esta validacion no sustituye una evaluacion futura con labels reales. Lo que hace es comprobar si:

- el nivel agregado de riesgo predicho es razonable,
- el ranking respeta los drivers historicos de churn,
- el riesgo se concentra en el top de la base,
- y la estrategia comercial se apoya en segmentos con sentido economico.

## Importante: alcance de esta nota

Esta nota valida coherencia de ranking y de segmentacion.

La referencia final de campanas a defender en entrega no es esta nota, sino:

- [prediction_summary.json](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/05_prediccion_nuevos/prediction_summary.json)
- [strategy_summary.json](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/06_estrategia_comercial/strategy_summary.json)

## Graficas principales

- [aggregate_rate_comparison.png](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/05_prediccion_nuevos/validation_vs_history/aggregate_rate_comparison.png)
- [consistency_scatter_dimensions.png](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/05_prediccion_nuevos/validation_vs_history/consistency_scatter_dimensions.png)
- [bucket_alignment_price_margin.png](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/05_prediccion_nuevos/validation_vs_history/bucket_alignment_price_margin.png)
- [topk_expected_churn_capture.png](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/05_prediccion_nuevos/validation_vs_history/topk_expected_churn_capture.png)
- [segment_economics_validation.png](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/05_prediccion_nuevos/validation_vs_history/segment_economics_validation.png)
- [validation_summary.json](/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/05_prediccion_nuevos/validation_vs_history/validation_summary.json)

## Tabla 1. Resumen de validacion

| Comprobacion | Resultado | Lectura |
| --- | ---: | --- |
| Churn historico maduro | `14.03%` | Tasa base de referencia sobre cohortes maduras |
| Probabilidad media predicha en nuevos | `13.99%` | Muy alineada con el historico |
| Diferencia absoluta | `0.04 p.p.` | La calibracion agregada es buena |
| Share de clientes por encima de `0.205` | `31.94%` | Base inicial de riesgo antes del filtro economico |

## 1. Validacion agregada

La primera comprobacion es comparar la tasa historica de churn en la muestra madura con la probabilidad media predicha en nuevos clientes.

Interpretacion:

- la calibracion agregada es coherente,
- la media predicha no esta inflada como en versiones anteriores,
- y el scoring nuevo es util no solo para ranking, sino tambien como probabilidad interpretable.

## 2. Consistencia con los drivers historicos

Se contrasta si las categorias con mayor churn historico reciben tambien mayor probabilidad media predicha en la cohorte nueva.

## Tabla 2. Coherencia historico vs prediccion

| Dimension | Spearman historico vs prob. media | Lectura |
| --- | ---: | --- |
| `modelo` | `1.00` | Alineacion perfecta |
| `forma_pago` | `1.00` | Alineacion muy fuerte |
| `equipamiento` | `1.00` | Alineacion perfecta |
| `pvp_bucket` | `1.00` | Alineacion perfecta |
| `margen_bucket` | `1.00` | Alineacion perfecta |
| `tienda_desc` | `0.00` | Senal debil y no estable |

Esto significa que el orden del riesgo se conserva muy bien en las dimensiones estructurales del negocio: producto, forma de pago, precio y margen.

Conclusion metodologica:

- `modelo`, `equipamiento`, `PVP` y `margen` si sirven para defender el score
- `tienda_desc` sirve para reporting operativo, no como argumento central del modelo

## 3. Concentracion del riesgo en el top del ranking

Resultados:

- top `5%` de clientes: captura `13.0%` del churn esperado
- top `10%`: captura `24.5%`
- top `20%`: captura `45.0%`
- top `50%`: captura `85.9%`

Interpretacion:

- si el ranking fuese aleatorio, el top `10%` capturaria `10%`
- aqui captura `24.5%`
- por tanto, el modelo ordena riesgo de forma util y permite priorizacion comercial real

## 4. Coherencia economica de la segmentacion

Resumen de riesgo sobre nuevos clientes con threshold recomendado `0.205`:

- `CRITICO`: `969` clientes, probabilidad media `34.3%`
- `ALTO`: `2.029` clientes, probabilidad media `26.5%`
- `MEDIO_ALTO`: `196` clientes, probabilidad media `21.0%`
- `BAJO`: `6.806` clientes, probabilidad media `7.2%`

Resumen de estrategia final:

- campanas activas finales: `2.102`
- margen incremental esperado final: `4.530 EUR`
- valor total esperado final escenario base: `18.561 EUR`
- valor total esperado final escenario downside: `11.103 EUR`
- `BAJO`: `0` campanas activas

Interpretacion:

- el riesgo se concentra donde aparece la mayor parte del valor defendible
- la activacion final filtra despues por CLTV, costes y escenario downside
- la salida comercial es prudente: casi toda la accion se concentra en `CRITICO` y `ALTO`

## 5. Lectura correcta del forecast de CLTV

La estrategia economica ahora es mas conservadora que en versiones anteriores:

- el forecast de mantenimientos usa una expectativa suavizada, no una clase dura
- el metodo documentado es `shrunk_expected_value`
- el `MAE` esperado mejora a `1.091`

Esto reduce el riesgo de inflar valor futuro por errores discretos del modelo de mantenimientos.

## Conclusion

La validacion deja una conclusion clara:

- las predicciones sobre clientes nuevos son coherentes con la escala agregada del historico
- respetan muy bien los patrones historicos en las dimensiones que mas importan
- concentran el riesgo esperado en la parte alta del ranking
- y sostienen una segmentacion comercial prudente y rentable

El unico punto a tratar con cautela sigue siendo la deriva temporal observada en cohortes extremas como `2022`. Por eso estas predicciones se defienden bien para la poblacion madura principal, pero no como garantia de estabilidad total ante cambios fuertes de tasa base.
