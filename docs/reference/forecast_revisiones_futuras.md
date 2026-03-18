# Forecast de Revisiones Futuras

## Objetivo

Estimar cuantas revisiones futuras puede llegar a realizar un cliente nuevo para alimentar:

- la tabla de scoring de clientes prioritarios,
- el CLTV comercial,
- y la estrategia de campanas.

La salida no pretende ser una verdad exacta por cliente. Pretende ser una estimacion operativa defendible.

## Como se calcula hoy

El forecast actual vive en [maintenance_forecast.py](/Users/jorgesrab/Desktop/Marta/IA/IA_churn%203/src/common/maintenance_forecast.py).

La logica tiene dos partes aprendidas y una parte de reglas:

### Parte aprendida

Se entrena sobre `6.769` clientes historicos maduros con al menos `1.825` dias de seguimiento.

El modelo es de dos etapas:

- `1.` un clasificador estima la probabilidad de que exista al menos una revision futura,
- `2.` un regresor estima cuantas revisiones habria si el cliente llega a pasar por taller.

La expectativa base sale de:

`expected_revisions = p(any revision) * expected_positive_revisions`

### Parte de reglas de negocio

Despues de la prediccion base se aplican ajustes para forzar coherencia comercial:

- tope por churn alto
- penalizacion por inminencia de churn
- uplift para churn bajo
- conversion a revisiones probables con umbrales por churn
- techo final de `5` revisiones probables

Por tanto, la salida final es un hibrido:

- `si` esta calculada por un modelo real,
- `no` es una prediccion puramente estadistica,
- `si` esta postprocesada con reglas de negocio para hacerla interpretable.

## Por que se hizo asi

Con un modelo puro, sin restricciones, aparecian casos poco defendibles para negocio:

- clientes `CRITICO` con `4` revisiones futuras,
- distribuciones demasiado infladas en perfiles de alto churn,
- y asignaciones poco coherentes con la narrativa comercial.

Despues, al endurecer mucho el churn, aparecio el problema contrario:

- `CRITICO` se volvia demasiado bajo,
- `BAJO` quedaba por debajo de `MEDIO_ALTO`,
- y desaparecia la cola alta de revisiones.

La version actual intenta equilibrar las dos cosas:

- proteger la coherencia en churn alto,
- pero permitir cola alta en churn bajo.

## Validacion actual

Resumen del artefacto [prediction_summary.json](/Users/jorgesrab/Desktop/Marta/IA/IA_churn%203/artifacts/05_prediccion_nuevos/prediction_summary.json):

- filas de entrenamiento maduras: `6.769`
- exactitud discreta: `42.04%`
- `MAE` de revisiones probables: `0.994`
- acierto dentro de `+-1` revision: `71.24%`
- media predicha: `1.90`
- share de `0`: `25.55%`
- share de `3+`: `24.18%`
- share de `5`: `6.47%`

Lectura honesta:

- el modelo es util para ranking y para perfilado comercial,
- no es especialmente fino como predictor exacto de conteos,
- y la forma final de la distribucion esta condicionada por reglas manuales.

## Pregunta clave: por que hay tantos coches con `5` revisiones

Primero, precision importante:

- en la salida actual ya no hay clientes con mas de `5` revisiones probables,
- lo que hay es muchos clientes con exactamente `5`,
- porque la salida final esta capada en `5`.

### Que pasa en el historico maduro

En el historico maduro real, la distribucion de revisiones observadas es:

- `0`: `1.807`
- `1`: `625`
- `2`: `1.515`
- `3`: `1.216`
- `4`: `1.150`
- `5`: `346`
- `6`: `81`
- `7`: `19`
- `8`: `10`

Esto implica:

- share historico real de `5+`: `6.74%`
- share historico real de `6+`: `1.62%`

O sea, si, en historicos si existen coches con `5`, `6`, `7` y `8` revisiones. No es un invento del todo.

### Que pasa en la prediccion actual

En la salida actual de nuevos clientes:

- clientes con `5`: `647`
- share predicho de `5`: `6.47%`
- todos los `5` estan concentrados en `BAJO`

Comparado contra historico:

- historico `5+`: `6.74%`
- prediccion actual `5`: `6.47%`

Conclusion:

- la existencia de `5+` si esta soportada por el historico,
- y la frecuencia actual ya esta muy alineada con el historico maduro.

En otras palabras:

- sigue existiendo una pequena concentracion artificial en `5` por el cap final,
- pero ya no aparece una inflacion fuerte de esa cola respecto al historico.

## Interpretacion recomendada

La forma correcta de defender este forecast es:

- como una estimacion comercial de potencial postventa,
- no como una prediccion exacta del numero real que hara cada cliente,
- y con cautela especial en la cola alta (`5`), porque sigue siendo una discretizacion operativa.

## Recomendacion tecnica si se quiere una version menos forzada

Si se quiere una salida mas legitima estadisticamente, el siguiente paso no deberia ser seguir afinando reglas manuales. Deberia ser cambiar la familia del modelo:

- modelo ordinal para clases `0,1,2,3,4,5+`
- o modelo de conteo con exceso de ceros
- o modelo con restricciones monotonicas respecto a churn

Eso permitiria aprender mejor la forma de la distribucion y reducir el postproceso.
