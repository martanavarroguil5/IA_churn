# Defensa Del Threshold y Los Falsos Positivos

## Pregunta

Por que aceptamos seguir teniendo falsos positivos si el threshold recomendado es `0.205` y no mucho mas alto.

## Respuesta corta

Porque ahora el modelo ya esta calibrado y el objetivo no es “apretar” el threshold a cualquier coste. El objetivo es usar un corte que siga siendo rentable, mantenga recall util y se apoye en probabilidades fiables.

## Aplicado al modelo actual

Con `threshold = 0.205` en holdout:

- `precision = 28.7%`
- `recall = 67.0%`
- `FP = 1.696`
- `TP = 682`
- `F1 = 40.2%`

En la capa economica de holdout, ese mismo threshold deja:

- `1.583` clientes activos
- `3.399 EUR` de margen incremental esperado
- `13.756 EUR` de valor total esperado

La lectura correcta es esta:

> No estamos buscando el threshold mas duro. Estamos buscando el threshold que mejor combina negocio, probabilidades fiables y una base activable razonable.

## Que alternativas se descartaron

Comparativa en holdout:

- con `0.19`, el modelo gana algo de recall (`69.9%`), pero empeora precision (`27.8%`) sin mejorar valor final frente a `0.205`
- con `0.20`, el resultado es muy parecido, pero `0.205` sigue siendo ligeramente mas conservador y mas preciso
- con `0.40`, la precision sube a `40%`, pero el recall se desploma a `0.8%` y el valor esperado practicamente desaparece

## Matiz importante

La decision actual ya no se parece a la anterior del `0.65`.

Ahora:

- el corte se decide sobre probabilidades calibradas,
- el valor esperado y la precision apuntan al mismo rango,
- y la activacion final filtra despues por CLTV, ROI y escenario downside.

Eso significa que parte de los falsos positivos se absorben en la propia capa economica. No todos los clientes que superan el threshold acaban en campana.

## Frase de defensa

> Elegimos `0.205` porque, una vez calibradas las probabilidades, es el punto que mejor equilibra precision, recall y rentabilidad. Subir mucho el threshold limpia la base, pero destruye casi todo el valor y deja de ser una politica comercial razonable.
