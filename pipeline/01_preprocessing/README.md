# 01 Preprocessing

Este modulo deja el dato listo para `02_feature_engineering` sin mezclar limpieza con modelado.

## Que hace

- Homologa el esquema entre historico y nuevos clientes.
- Convierte fechas y tipos de dato a un formato consistente.
- Separa `0` real de `sin dato` en variables donde el cero es implausible.
- Genera banderas de calidad y variables temporales base.
- Elimina redundancias de esquema y anade costes por `modelo`.
- Documenta columnas, riesgos de leakage y hallazgos de calidad.

## Decisiones clave

- `days_last_service` se conserva para analisis de negocio, pero debe quedarse fuera del modelo base porque esta demasiado cerca de la definicion de `churn_400`.
- Se crean `followup_days` y `target_mature_400_flag` para identificar cohortes con seguimiento suficiente y evitar negativos artificiales por censura temporal.
- `Fue_Lead` se elimina tras verificar que es equivalente a `origen == "Internet"`.
- `Lead_compra_1` se elimina porque en nuevos clientes duplica `Lead_compra`.
- `QUEJA`, `GENERO` y `STATUS_SOCIAL` se normalizan con categorias explicitas de desconocido y banderas de presencia.
- `COSTE_VENTA_NO_IMPUESTOS`, `RENTA_MEDIA_ESTIMADA` y `ENCUESTA_CLIENTE_ZONA_TALLER` tratan el valor `0` como ausente y lo dejan trazado con flags.
- `revisiones == 0` implica que los kilometrajes de taller no estan informados; se pasan a `NaN` y se marca `sin_revisiones_flag`.

## Ejecutar

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/pipeline/01_preprocessing/preprocess.py
```

## Salidas

- `/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/01_preprocessing/tables/historico_preprocesado.csv`
- `/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/01_preprocessing/tables/nuevos_clientes_preprocesado.csv`
- `/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/01_preprocessing/tables/diccionario_columnas.csv`
- `/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/01_preprocessing/preprocessing_report.json`
