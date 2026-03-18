# 02 Feature Engineering

Este modulo convierte la salida del `01_preprocessing` en un set de variables listo para modelado.

## Criterio

Se priorizan features `production-safe`:

- Disponibles tanto en historico como en `nuevos_clientes`.
- Estables entre entrenamiento e inferencia.
- Sin leakage directo ni indirecto respecto al target.
- Con sentido de negocio para churn en automocion.

## Decisiones clave

- Se excluyen variables de taller y temporalidad relativa: `days_last_service`, `revisiones`, `km_*`, `antiguedad_*`, `dias_hasta_fin_garantia`, `garantia_vencida_flag`, `en_garantia`.
- Tambien se excluyen `followup_days` y `target_mature_400_flag` del modelo para evitar introducir informacion del proceso de etiquetado en inferencia.
- Se excluyen identificadores y columnas tecnicas: `registro_id`, `customer_id`, `id_producto`, `fecha_base`, `dataset`.
- Se excluyen columnas redundantes o constantes: `transmision`, `prov_desc`, `zona`, `coste_transporte`, `margen_distribuidor_pct`, `costes_modelo_missing_flag`.
- Se crean variables de negocio estables: ratios de margen, descuento implicito, esfuerzo economico (`pvp/renta`), intensidad de bundle postventa, combinaciones de modelo/equipamiento/origen/pago y segmentos interpretables.
- Las categorias raras se agrupan usando solo la distribucion del historico.

## Ejecutar

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/pipeline/02_feature_engineering/feature_engineering.py
```

## Salidas

- `/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/02_feature_engineering/tables/historico_features.csv`
- `/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/02_feature_engineering/tables/nuevos_clientes_features.csv`
- `/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/02_feature_engineering/tables/feature_governance.csv`
- `/Users/jorgesrab/Desktop/Marta/IA/IA_churn 3/artifacts/02_feature_engineering/feature_manifest.json`
