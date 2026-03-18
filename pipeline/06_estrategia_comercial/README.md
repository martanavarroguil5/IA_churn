# 06 Estrategia Comercial

Este modulo convierte el scoring en una estrategia economica accionable.

## Objetivo

- Priorizar clientes para actuacion comercial.
- Definir campañas coherentes con el nivel de riesgo.
- Incorporar CLTV para decidir objetivo, intensidad y tipo de oferta.
- Verificar que las acciones cumplen restricciones de margen.
- Introducir una lectura conservadora del uplift para no sobreestimar negocio.

## Cambios clave

- El threshold deja de ser solo una señal: ahora es una puerta real de entrada.
- `BAJO` no puede entrar en campaña activa.
- El margen descuenta la comision de marca cuando el dato esta disponible.
- La activacion exige:
  - margen positivo,
  - elegibilidad por CLTV,
  - ROI minimo sobre marketing,
  - y valor positivo tambien en un escenario `downside` de uplift.

## Supuestos de negocio

- Antes del plan de negocio se estima `N`, el numero total de mantenimientos mas probable para cada cliente, usando historico con al menos `1825` dias de seguimiento.
- La oferta de `1000 EUR` para segundo vehiculo se evalua con esa `N` predicha y no con `revisiones` observadas en la cohorte nueva.
- Para economia de taller se utiliza:
  - `alpha = 7%` para `A/B` y `10%` resto
  - coste de marketing segmentado por campaña
  - comision de marca observada cuando existe; si no, fallback del `7%`
  - margen minimo del concesionario del `30%`
- El uplift no es causal ni observado experimentalmente:
  - `base = 1.0`
  - `downside = 0.70`
  - `upside = 1.20`

## Resultado actual

- Se activan `2.102` campañas tras evaluar riesgo, CLTV, costes completos y sensibilidad downside.
- El margen incremental esperado asciende a `4.530 EUR`.
- El CLTV retenido esperado suma `14.031 EUR`.
- El valor total esperado asciende a:
  - `18.561 EUR` en escenario base
  - `11.103 EUR` en escenario downside
- La base activa queda concentrada en:
  - `953` clientes `CRITICO`
  - `1.147` `ALTO`
  - `2` `MEDIO_ALTO`
  - `0` `BAJO`

## Lectura correcta

- El ranking sigue siendo util.
- La capa comercial conservadora reduce mucho el tamaño del caso defendible.
- Por tanto, la salida correcta de este paso ya no es “campaña amplia”, sino una base corta y priorizada para piloto.

## Salidas

### Artefactos principales

- `tables/clientes_campana.csv`
- `tables/capacity_scenarios.csv`
- `tables/segment_strategy_summary.csv`
- `strategy_summary.json`
- `incremental_margin_by_segment.png`
- `campaign_clients_activated.png`

### Artefactos de soporte

- `tables/estrategia_clientes.csv`
- `tables/tienda_strategy_summary.csv`
- `tables/campaign_mix_summary.csv`
- `top_tiendas_valor_esperado.png`
- `campaign_mix.png`
- `campaign_cost_benefit_summary.png`

## Ejecutar

```bash
python3 /Users/jorgesrab/Desktop/Marta/IA/IA_churn\ 3/pipeline/06_estrategia_comercial/commercial_strategy.py
```
