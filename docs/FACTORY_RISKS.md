# Riesgos y limitaciones de la factory — documento vivo

**Propósito**: registro honesto de los riesgos, supuestos y limitaciones GENERALES de tfactory que
no son bugs (los bugs viven en `STATISTICAL_AUDIT_REVIEW.md` hasta su fix) sino propiedades del
sistema que todo usuario de sus veredictos debe conocer. Se actualiza cuando un riesgo aparece,
cambia de severidad o se mitiga.

**Última actualización**: 2026-08-14 (sembrado al cierre del registro de auditoría estadística).

---

## R1 — Supuesto de intercambiabilidad en todos los tests de permutación

Todos los tests de permutación de barras (capas 2 y 4, monkey test) son exactos bajo la nula
COMPUESTA "no hay edge Y las barras son intercambiables". El clustering de volatilidad viola la
intercambiabilidad para estadísticos sensibles a la varianza → un rechazo puede deberse al edge o
a la no-intercambiabilidad (Romano & Tirlea 2022). **Mitigación**: escalera de autocorrelación
(ítem 13: check → bloques → NOT_VALIDATABLE); el harness CARACTERIZA la distorsión bajo GARCH (N3)
en vez de asertar size=α; los reportes declaran la nula compuesta (requisito de visibilidad).
**Residual**: la distorsión caracterizada existe; leer los reportes con eso presente.

## R2 — Sesgo de supervivencia en los datos

`DataFetcher` trae los tickers de HOY: un universo definido con membresía actual importa
supervivencia directa al backtest (las empresas que quebraron no están). No hay fuente
point-in-time disponible. **Mitigación**: ninguna estructural — caveat explícito y obligatorio en
los reportes de cualquier corrida multi-activo; sesgo al alza conocido. **Aplica especialmente**
al futuro scanner (`portfolio-scanner-validation` lo hereda como requisito de reporting).

## R3 — Modelado de costos de transacción simplificado

Slippage y comisión fijos por transición de posición. Sin impacto de mercado, sin spreads
variables por régimen de volatilidad, sin costos de shorting (borrow). Precedente sobrio
(Bajgrowicz & Scaillet 2012): costos bajos borraron TODA la performance in-sample de 7,846 reglas
técnicas. **Mitigación**: los veredictos deben reportarse con sensibilidad a costos (parte del
requisito de visibilidad); estrategias de alta rotación son las más expuestas.

## R4 — Ruptura de reproducibilidad al corregir el lookahead (ítem 10)

El fix del lookahead de 1 barra INVALIDA todos los números históricos generados (test_outputs,
caches, cualquier decisión tomada sobre reportes previos). Las métricas de estrategias momentum
CAERÁN al regenerar — eso es honestidad, no regresión. **Mitigación**: bump del token de cache,
regeneración completa, test de guardia del contrato. **Residual**: cualquier conclusión de
sesiones previas basada en magnitudes (no en mecanismos) debe re-evaluarse post-fix.

## R5 — Estrategias de baja frecuencia estructuralmente no validables por activo

El piso adaptativo (10 trades/año) escala con el tiempo: más historia NO ayuda a una estrategia
que tradea poco por diseño (medido: cvx_rsi_range tope 4-5.5 trades/año en cualquier ventana).
**Mitigación**: el path portfolio/scanner (validación sobre el stream agregado) es la salida
estadísticamente honesta; hasta que exista, esas estrategias reciben NOT_VALIDATABLE o fallan
la capa 1 — correcto pero limitante.

## R6 — La búsqueda del f óptimo (capa 5) es una selección sin corrección

Optimizar f (grid/GA sobre el espacio de apalancamiento) es también elegir-el-mejor, y ninguna
capa corrige esa multiplicidad (el equivalente de DSR/PBO para el espacio de f no existe).
**Severidad**: menor que la grilla de params (espacio de búsqueda chico, objetivo suave), pero
registrada. **Mitigación futura**: sensibilidad de f (meseta vs punto) en el reporte de capa 5.

## R7 — Calidad y disponibilidad de datos

Fuentes: Tiingo/Yahoo diarios (Alpha Vantage intermitente). Sin validación cruzada sistemática
entre fuentes, sin manejo de splits/dividendos verificado formalmente, barras diarias solamente.
**Mitigación**: pre-flight de datos como mejora futura; los fetches se registran en logs.

## R8 — Cobertura de la calibración

El harness de calibración (cuando exista) verifica las promesas BAJO LAS NULAS QUE SIMULA (N1-N6).
Una promesa puede cumplirse bajo N1-N6 y fallar bajo dinámicas de mercado no representadas.
**Mitigación**: N5 (bloques de retornos reales) acota el gap; la limitación se documenta en el
propio reporte de calibración.

## R9 — Ítems Tier S pendientes de verificación primaria

Dos conclusiones siguen apoyadas en fuentes secundarias (ver sección 0 del registro): la fórmula
MinBTL (M3 — condicional: sin primario no se implementa) y la superioridad de StepSPA (diferida).
**Regla**: nada Tier S se codea sin verificar el primario.

## R10 — Un solo activo por corrida (hasta el scanner)

La arquitectura valida una estrategia sobre UN símbolo por corrida. Conclusiones a nivel cartera
(diversificación, correlaciones entre estrategias/activos) no están soportadas todavía; el cambio
`portfolio-scanner-validation` (propuesta aprobada, pendiente de specs) es el camino.

---

**Relación con otros docs**: los defectos con fix acordado están en `STATISTICAL_AUDIT_REVIEW.md`;
la teoría en `STATISTICAL_FRAMEWORK.md`; las propuestas de cambio en `openspec/changes/`.
