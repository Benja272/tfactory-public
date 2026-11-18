# Marco estadístico de tfactory

Referencia única de **qué testea cada capa**: hipótesis nula (H0), alternativa (H1), estadístico,
cómo se construye la distribución nula, qué asunciones hace y qué viola el código hoy. Complementa
[`NOTION_GAP_AUDIT.md`](./NOTION_GAP_AUDIT.md) y [`OPEN_QUESTIONS.md`](./OPEN_QUESTIONS.md).

> **El enemigo:** data-snooping / overfitting. Si probás muchas cosas, alguna se ve genial por azar.
> Todo este marco existe para responder, con control de error, **"¿edge real o suerte?"** desde
> ángulos complementarios.

---

## 0. Dos preguntas ortogonales (leé esto primero)

Hay **dos** preguntas distintas, y un buen diseño las trata como **módulos separados que se componen**,
no como una sola cosa:

| | Pregunta | Familia / unidad | Herramienta correcta |
|---|---|---|---|
| **Eje A — comparativa entre estrategias** | "De mis M candidatas (seleccionadas de muchas), ¿cuáles tienen edge real?" | las **M candidatas**, 1 p-value de edge cada una | corrección de **tests múltiples** (FWER / FDR) |
| **Eje B — consistencia temporal** | "Para UNA estrategia, ¿su edge es estable en el tiempo o lo trae un período con suerte?" | los **K períodos** OOS de esa estrategia | **agregación / estabilidad** (bootstrap de la media, sign test, varianza entre períodos) |

**Por qué no es la misma operación:** el Eje A corrige una familia de hipótesis (idealmente)
independientes — una por estrategia. El Eje B agrega resultados **correlacionados** (los K períodos de
una misma estrategia comparten datos vía warm-up y dependencia serial). Aplicar una corrección de tests
múltiples (FDR) "a través de los K períodos" es un **error de categoría**: trata períodos como si fueran
estrategias independientes, y responde "en cuántos períodos sueltos fue significativa", que no es lo
mismo que "es consistente".

**La composición correcta es jerárquica, en dos etapas (y es totalmente modular):**

```
Etapa 1 (Eje B, por estrategia):  K períodos OOS ──agregación robusta──▶ 1 p-value de edge por estrategia
Etapa 2 (Eje A, entre estrategias): M p-values ──corrección múltiple (FWER/FDR)──▶ cuáles sobreviven
```

Cada etapa es un módulo reutilizable: la Etapa 1 colapsa la dimensión temporal con un test que tolera
dependencia (block-bootstrap / sign test); la Etapa 2 corrige la multiplicidad entre candidatas con un
procedimiento que tolera correlación (Romano-Wolf / Westfall-Young / Benjamini-Hochberg). **Sí es lo
suficientemente general:** la misma maquinaria sirve para 1 estrategia × K períodos, M estrategias × 1
período, o M × K. Lo que falta hoy NO es generalidad de los algoritmos (existen y están desacoplados en
`src/simulation/`) sino el **cableado de orquestación** que arme las dos etapas y exponga el eje
"candidata" (hoy el pipeline corrige períodos de una sola estrategia).

---

## 1. Fundamento — el test de permutación (un solo test)

Casi todas las capas se apoyan en esto.

- **Idea:** construir la distribución nula **empíricamente**, destruyendo la estructura que la
  estrategia dice explotar, y ver si lo observado es extremo contra ese azar.
- **H0:** la estrategia no tiene edge; su performance es indistinguible de la que produce el azar tras
  romper la estructura relevante.
- **H1:** la performance observada excede esa nula.
- **Estadístico T:** la métrica (Sharpe, ROMAD, retorno total).
- **Nula:** permutar (barras o trades) B veces, recomputar T → `{T*_1,…,T*_B}`.
  `p = (#{T*_b ≥ T_obs} + 1) / (B + 1)` (corrección Phipson-Smyth: el +1 evita p=0 y mantiene validez).
- **Asunciones:**
  1. **Intercambiabilidad bajo H0:** la serie permutada es estadísticamente equivalente a la real *si
     H0 es cierta*. Si existe estructura serial que la estrategia no usa pero que mueve la métrica, la
     permutación de barras la rompe y **sesga** el p-value (por eso existe `preserve_trend` con
     permutación por bloques).
  2. **Mismo cómputo** de T en real y permutado (misma optimización, mismos costos).
  3. **Resolución:** `p ≥ 1/(B+1)`; con B=1000 no podés detectar p<~0.001.

**Permutar BARRAS vs TRADES — nulas distintas:**
- Barras → rompe la estructura temporal del mercado. H0: "el edge depende de patrones temporales reales".
- Trades → mantiene el set de retornos, baraja el **orden**. H0: "la performance es independiente de la
  secuencia realizada" → testea *path-dependency*.

### 1.1 Contrato de ejecución (Contract A) — precondición de TODO lo anterior (P1, 2026-08-18)

Todo el marco de arriba asume implícitamente que "lo observado" (`T_obs`) se computó con una regla
de ejecución CAUSAL: una señal decidida con información hasta la barra `t` recién se ejecuta —y
paga costos— desde `t+1`. Hasta este fix el motor (`Backtester._matrix_backtest_core`) multiplicaba
la posición decidida en la barra `t` por el retorno de esa MISMA barra `t` — es decir, acreditaba el
retorno de la barra que motivó la señal (lookahead de 1 barra, registro ítem 10). Esto no es un
problema de una capa: como TODAS las capas construyen su nula recomputando `T` sobre datos
permutados/reoptimizados con el mismo motor, la distorsión se propagaba de manera transversal e
INVISIBLE en el propio test de permutación (real y nula compartían el mismo sesgo, así que el
p-value no lo detectaba — de ahí que el guard sea un test de CONTRATO, no de calibración).

**Fix aplicado (D1):** el shift se aplica UNA sola vez, en el motor
(`_matrix_backtest_core`, después de `events_to_positions` y antes del cómputo de costos),
cubriendo ambos modos de `signals_are_events`. Guard: `tests/unit/test_execution_contract.py`
(EC3) — assert sobre el CONTRATO observable (`total_return` vía la API pública), no sobre el
mecanismo interno.

**Consecuencia práctica — ruptura de reproducibilidad (ver R4 en `FACTORY_RISKS.md`):** cualquier
magnitud (no mecanismo) concluida antes de este fix debe re-evaluarse. Las estrategias momentum
—que por diseño entran en la barra de ruptura— pierden más: antes cobraban parte del movimiento que
las motivó a entrar. `tests/calibration/baselines/{B0,B1}.json` (`compare_baselines`) documenta el
costo aislado y atribuible de esta corrección, medido sobre las Capas 2-4.

### 1.2 The permuted unit is the whole bar record: non-OHLC columns (2026-10-10)

A bar permutation is exact only if the data law is invariant under the permutation applied. A bar's
volume is jointly distributed with that bar's range and close move, so the unit that may be permuted
is the whole bar record, not its four prices.

- **What the engine does.** `MonteCarloEngine._apply_permutation_batch` builds every replicate bar
  for every path (single-asset Layers 2 and 4, panel Layers 2 and 4 under `TIME_ALIGNED_JOINT` and
  `INDEPENDENT_PER_ASSET`, CPU and GPU). High, Low and Close travel as offsets to the bar's Open
  under the intrabar index; the gap comes from a second, independent index (DG10). Every non-OHLC
  column of the frame (`Volume`, a precomputed feature, a flag) now travels under the **intrabar**
  index too, so a replicate row is one observed bar's record with a new Open. The datetime index
  stays in calendar order and bars up to the permutation start keep every column. Under
  `TIME_ALIGNED_JOINT` the one shared index moves every asset's columns, so cross-asset volume
  co-movement on a date is kept. OHLC values are bit-identical to before.
- **What it replaced.** The columns used to stay in calendar order, detached from their bars. For a
  rule combining a price condition with a volume condition the conjunction was then rarer in a
  replicate than in the observed series, the null was too narrow and the test over-rejected:
  41/200 rejections at α = 0.05 on no-edge synthetic histories with coupled volume
  (Clopper-Pearson 0.001: 0.121-0.312), against 10/200 (0.014-0.122) once the columns travel
  (`tests/unit/test_permutation_volume_size.py`). No strategy in the repository read a non-OHLC
  column, so no recorded verdict changes. Cache token `gap_permutation` v2 → v3.
- **What a strategy must do.** Carrying a column keeps each bar's own value, not the column's serial
  structure (assumption 1 above). A statistic of several bars' values, such as volume over its
  trailing 20-bar mean, must be computed once on the observed frame before it enters the pipeline
  and read as a column; recomputed inside the strategy it mixes unrelated volume regimes on a
  replicate and fires at a different rate (on the development set: 65 entries against 42 observed,
  and 43 when the precomputed ratio travels). The precomputed column keeps its marginal distribution
  exactly. The framework cannot detect a strategy that recomputes it. `preserve_trend` (block
  permutation) keeps the persistence only inside a block. A precomputed column must itself be
  causal (trailing values only, no full-sample normalisation): the causality guards of Layer 3
  compare signals across data slices and cannot see a lookahead already baked into a column.
- **Calendar features** (weekday, expiry day) belong to the date, not the bar: derive them from the
  frame's index inside the strategy. Stored as a column they would travel with the bar.

---

## 2. Las capas del pipeline

| Capa | Tipo | H0 | H1 | Estadístico / construcción de la nula | Asunciones clave | Estado en el código |
|---|---|---|---|---|---|---|
| **1. Optimización (IS)** | Selección, no test | — | — | Optimiza params en in-sample y elige el mejor por métrica. Filtro `compute_adaptive_min_trades` (`optimization.py:34`). | Suficientes trades por set; la métrica es estimable | ✅ Default métrica: clase=Sharpe, TesterCore=ROMAD (ver [OQ B1](./OPEN_QUESTIONS.md#b1)) |
| **2. Permutación in-sample (MCPT de entrenamiento)** | Test de permutación | El pico de optimización IS es alcanzable sobre datos con estructura temporal destruida (= el optimizador "encontró" ruido) | El pico IS real supera lo que el optimizador saca de ruido | Permuta barras IS (opcional por bloques con `preserve_trend`), **re-optimiza** en cada permutación, arma la nula del mejor metric IS. `p=(#≥+1)/(n+1)` | Intercambiabilidad de barras bajo H0; misma optimización en cada permutación | ✅ Correcto (método Masters/neurotrader). `permutation_layer.py` |
| **3. Walk-forward** | Agregación temporal (Eje B) | Media de performance OOS ≤ 0 a través de los períodos | Media OOS > 0 | Ventanas (expanding/rolling), re-optimiza por ventana, evalúa OOS. `ttest_1samp(valid_performances, 0)` (`walk_forward_layer.py:268`) + `levene` de estabilidad | **Normalidad** de las medias por período (✗ con colas pesadas, n chico); **independencia** entre períodos (✗ warm-up solapa) | ⚠️ t-test paramétrico frágil → ver [OQ B8](./OPEN_QUESTIONS.md#b8) |
| **4. Permutación walk-forward (OOS)** | Test de permutación + corrección | Con params **fijos**, la performance OOS es indistinguible de esos params sobre barras OOS permutadas | La OOS real supera la nula permutada | Por ventana OOS: permuta barras OOS, aplica best params (sin re-optimizar), arma nula por período; combina los p-values por período con **FDR-BH** (`wf_permutation_layer.py:338`) | Intercambiabilidad OOS; **la corrección se hace sobre PERÍODOS, no estrategias** (mismatch, ver §3) | ⚠️ Solo FDR-BH; RW/WY caen a FDR (`:55-60`) |
| **5. Position sizing** | Estimación, no test | — | — | Walk-forward anclado (inicio fijo), acumula trades, `optimal_f` de Vince; drawdown/ruina por simulación Monte-Carlo (permuta trades) | Distribución empírica de trades representativa; f normalizado por mayor pérdida | 🔴 Bug C1: max_dd CPU inflado (`position_sizing.py:421`) |
| **6. Monkey test** | Test no paramétrico | La estrategia no supera a timing de señales aleatorio sobre los mismos precios | La estrategia está en la cola superior de los monos | N estrategias random (LHS), corren sobre los datos; `percentile_rank` + `p=(#mejores+1)/(N+1)` | La nula random representa "sin selectividad" de señal | ⚠️ Corre sobre dataset completo (no OOS) + señal sesgada 60% hold → ver [OQ B5](./OPEN_QUESTIONS.md#b5) |

---

## 3. Tests múltiples — FWER vs FDR (el corazón de B2)

**Problema.** Con M candidatas a α=0.05, bajo la nula global esperás **α·M falsos positivos**. Y como
elegís la mejor, muestreás la cola del ruido a propósito. Necesitás controlar un error a nivel **familia**.
Nula de la familia: `H0_completa = ∩ H0_i` ("ninguna de las M sirve").

### 3.1 FWER — Family-Wise Error Rate
- **Definición:** `FWER = P(rechazar ≥1 H0_i verdadera) ≤ α`. "Ni un solo falso positivo en toda la
  familia". Vara estricta.
- **Bonferroni** (cada una a α/M): válido siempre, pero **ignora la dependencia** → muy conservador con
  estrategias correlacionadas.
- **Romano-Wolf (step-down)** — `src/simulation/romano_wolf.py`:
  1. Ordená por estadístico descendente.
  2. Crítico de la #1 = quantile `(1−α)` de la distribución del **MÁXIMO** estadístico sobre las M, bajo
     la nula **conjunta** (por remuestreo). Rechazás si tu máximo lo supera.
  3. Sacá la rechazada, recalculá el máximo **sobre las que quedan**, nuevo crítico (menor), seguí. Step
     down hasta no rechazar.
  - **Por qué funciona:** la distribución del *máximo* contabiliza el "mejor de M"; el remuestreo captura
    la correlación → mucho menos conservador que Bonferroni manteniendo FWER.
  - **Asunción:** *subset pivotality* — la nula conjunta de cualquier subconjunto no depende de la
    verdad/falsedad de las otras. Vale en general para estadísticos de retornos.
- **Westfall-Young (maxT)** — `westfall_young.py`: misma idea construyendo la nula conjunta por
  **remuestreo de los datos** y recomputando el máximo estadístico.

### 3.2 FDR — False Discovery Rate (Benjamini-Hochberg)
- **Definición:** `FDR = E[V/R]` (V=falsos rechazos, R=total rechazos). Controla la **proporción**
  esperada de falsos entre los declarados significativos.
- **Procedimiento:** ordená `p_(1)≤…≤p_(M)`; el mayor `k` con `p_(k) ≤ (k/M)·α`; rechazá hasta `k`.
- **Asunción:** independencia o **PRDS** (dependencia positiva). Para dependencia arbitraria,
  Benjamini-Yekutieli (paga un factor `log M`). Estrategias positivamente correlacionadas → BH razonable.
- **Cuándo:** mucha más potencia que FWER con M grande; bancás una fracción de falsos → armar portfolio.

### 3.3 Regla de decisión
- **FWER** = gate final antes de shipear UNA estrategia (un falso positivo = plata real).
- **FDR** = screening de muchas candidatas.

### 3.4 Familias de hipótesis disponibles (ya formalizadas en código, sin cablear)
`src/simulation/hypothesis_families.py` define H0/H1 explícitas:
- `returns_vs_zero` — `H0_i: μ_i = 0` vs `H_i: μ_i ≠ 0`.
- `pairwise_comparisons` — `H0_ij: μ_i = μ_j`.
- `best_vs_rest` — `H0_i: μ_best ≤ μ_i` vs `H_i: μ_best > μ_i`.
- `significance_levels` — familia multi-umbral.
Corrección vía `RomanoWolf` / `WestfallYoung` / `BenjaminiHochberg`. **Todo esto vive en
`StrategyValidator` (`multiple_testing.py`), NO cableado al orchestrator.**

### 3.5 Lo que el código viola hoy
- 🔴 El pipeline corrige **por período**, no por estrategia → responde la pregunta del Eje B con la
  herramienta del Eje A. Es el mismatch central de [OQ B2](./OPEN_QUESTIONS.md#b2).
- 🔴 `RomanoWolfProcedure._estimate_power` (`romano_wolf.py:211-221`) mide la tasa de rechazo **bajo la
  nula** (= tamaño/Type-I), no la potencia (que se mide contra la **alternativa**).
- 🔴 `WestfallYoungProcedure` usa una **cópula gaussiana sobre p-values** en vez de remuestrear datos →
  FWER no garantizado.
- 🟠 RW necesita la matriz nula conjunta `(B×M)` que el pipeline **nunca arma** → por eso cae a FDR.
- ⚠️ No se fuerza monotonicidad de los valores críticos en RW (Romano-Wolf 2005, Remark 3.1).

---

## 4. Diseño objetivo (modular, dos etapas)

```
                 ┌─────────────────────── por estrategia ───────────────────────┐
  K períodos OOS │  agregación robusta (block-bootstrap / sign test de la media) │ ─▶ 1 p-value edge
                 └──────────────────────────────────────────────────────────────┘
                                            ×M estrategias
                 ┌──────────────────── entre estrategias ───────────────────────┐
  M p-values     │  corrección múltiple dependence-aware (RW/WY para FWER;       │ ─▶ sobrevivientes
                 │  BH/BY para FDR), sobre la familia returns_vs_zero/best_vs_rest│
                 └──────────────────────────────────────────────────────────────┘
```

- **Etapa 1 (Eje B):** colapsa el tiempo con un test que **tolera dependencia serial** (las performances
  por período NO son independientes — warm-up + autocorrelación). Block-bootstrap o sign test, no t-test.
- **Etapa 2 (Eje A):** corrige la multiplicidad entre candidatas con un procedimiento **dependence-aware**
  (las variantes de una idea están correlacionadas) — RW/WY (FWER) o BH/BY (FDR).
- **Generalidad:** la misma maquinaria cubre 1×K, M×1 y M×K. Las piezas (`hypothesis_families`,
  `romano_wolf`, `westfall_young`, `multiple_testing`, `bootstrap_engine`) ya están **desacopladas**; lo
  que falta es el orquestador que arme las dos etapas y exponga el eje "candidata".

---

## 5. Cheat-sheet de asunciones y trampas

### 5.0 Niveles MEDIDOS por gate (P11, reemplaza los niveles asumidos)

Cada fila es un nivel empírico medido en `tests/calibration/` bajo los generadores
de nulo N1-N6 (ver §5 más abajo para su alcance), nunca un nivel asumido. `B0` es
el motor pre-fix (antes de P1/Contract A); `B1` es el motor post-fix con
configuración por lo demás idéntica; "post-fix" en la columna Nivel medido es el
estado final tras la fase que corrigió el gate.

| Gate | B0 (pre-fix) | Nivel medido post-fix | Veredicto |
|---|---|---|---|
| Capa 1 (optimización) | Sin gate PASS/FAIL formal | Sin gate formal — `deflated_sharpe`/`min_btl`/`participation_ratio` son solo reporte (D9/D5), nunca gatean | N/A |
| Capa 2 (permutación in-sample) | 0.0333 (5/150), CP[0.999] contiene α | 0.0500 (10/200, P9 con búsqueda espejada), CP contiene α | Verdict.PASS — nivel exacto en α (SC11: se movió HACIA α) |
| Capa 3 (walk-forward, panel descriptivo) | 0.19 (19/100) — **MAL CALIBRADO** (~3.8× nominal) como t-test PASS/FAIL | Sin nivel: P4b eliminó el t-test de consistencia; `ConsistencyPanel` no emite PASS/FAIL (DG7) | N/A — descriptivo por diseño |
| Capa 4 (OOS agrupado, pooled verdict) | 0.19 (19/100) — **MAL CALIBRADO** (~3.8× nominal) como regla compuesta `significance_rate>0.5 AND mean_p<α` | 0.0450, CP[0.999]=(0.0113,0.1144) (P4b, resolución FAST B=99/n_sim=200, marcado `calibration_deep` por costo de ejecución (310s > presupuesto de 60s); la corrida DEEP separada B=999/n_sim=1420 confirmó ambas aserciones cualitativamente, sin tamaño/CP propios) vs B1 0.11 CP=(0.0332,0.2469) | Verdict.PASS — dentro del CP que contiene α |
| Capa 5 (position sizing) | Sin nivel nominal — umbral de factibilidad, no test de hipótesis nula | n-vs-4n estable (P6: `max_dd`, `car`, `ruin_risk` no divergen entre n y 4n simulaciones) | N/A — estabilidad confirmada, no hay α que comparar |
| Monkey test (diagnóstico opcional) | No existía la null actual (re-placement de segmentos, D4) | TOTAL_RETURN 0.0600 (12/200); ROMAD por defecto 0.0500 (10/200) (P5, N1) | Verdict.PASS en ambos criterios — nunca gatea el veredicto de despliegue |
| Familia de tests múltiples (Romano-Wolf/Westfall-Young) | Sin estudio de calibración previo | FWER 0.0450 / 0.0500 / 0.0700 en ρ ∈ {0, 0.5, 0.9}; power maxT supera Bonferroni en ρ ≥ 0.5 (P7a, N6) | FWER controlado (cota superior); power recuperado |

| Asunción | Dónde aplica | Si se viola |
|---|---|---|
| Intercambiabilidad bajo H0 | tests de permutación (Capas 2, 4, monkey) | p-value sesgado si hay estructura serial no usada por la estrategia |
| Independencia entre períodos | Capa 3 (t-test), corrección por período | anti-conservador (sobreestima significancia) — ver [OQ B7](./OPEN_QUESTIONS.md#b7) |
| Normalidad de medias OOS | Capa 3 t-test | inválido con n chico + colas pesadas → usar bootstrap/sign |
| Independencia / PRDS de p-values | FDR-BH | usar Benjamini-Yekutieli si dependencia arbitraria |
| Subset pivotality | Romano-Wolf | FWER no garantizado |
| Distribución empírica representativa | Vince sizing (Capa 5) | tail risk mal estimado; además bug C1 |

---

## 6. Portafolio (scanner multi-activo) — nula agregada, `TIME_ALIGNED_JOINT`

`portfolio-scanner-validation` generaliza §§1-5 de una serie a un panel `T×N` (N activos, calendario
alineado). Esta sección documenta la nula agregada y **supera formalmente an earlier note**.

### 6.1 El grupo correcto es la permutación por fila, no independiente por activo

an earlier note sostenía que permutar cada activo de forma independiente seguía siendo válido para un
scanner multi-activo. an earlier note lo probó **falso** y el ítem 9 de la auditoría lo cerró: un test de
permutación es exacto solo si la ley de los datos es invariante bajo el grupo aplicado. Para un panel
`T×N` con dependencia cruzada real (equities correlacionadas), esa invariancia solo vale si se permuta
la **fila completa** (el mismo índice temporal aplicado a las N columnas a la vez) — nunca si cada
columna dibuja su propio índice.

`PermutationScheme.TIME_ALIGNED_JOINT` (default para todo estadístico agregado,
`src/simulation/permutation_scheme.py`) implementa exactamente eso: UN solo par de arrays de índice
(`intrabar_indices`, `gap_indices`) por réplica, aplicado idéntico a los N activos. Preserva la
covarianza cruzada real del null — activos que se movían juntos en lo observado se siguen moviendo
juntos en cada réplica —, que es lo que exige la nula compuesta correcta. The same shared intrabar
index also moves every asset's non-OHLC columns (§1.2).

`PermutationScheme.INDEPENDENT_PER_ASSET` sigue existiendo, pero **solo detrás de un opt-in explícito**
con `independent_per_asset_justification` no vacío, copiado verbatim al resultado y al reporte junto a
la advertencia "válido solo bajo independencia entre activos" (`docs/../src/visualization/generators/
portfolio_validation_generator.py`). Los triggers de un scanner se agrupan en el tiempo vía factores
comunes (sector, mercado); permutar cada activo por separado des-agrupa esa estructura en una fantasía
diversificada → subestima la varianza agregada y las caídas sincronizadas → sesgo **anti-conservador**
para estadísticos escala-dependientes (retorno total, drawdown). Sharpe es de primer orden robusto a la
decorrelación, por eso la decisión NO se valida empíricamente sobre Sharpe (validaría el esquema
incorrecto) sino por teoría, con drawdown/retorno total como estadísticos de falla.

### 6.2 SC12 — evidencia medida (Slice 1, `tests/unit/test_panel_calibration_size.py`)

- **`TIME_ALIGNED_JOINT` — tamaño.** A `rho=0.5, N=5` (`calibration_fast`), el tamaño empírico del
  veredicto pooled L4 contiene α nominal en el intervalo Clopper-Pearson. Gate bloqueante: ningún
  esquema corre sobre una estrategia real sin esta medición.
- **`INDEPENDENT_PER_ASSET` — falla en drawdown.** A `rho=0.9`, la tasa de rechazo del drawdown
  agregado cae FUERA del intervalo Clopper-Pearson, del lado alto — anti-conservador, como predice la
  teoría de §6.1.
- **`INDEPENDENT_PER_ASSET` — falla en retorno total agregado (hallazgo LOW-side, corregido tras
  Judgment Day round 1 de Slice 1).** Una primera versión de este estudio descartó el retorno total
  pooled como estadístico de falla razonando que "el retorno total por activo es invariante bajo
  cualquier permutación de barras" — cierto para el buy-and-hold POR ACTIVO (telescopa a
  `Close[-1]-Close[0]`, exacto), pero **falso** para el agregado `ALL_BARS` no lineal
  (`log1p(mean_i(expm1(r_i,t)))` sumado sobre barras), que es un estadístico distinto y sí es
  genuinamente no invariante en general (Jensen/arrastre de volatilidad). Medido sobre el
  `N6PanelOHLCAdapter` (construcción de gap cero): la falla anti-conservadora aparece del lado **BAJO**
  (200/200 réplicas rechazadas), no del lado alto asumido originalmente — reportado tal como se midió,
  no forzado a la dirección esperada. Caveat de esta medición puntual: la construcción de gap cero del
  adaptador hace que el mismo estadístico pooled sea degenerado bajo `TIME_ALIGNED_JOINT` (no se agregó
  ahí), aunque no bajo `INDEPENDENT_PER_ASSET`, donde sí se manifiesta la falla.
- **DG21 (estadístico de retorno de estrategia, panel real, Slice 3).** Medido por separado sobre un
  panel de 4 activos / 250 barras con 30 réplicas `TIME_ALIGNED_JOINT`: `std` del null pooled ≈ 0.0222,
  ~10 órdenes de magnitud por encima del piso de roundoff (1e-12) — claramente NO degenerado
  (`tests/unit/test_wf_permutation_layer.py::TestDG21StatisticCalibration`). El veredicto pooled L4
  corre sobre un estadístico con información real, a diferencia del caso especial de gap-cero de §6.2
  arriba.

### 6.3 Barra de transición — el carry portado al panel (Slice 3b, tarea 3.33), alcance verificado

`walk_forward_layer.py`'s Contract A (D1) fuerza la barra 0 de cualquier array que llegue al motor de
backtest a ser plana (todavía no hay posición decidida) — en el panel, eso convertía la barra propia
`oos_start` de CADA ventana en un cero determinístico, un artefacto del motor, no una observación real.
Slice 3a **contuvo** el problema descartando esa barra líder de toda serie observada y nula antes de
llegar a cualquier stream pooled o resampleado. Slice 3b **portó el mecanismo completo**: la posición
decidida en la última barra de entrenamiento/warm-up de cada ventana (`oos_start - 1`) ahora se lleva
("carry") hacia la barra propia `oos_start`, que anota un retorno REAL en lugar del cero forzado por
D1. `transition_bar_excluded=False` en un run donde el carry aplica a toda ventana; no se descarta
ninguna barra de los streams observado, nulo ni pooled.

Alcance verificado empíricamente (6 semillas, `generate_portfolio_permutation_batch`): la barra 0 de
CADA réplica nula se mantiene como un ancla real fija, idéntica a la barra `oos_start` observada — solo
la barra 1 en adelante varía por semilla. El bucle nulo del panel permuta
`universe.slice_by_index(window.oos_start, window.oos_end)` y anota
`concat(prior_bars reales, réplica permutada)`. Por lo tanto el retorno de la barra de transición
carreada, `log(close[oos_start]/close[oos_start-1])`, es REAL tanto del lado observado como en CADA
réplica nula, y la posición carreada proviene de barras de warm-up reales, no permutadas. Esa
contribución es una CONSTANTE ADITIVA IDÉNTICA sobre el total observado y sobre cada total nulo: no
puede alterar el p-valor pooled basado en rango (esto explica por qué los p-valores end-to-end
re-medidos se mantuvieron en 0.0385 (PASS, known-edge) / 0.6154 (FAIL, known-no-edge) frente a la era de
contención, con `n_permutations=25` — la grilla alcanzable es k/26). La validez y el tamaño del test no
se ven afectados por el port.

Lo que el port SÍ entrega: las estadísticas descriptivas de la Capa 3 y el stream pooled de la Capa 5
ahora incluyen el retorno real de transición en lugar de descartarlo — deja de perderse un bar de
evidencia real por ventana en esas dos capas. Lo que el port NO entrega todavía: paridad DG5 de activo
único, donde la base de permutación se sitúa en `oos_start - 1` y la barra de transición misma SÍ se
permuta y se anota. En el panel, la base de permutación sigue en `oos_start`, así que la barra
carreada nunca es parte del muestreo nulo — es un dato compartido, no una observación resampleada. La
paridad DG5 completa para el panel (mover la base de permutación panel a `oos_start - 1`, re-medir
tamaño y los p-valores end-to-end) queda registrada como seguimiento pendiente
(`openspec/changes/portfolio-scanner-validation/tasks.md`, sección "Slice 3b").

## 7. Portafolio — capas 1 y 2 y selección por ventana (`portfolio-optimization-layers`)

Antes de este cambio el camino de panel no tenía Capa 1 ni Capa 2: los parámetros llegaban fijos y el
sesgo de selección de la grilla nunca se medía. Esta sección documenta el optimizador de grilla del
panel, su re-búsqueda por permutación y la regla de selección por ventana. Las capas 3-5 de §6 siguen
vigentes; aquí solo se describe lo que cambia o se agrega.

### 7.1 Capa 1 del panel — optimizador de grilla con gate de trades agrupado (DG22)

- Evalúa la grilla completa `P` sobre el panel `T×N` con un evaluador por lotes: una pasada por activo
  (N llamadas al núcleo, nunca `P×N`), agregando entre activos con la fórmula transversal única
  `log(1 + Σ_i w_i (exp(r_i) − 1))`. El valor de cada columna es IGUAL, bit a bit, al de
  `PanelObjective.evaluate(θ)` (oráculo de igualdad exacta, también verificado en tiempo de ejecución).
- **Gate de trades mínimos agrupado (DG22).** El número de trades de un θ es la SUMA de los trades por
  activo, contra la misma fórmula de 10 trades/año de un solo activo. Un θ que no llega al umbral
  se descarta (`-inf`); un θ que nunca opera es un ensayo legítimo, no un error. Solo un θ cuyo código
  falla o es inválido lanza `ParameterCombinationError`; nunca entra como columna de ceros.
- Empates: gana el índice más bajo de la grilla (una única regla, `best_index()`, compartida por
  Capas 1, 2 y 3). Si ninguna columna es admisible, la capa se rehúsa (`PanelAdmissionRefusedError`).
- Objetivo v1: solo `TOTAL_RETURN` (L1, L2 y L3 deben buscar bajo el mismo objetivo, DG17).
- La Capa 1 del panel es DESCRIPTIVA: reporta el mejor θ y diagnósticos (DSR, N_eff, MBL sobre la
  serie por barra no anualizada del portafolio, con la advertencia de selección cuando el objetivo no
  es Sharpe), sin etiqueta de veredicto y sin actuar como gate.

### 7.2 Capa 2 del panel — re-búsqueda de la grilla completa por réplica (equivalente DG17)

- Cada réplica aplica UN solo sorteo conjunto alineado en el tiempo (`TIME_ALIGNED_JOINT`, §6.1)
  compartido por todos los activos Y por todas las columnas de la grilla, y re-busca la grilla
  COMPLETA `P`. Nunca se reduce la grilla del lado nulo. El estadístico de la réplica es el máximo
  sobre las columnas admisibles; el p-valor es `resampling_p_value(L1.best_objective, nula, GREATER)`
  sin modificar, regla de decisión `p < α`. Un esquema distinto de `TIME_ALIGNED_JOINT` se rechaza.
- **Contabilidad de nula degenerada e inválidas.** Una réplica es inválida solo cuando NO queda ninguna
  columna admisible bajo el gate agrupado (no cuando una columna aislada queda fuera: eso haría la nula
  buscar distinto que la Capa 1 observada). Las inválidas salen del denominador (DG2) y cuentan para la
  atrición; más de 50% de inválidas → `NOT_VALIDATABLE`. La guarda de nula degenerada
  (`is_degenerate_null`) se comparte con el camino de un solo activo.
- **Besag-Clifford opcional** (`PermutationLayerConfig.sequential_stop_h`, por defecto `None` =
  `R` réplicas fijas, idéntico a antes; rechazado en el camino de un solo activo). Las réplicas corren en
  orden de semilla y se detiene en el primer `L` con `h` excedencias válidas, reportando `p = h/L`; si
  no, `p = (g+1)/(R+1)`. Es válido porque las semillas sin estado hacen que las primeras `L` réplicas no
  dependan de `R`. Con un corte temprano la mitad de varianza cero de la guarda degenerada se omite
  (el propio corte prueba que la nula no colapsó); la mitad de fracción inválida sigue aplicando.
- Cambia los hashes: el token global `panel_l2_replicate_search` v1 provoca un único fallo de caché
  también en configuraciones de un solo activo (ver tokens en `design.md` §9).

### 7.3 Capa 3 — regla de θ̂_w por ventana, y Capas 4 y 5

- **Regla.** Para cada ventana walk-forward `w`, θ̂_w se selecciona re-optimizando la grilla completa
  usando SOLO las barras de entrenamiento de esa ventana, con el gate DG22 al umbral de ese tramo. Una
  ventana sin θ admisible queda `admitted=False` y se excluye, de forma simétrica, del flujo pooled de
  L3, de los totales observado/nulo de L4 y de L5; cero ventanas admitidas → `PanelAdmissionRefusedError`.
- **Reutilización de cómputo.** Ventanas FIXED corren en frío. Ventanas INCREMENTAL reutilizan un
  único cómputo de posiciones por activo (el prefijo), protegido por una auditoría causal contra un
  cómputo en frío en el primer límite. La reutilización descansa en esa auditoría de un solo límite,
  exactamente como lo especifica el diseño; una estrategia de usuario no se asume causal.
- **Guarda de causalidad.** La extensión de 1 barra (la señal en `t` no puede cambiar al añadir la
  barra `t+1`) se aplica en cada ventana, y la auditoría de prefijo también; una violación lanza
  `PanelCausalityViolationError` y rechaza el run.
- **L4 y L5 leen las selecciones por ventana y NUNCA la Capa 1.** L4 instancia la estrategia por
  ventana desde `_panel_window_selections`; L5 simula sobre las posiciones decididas por ventana. Un
  test de integración planta un resultado falso de Capa 1 y verifica que L3, L4 y L5 son idénticos
  byte a byte con y sin él.

### 7.4 Hallazgo de Slice D — la Capa 4 del panel no podía rechazar en universos en espacio log

La Capa 4 del panel anterior a este cambio convertía cada réplica del motor a espacio de precios y la
pegaba sobre barras observadas de calentamiento y previas que estaban en espacio log. En el empalme
quedaba un salto de nivel de aproximadamente una unidad log: la nula quedaba muy por encima del
estadístico observado y la capa **nunca podía rechazar** sobre universos en espacio log. Corregido en
este cambio (`60724df`): solo se convierte cuando el mercado observado está en espacio de precios,
igual que la Capa 4 de un solo activo y la Capa 2 del panel; un test con una cartera comprada y
mantenida en ambos espacios lo fija. **Cualquier veredicto de Capa 4 del panel emitido antes de este
cambio sobre un universo en espacio log es sospechoso y debe re-ejecutarse.** El camino de un solo activo
no cambia (regresión byte a byte).

### 7.5 Ejecución en GPU y paridad

- Solo el NUEVO núcleo determinista del panel (L1/L2) se despacha a GPU, y solo si
  `gpu_device_available()`. Los cuatro sitios previos que sortean aleatoriedad (walk-forward bootstrap,
  dos réplicas de `wf_permutation`, `permutation_layer`) quedan fijos en CPU (`use_gpu=False`): su camino
  GPU usa `cp.random`, cambiaría la nula en un host con GPU y rompería la regresión byte a byte. Todo
  el sorteo aleatorio del panel es numpy en el host.
- Toda acumulación es en **float64** (posiciones int8 en el dispositivo, convertidas al multiplicar; la
  suma sobre `T` también en float64). L1 y L3 (selección por argmax) corren siempre en CPU.
- **Re-puntuación en CPU de casi-empates.** Todo máximo de réplica en dispositivo a menos de `1e-12`
  (relativo) del estadístico observado se vuelve a puntuar en CPU, de modo que el veredicto NO depende
  del host: un host con GPU reporta exactamente el p-valor del host CPU.
- **Paridad medida contra un contrato de 1e-12.** Núcleo a escala de diseño (26 activos × 1500 barras ×
  100 combinaciones): desvío relativo máximo 1.9e-15; en tres corridas de Capa 2: ≤ 4.2e-17, con p-valores
  idénticos. La garantía de la re-puntuación se apoya en esa cota medida; los tests de paridad se
  saltan en hosts sin GPU. Ganancia de tiempo: el núcleo solo pasa de 0.330 s a 0.027 s, pero de punta a
  punta no hay ganancia a esta escala (la generación de señales en pandas domina); Besag-Clifford sí
  ahorra (≈ 9× en la fixture).

### 7.6 Evidencia de calibración

Todas con paneles N6 sin edge, intervalos Clopper-Pearson de nivel 0.001, `CALIBRATION_FAST` (200
historias, B = 99, α = 0.05). Solo detecta una inflación de tamaño de alrededor de 2×: los intervalos no
excluyen un sesgo conservador o liberal modesto.

| Estudio | ρ | Rechazos | Tamaño | Clopper-Pearson |
|---|---|---|---|---|
| C.15 (interino), L1→L2, 5 activos × 60 barras, P = 36 | 0.0 | 11/200 | 0.0550 | (0.0163, 0.1285) |
| C.15 | 0.5 | 9/200 | 0.0450 | (0.0113, 0.1144) |
| C.15 | 0.9 | 8/200 | 0.0400 | (0.0090, 0.1072) |
| D.30 (final), L1→L4 por ventana, 5 × 240 barras, 3 ventanas, P = 36: L2 | 0.0 | 10/200 | 0.0500 | (0.0137, 0.1215) |
| D.30: L4 | 0.0 | 12/200 | 0.0600 | (0.0190, 0.1354) |
| D.30: L2 | 0.5 | 3/200 | 0.0150 | (0.0008, 0.0678) |
| D.30: L4 | 0.5 | 10/200 | 0.0500 | (0.0137, 0.1215) |
| D.30: L2 | 0.9 | 5/200 | 0.0250 | (0.0032, 0.0844) |
| D.30: L4 | 0.9 | 15/200 | 0.0750 | (0.0276, 0.1555) |

- α = 0.05 está dentro de todos los intervalos. L2 a ρ = 0.5 y 0.9 queda por debajo del nominal
  (0.015, 0.025): es el lado seguro, pero no se demostró tamaño nominal exacto.
- 0 `NOT_VALIDATABLE`, mínimo `n_valid` 99/99 y las 3 ventanas admitidas en toda historia.
- **Potencia (D.32, solo reportada, sin objetivo).** Panel de factor común con momentum AR(1)
  (ρ = 0.5, φ = 0.3): L2 47/200 = 0.2350 (0.1453, 0.3451); L4 48/200 = 0.2400 (0.1494, 0.3506). Potencia
  modesta por la debilidad del edge (φ = 0.3 sobre 240 barras).
- **Besag-Clifford** (solo la primitiva, 20,000 ensayos nulos intercambiables, R = 99, h = 5): tasa de
  rechazo 0.0494 a α = 0.05 (0.0097 / 0.0998 / 0.252 / 0.5003 a α = 0.01 / 0.1 / 0.25 / 0.5); 95% de los
  ensayos se detienen antes, con L medio 19.5. No se ejerce en el estudio de calibración del panel.
- Límite abierto: panel pequeño (5 activos, 3 ventanas); el comportamiento a mayor N o más ventanas no
  está medido.

---

## Referencias
- Masters, T. *Testing and Tuning Market Trading Systems* (permutación de entrenamiento / MCPT).
- Romano, J. & Wolf, M. (2005) *Stepwise Multiple Testing as Formalized Data Snooping*.
- Westfall, P. & Young, S. (1993) *Resampling-Based Multiple Testing*.
- Benjamini, Y. & Hochberg, Y. (1995); Benjamini & Yekutieli (2001).
- White, H. (2000) *A Reality Check for Data Snooping*.
- Bailey, D. & López de Prado, M. — Probability of Backtest Overfitting (PBO/CSCV).
- Vince, R. *The Mathematics of Money Management* (optimal-f / leverage space).
- Politis, D. & Romano, J. — stationary bootstrap.
