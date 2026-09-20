# Specification: Validation Transparency

New capability. Cross-cutting visibility requirement agreed 2026-08-14. Explanation
payloads are produced per phase as typed fields; a single rendering phase (P11) turns
them into report copy.

## Requirements

### Requirement: Typed explanation fields on result objects

Every phase that changes statistical behavior MUST emit its explanation as TYPED fields on
its own result objects — never as dicts, free-form strings assembled in the renderer, or
`typing.Any`. The renderer MUST NOT recompute or infer any statistical fact.
(Registry: transversal visibility requirement; Phases: P2-P10 produce, P11 renders.)

#### Scenario: Renderer consumes, never derives

- GIVEN a report generator rendering a layer result
- WHEN it produces the explanation copy
- THEN every statistical fact it prints comes from a typed field on the result object

#### Scenario: Field survives without the renderer

- GIVEN a phase merged before P11
- WHEN its result object is inspected programmatically
- THEN the explanation fields are present even though no HTML renders them yet

### Requirement: Reports state the test that ran and its assumptions

Each layer report MUST state, in plain language: which test was run, its assumptions, the
return series it consumed, and the measured level of the gate (not an assumed level).
(Registry: transversal visibility; items 2, 20; Phase: P11.)

#### Scenario: Level is the measured one

- GIVEN a gate whose empirical level was measured by the harness
- WHEN its report section is rendered
- THEN the measured level is stated, and no nominal-only claim appears

### Requirement: Compound-null declaration

Every bar-permutation report MUST declare the COMPOUND null: a rejection means "there is
edge OR the bars are not exchangeable within the window". The declaration MUST be present
for Layer 2, Layer 4 and the monkey test.
(Registry: item 2 reporting requirement (b), R1, Romano-Tirlea 2022; Phase: P11.)

#### Scenario: Rejection is not overstated

- GIVEN a significant permutation p-value
- WHEN the verdict is rendered
- THEN the report states both branches of the compound null in plain language

### Requirement: Narrow-null scope statement for Layer 4

The Layer 4 report MUST state that its verdict certifies the NARROW null "these
parameters, chosen this way, have no edge" and NOT the full selection procedure, and MUST
point to Layer 2 as the layer that covers optimizer bias.
(Registry: item 2 reporting requirement (a); Phase: P11.)

#### Scenario: Scope is explicit

- GIVEN a Layer 4 PASS
- WHEN the report is read
- THEN it states what the verdict does not certify, and names Layer 2 as the complement

### Requirement: Autocorrelation check result is reported

The outcome of the autocorrelation pre-flight MUST appear in the layer report in all three
ladder tiers, including the clean case, as positive evidence of legality rather than mere
absence of a warning.
(Registry: item 13 decision 1; Phase: P11.)

#### Scenario: Clean check is visible

- GIVEN a series that passed the Ljung-Box pre-flight
- WHEN the layer report is rendered
- THEN it states that the check ran and passed, with its statistic

#### Scenario: Escalation is prominent

- GIVEN a run escalated to block permutation
- WHEN the report is rendered
- THEN the escalation and its reason are prominent, not buried in a log

### Requirement: Series-labelled and deflated metrics in reports

Scale-sensitive metrics MUST be rendered with their series label, and the Deflated Sharpe
Ratio (with its measured `N_eff`) MUST be rendered next to the raw Sharpe.
(Registry: item 20, improvements M1/M4; Phase: P11.)

#### Scenario: DSR sits beside raw Sharpe

- GIVEN an optimization result with a computed DSR
- WHEN the strategy report is rendered
- THEN raw Sharpe, DSR and the `N_eff` used are shown together

### Requirement: Summary reads as four gates plus one panel

The validation summary MUST present "4 formal gates + 1 descriptive consistency panel".
Layer 3 MUST render without a PASS/FAIL badge, and the overall verdict MUST NOT include
Layer 3 as a gate.
(Ratification decision 4; Registry: items 2 and 3; Phase: P11.)

#### Scenario: No badge on the panel

- GIVEN a rendered validation summary
- WHEN the Layer 3 section is inspected
- THEN it shows descriptive indicators and no PASS/FAIL badge

### Requirement: NOT_VALIDATABLE and reduced-evidence outcomes are explained

When a verdict is NOT_VALIDATABLE, or when replicate failures reduced the denominator, the
report MUST explain in plain language why, including the attempted and valid replicate
counts and the smallest attainable p-value.
(Registry: items 13 and 16; Phase: P11.)

#### Scenario: Sparse evidence is explained, not hidden

- GIVEN a run where 40% of replicates failed
- WHEN the report is rendered
- THEN it states the counts and that the attainable p-value floor rose accordingly

### Requirement: Standing limitations are surfaced

Reports MUST surface the standing limitations relevant to their content: the calibration
coverage caveat (promises verified only under the simulated nulls N1-N6), the
reproducibility break introduced by the execution-contract fix, and, where applicable,
the characterized distortion under non-exchangeable dynamics.
(Registry: R1, R4, R8; Phase: P11.)

#### Scenario: Coverage caveat present in the calibration report

- GIVEN a calibration report
- WHEN it is read
- THEN it states that the promises hold under the simulated nulls and may not hold under
  unrepresented market dynamics

### Requirement: P11 is coordinated with in-flight visualization work

P11 MUST NOT start before its scope is coordinated with the in-flight visualization work,
because the rendering phase is the single writer of the shared report generators.
(Ratification decision 3; proposal risk "P11 collides with in-flight report work";
Phase: P11.)

#### Scenario: Coordination precedes rendering

- GIVEN P11 is next in the wave order
- WHEN it is scheduled
- THEN the affected report generators and templates have been reconciled with the
  in-flight work first

## ADDED Requirements

### Requirement: Portfolio reports disclose scheme, universe, and composite null

Every portfolio report MUST state in plain language which `PermutationScheme` ran and
why, the fixed ex-ante universe (declared symbol list) with its as-of date, and the
composite-null caveat generalized to the panel: rejection means "there is edge OR bars
are not exchangeable within the window, across the declared universe."
(Registry: audit §8 visibility; Phase: slice 3, rendered with existing P11 work.)

#### Scenario: Scheme and universe are named

- GIVEN a rendered portfolio verdict
- WHEN the report is read
- THEN it names the permutation scheme, the joint-draw rationale if `TIME_ALIGNED_JOINT`
  ran, the universe symbol list, and its as-of date

### Requirement: Survivorship caveat is mandatory on every portfolio report

Every portfolio report MUST carry the survivorship-bias caveat (R2: the universe
reflects today's tickers, the bias is upward, and it is unfixable here), regardless of
the verdict.
(Ratification decision 3; Phase: slice 3.)

#### Scenario: Caveat present regardless of outcome

- GIVEN a portfolio verdict of either PASS or FAIL
- WHEN the report is rendered
- THEN the survivorship caveat text is present in both cases

### Requirement: Cost sensitivity and per-asset attribution are mandatory

Every portfolio report MUST show the transaction-cost sensitivity of the verdict and a
per-asset attribution breakdown, with series labels on every scale-sensitive statistic.
Concentration MUST be reported, never gated, in v1.
(Ratification decision 1; Registry: audit §8 visibility; Phase: slice 3.)

#### Scenario: Concentrated edge passes with attribution shown

- GIVEN an edge concentrated in 2-3 of N assets
- WHEN the portfolio report is rendered
- THEN the verdict is PASS and the per-asset attribution prominently shows the
  concentration

**Ratified design decision (2026-09-04, C2)**: concentration is reported, never gated, in v1.
The headline is the effective asset count `1/HHI` over absolute per-asset contribution
shares, with the top-3 share beneath it. Both are computed in the layer and are `None`,
rendered as N/A, when total attribution is zero. A concentration gate would need its own
calibration before adoption.
