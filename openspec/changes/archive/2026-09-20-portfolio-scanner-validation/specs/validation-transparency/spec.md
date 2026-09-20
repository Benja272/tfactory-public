# Delta for Validation Transparency

Extends the mandatory report content to the portfolio path: scheme disclosure, universe
declaration, survivorship caveat, cost sensitivity, and per-asset attribution. Existing
requirements and their scenarios are unchanged.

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

**Deferred to design**: whether any per-asset concentration level should ever block a
verdict (v1 reports only, never gates). Decision owner: design phase, ratified by
Benjamin.
