# Carry Pair Ledger Specification

## Purpose

Vectorised pair ledger computing exact simple terms per unit notional, with realism costs. Slice 1, unit C. Applies no execution shift (see execution-contract).

## Requirements

### Requirement: Exact simple-term accounting identity

Per day the ledger MUST report funding, basis, fees and spread as typed fields in simple terms per unit notional, with `net = funding + basis - fees - spread`. Basis MUST be `(P1/P0 - 1) - (Q1/Q0 - 1)` (long leg minus short leg), not a log difference. Results MUST be typed objects.

#### Scenario: Toy-ledger oracle, open day

- GIVEN the toy path (path supplied as input): markets A, B, C with taker fees 0, 9e-5, 5e-4; planted half-spreads A 1e-4, B 2e-4, C 3e-4; holdings A +1 on days 14-39, B -1 on days 14-30, C -1 on days 31-39
- WHEN the open day (day 14) is computed
- THEN fee = 9e-5 (0.009%), spread = 3e-4, fills = 2, funding = +4e-4 (4 bp), basis = `e^0.001 - e^0.0012`

#### Scenario: Toy-ledger oracle, switch and close

- GIVEN the same toy path
- WHEN the switch day (day 31) and the close day (day 39) are computed
- THEN switch day: fee = 5.9e-4 (0.059%), spread = 5e-4, fills = 2, funding = 8e-4, basis = 0
- AND close day: fee = 5e-4 (0.05%), spread = 4e-4, fills = 2
- AND days 0-13 and the terminal flat row are all zero and not in market
- AND totals are fills 6, fees 1.18e-3, spread 1.2e-3, all rows checked at 1e-12

#### Scenario: Identity on every day

- GIVEN the toy ledger
- WHEN any day is inspected
- THEN `net` equals funding + basis - fees - spread within 1e-12

### Requirement: Mandatory per-fill spread

The ledger MUST require a spread input per market and day. Spread cost MUST equal fills x half-spread. Omitting the input MUST raise a typed error; zero MUST be an explicit choice, never a default.

#### Scenario: Spread value

- GIVEN 2 fills on a day and half-spread 0.0002
- WHEN the ledger runs
- THEN spread = 0.0004

#### Scenario: Missing spread

- GIVEN a call with no spread input
- WHEN the ledger runs
- THEN a typed error is raised

#### Scenario: Provenance reaches the result

- GIVEN a spread tagged `ESTIMATED`
- WHEN the ledger runs
- THEN the result exposes that tag

#### Scenario: Assumed spread is tagged

- GIVEN a spread the caller asserts (for example a uniform 2e-4, or zero in a parity test)
- WHEN the ledger runs
- THEN the spread series carries the `ASSUMED` tag and the result exposes it; an untagged assumption is not accepted

### Requirement: Time-varying taker fees

Fees MUST use the rate in force on the fill day, per venue.

#### Scenario: Fee change applies from the fill day

- GIVEN a rate change effective day 10 and a fill on day 10
- WHEN fees are computed
- THEN the new rate is used on that fill

### Requirement: Fee carry-forward over invalid days

Fills (and their fees and spread) falling on an invalid day MUST be carried forward to the next valid day of any kind (flat or positioned). Costs MUST NOT be booked backwards: costs with no later valid day MUST go to a terminal flat row appended after the last path day, which is always valid. Total fees, spread and fill counts MUST be conserved. A held market inside an exclusion window MUST be an invalid day.

#### Scenario: Conservation

- GIVEN a fill on an invalid day followed by a valid day (toy variant V1: B funding missing on day 14)
- WHEN the ledger runs
- THEN row 14 is invalid, the open fee, spread and fills appear on day 15, and totals equal the no-gap case

#### Scenario: Trailing costs go to the terminal row

- GIVEN market A's closes missing on days 38-39 (toy variant V2)
- WHEN the ledger runs
- THEN the close costs are booked on the terminal flat row, which becomes in-market, and no earlier row changes

#### Scenario: Carry lands on a flat day

- GIVEN C excluded on day 35 and the path goes flat from day 36 (toy variant V3)
- WHEN the ledger runs
- THEN the close costs are booked on day 36

#### Scenario: Exclusion window

- GIVEN a held market excluded on day 22
- WHEN the ledger runs
- THEN day 22 is invalid (funding, basis and net NaN; booked costs 0) and its fills are carried forward

#### Scenario: Fee step and uniform spread variants

- GIVEN B's fee steps to 1.9e-4 from day 31 (V4)
- WHEN the switch day is computed
- THEN the switch fee is 6.9e-4
- AND with a uniform half-spread of 2e-4 (V6) the open-day spread is 4e-4

#### Scenario: Holding outside a market's span

- GIVEN B's `end_day` is day 29 and the path holds B through day 30 (V5)
- WHEN the ledger runs
- THEN `MarketSpanError` is raised

### Requirement: Side-dependent hedge cost

Hedge cost MUST be a pure function of (side, paying or receiving).

#### Scenario: Same side, opposite funding direction

- GIVEN one side with paying and then receiving funding
- WHEN the cost is evaluated
- THEN the two costs follow the stated function and are independent of history

### Requirement: Single-leg parity with the panel kernel

With one leg and zero costs, the ledger price term for a LONG leg MUST equal the `net_bar_returns` price term at 1e-12. For a SHORT leg the kernel's log-space short is not an exact simple short, so parity is NOT claimed; instead the exact identity `bridged - kernel = ln(1 - (rho - 1)^2)` MUST hold at 1e-12, where `rho = P1/P0`. Fill counts MUST equal `abs(delta held)` per day after the attribution rule (a close into a flat day is booked on the last positioned day; open and switch fills on the first day of the new book), and in total including the terminal close: `sum |Delta held| + |held_T|`.

The pair basis (exact simple) MUST differ from the seed log-difference basis by exactly `(expm1(r_l) - r_l) - (expm1(r_h) - r_h)` per day (r = log leg return), at 1e-12. The valid bound is `|diff| <= max(r_l^2, r_h^2) / 2 * exp(max(r_l, r_h, 0))`. The leading-term form `abs(r_l^2 - r_h^2) / 2` MUST NOT be used as a bound (it is 0 when r_l = -r_h, where the true gap is nonzero).

#### Scenario: Long-leg parity

- GIVEN a single long leg with zero costs (spread tagged `ASSUMED`)
- WHEN compared with `net_bar_returns(np, decided, log_returns, 0.0)`
- THEN the bridged values match within 1e-12 and fills follow the attribution rule

#### Scenario: Short-leg identity

- GIVEN a single short leg with zero costs
- WHEN compared with the kernel
- THEN `bridged - kernel = ln(1 - (rho - 1)^2)` within 1e-12

#### Scenario: Basis versus the log difference

- GIVEN a pair with log leg returns r_l = 0.01 and r_h = -0.01
- WHEN the exact basis is compared with the log difference
- THEN the gap equals `(expm1(r_l) - r_l) - (expm1(r_h) - r_h)` (about 3.3e-7, nonzero) within 1e-12 and respects the bound above
