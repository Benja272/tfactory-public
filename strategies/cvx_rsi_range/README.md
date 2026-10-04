# CVX RSI Range

RSI range strategy used as the reference for panel validation.

## Panel validation status

The held-out panel run of 2026-10-01 (CVX, EOG, OXY, DVN, HAL, PSX, VLO, WMB; 2016-10-03 to
2026-10-01) is recorded in `PANEL_REDESIGN.md`, section "Held-out validation run (2026-10-01)".
The selected combo pooled 142 trades against a gate of 60 (2.37x).
Verdicts: L1 descriptive, L2 FAIL (p=0.89), L3 descriptive (pooled OOS -14.93%),
L4 FAIL (p=0.38). The strategy has sufficient trades and no demonstrated edge.
