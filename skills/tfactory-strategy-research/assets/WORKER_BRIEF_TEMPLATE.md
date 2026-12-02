# Worker brief: {topic}, {track}, stage {S#}

Paste this block into every delegated brief. Fill the braces; do not delete a rule.

## Task

- Idea and reason (from the pre-registration): {...}
- Stage to run, and the single deliverable: {S#; file or table}
- Stage exit criterion: {...}
- Already ruled out, do not repeat: {...}

## Read first

- `skills/tfactory-strategy-research/SKILL.md` (the loop and what is forbidden at this stage)
- `research/{topic}/RESEARCH_LOG.md` (standing rules, pre-registration, register)
- {pre-registration file, harness, prior logs}

## Hard rules (binding)

1. **Development symbols only**: {list}. Never fetch, load, plot or score a held-out symbol: {list}. Assert it in the loader.
2. **Gates are untouched**: `MIN_TRADES_PER_YEAR`, the pooled panel gate, alpha, the cost model, the null and the full grid searched inside every null replicate. If counts are short, stop and report.
3. **No per-asset tuning**: one rule and one grid for the whole universe.
4. **Edit surface**: only `research/{topic}/`. Changes to `src/` or `tests/` only if stated here, test first; throwaway probes in `.work/{topic}/`.
5. **No state-changing git**: no commit, push, restore, checkout, stash, reset or branch switch unless this brief says so.
6. **Pre-register before outcomes**: write the hypothesis, exact rule, frozen grid, null, falsifiers and reading rule to `{file}` before any return, P&L, win rate or p-value is computed. Stage A looks at trade counts only.
7. **Measure once**: no second run with a variation, no dropped asset, period or combo. Never hunt for a passing variant. Ideas go to a list of untested notes.
8. **Durable outputs**: scripts, logs, figures and tables under `research/{topic}/` (committed by the caller). Never `/tmp`.
   A run longer than a few minutes writes a RESUME note first and appends each replicate's result (or a progress counter) to disk. A wait loop never uses `pgrep -f` with a pattern that appears in its own command line.
9. **Reproducible**: fixed seeds recorded; every number traceable to a script and a log.
10. **Artifacts in English**, neutral register. Owner-facing pages in {owner language}, terms defined on first use.

## Stop and ask when

- A rule above would have to bend to finish the task
- A check fails (look-ahead, batch != single, price series not as declared, null not preserving what it claims)
- A framework defect is suspected: report evidence, do not patch

## Report back

| Section | Content |
|---|---|
| Ran | Commands and scripts executed, with log paths |
| Inferred | Statements not directly measured, marked as such |
| Numbers | Each falsifier or count with its value, threshold and PASS / FAIL; every per-trade mean next to the same rule's mean on shuffled bars; the detectable edge next to any FAIL |
| Register rows | Ready-to-append rows: date, track, what was measured, outcome-bearing yes/no, result |
| Deviations | Anything that differs from the pre-registration, or "none" |
| Untested notes | Ideas that came up, not acted on |
