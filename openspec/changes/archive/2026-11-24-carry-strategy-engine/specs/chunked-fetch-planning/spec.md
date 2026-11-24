# Chunked Fetch Planning Specification

## Purpose

Pure chunk planner plus a transport port, correct for exclusive and inclusive endpoints. Slice 1, unit E. No adapter ships; no network is touched by tests.

## Requirements

### Requirement: Overlapping chunk plan inside the window

The planner MUST produce chunks covering the window with overlap, each request inside the window, and each within the page limit.

#### Scenario: Plan bounds

- GIVEN a window and a page limit
- WHEN a plan is made
- THEN every request lies within [first - step, last + step/2] (rows outside the window are dropped at DataWindow admission) and no chunk exceeds the limit

### Requirement: Boundary completeness for both endpoint semantics

With a fake transport using exclusive endpoints and again with inclusive endpoints, over at least 10 chunks, the union of results MUST contain every settlement in the window, none lost at a chunk boundary.

#### Scenario: Exclusive endpoints

- GIVEN a fake transport with exclusive endpoints and a settlement on each boundary
- WHEN all chunks are fetched
- THEN no boundary settlement is missing

#### Scenario: Inclusive endpoints

- GIVEN a fake transport with inclusive endpoints
- WHEN all chunks are fetched
- THEN no boundary settlement is missing

### Requirement: Complete dedupe

Settlements returned by overlapping chunks MUST be deduplicated by stamp.

#### Scenario: Overlap duplicates

- GIVEN overlapping chunks returning the same stamps
- WHEN merged
- THEN each stamp appears once

### Requirement: Transport port is the only effect seam

The planner MUST call a port and MUST NOT perform I/O, sleep, or hold hard-coded dates.

#### Scenario: No network

- GIVEN the test suite
- WHEN it runs offline
- THEN every chunk test passes with the fake transport only

### Requirement: Page and duplicate integrity (added by gatekeeper, 2026-11-23, to match design.md)
The fetch layer SHALL raise `ChunkTruncationError` when a page comes back full (the venue may have truncated it), and
`ConflictingDuplicateError` when two rows share a stamp with unequal values; equal duplicates are de-duplicated.

#### Scenario: full page
- GIVEN a fake transport that returns exactly the page limit for a chunk
- WHEN the planner executes that chunk
- THEN `ChunkTruncationError` is raised

#### Scenario: conflicting duplicate
- GIVEN two rows with the same stamp and different rates across overlapping chunks
- WHEN the rows are merged
- THEN `ConflictingDuplicateError` is raised
