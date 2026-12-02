# Nonogram Solver — CDCL SAT over a band-pruned automaton encoding

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/edanteuu/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/edanteuu/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Entry for the make.fun bounty
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202):
solve ten generated nonograms (15×15 up to 70×70) inside one 60-second
Node run. Every puzzle is worth 1,000 points when the output grid
satisfies all row and column clues exactly.

## Approach

Line solving alone settles almost nothing on the large puzzles (density
≈ 0.5, short blocks), so the solver is a CDCL SAT engine over an
automaton encoding of each line:

- **Encoding** — per line, automaton states G[j][i] ("first j blocks
  placed in [0,i), ending in a gap") and E[j][i] ("block j−1 ends
  exactly at i"), linked to cell variables by biconditional clauses.
  Unit propagation on this encoding forces exactly the cells exact line
  solving forces. States are **band-pruned**: block j can only start
  between its earliest and latest packed placements, which cuts the
  variable/clause count roughly 3×.
- **CDCL core** — 1UIP clause learning with recursive minimization,
  VSIDS over cell and E-state variables, phase saving seeded by
  placement-marginal statistics, Glucose-style LBD restarts, and LBD
  clause-database reduction. Clauses live in flat typed arrays; binary
  clauses propagate through implication lists.
- **Budgets** — a fixed pool of 55,000 conflicts for the set, spent
  smallest-area first (small puzzles finish in tens of conflicts; the
  40–50 tier needs ~12k), remainder split among the 60–70 tier with
  rollover. Budgets count conflicts, never wall time, so output is
  byte-identical across runs.
- **Fallback** — any puzzle the SAT budget cannot finish still gets a
  format-valid grid from exact line propagation plus a marginal fill,
  so every instance is always answered.

An exact DP line solver (forward/backward automaton DP) also ships in
the file: it drives the fallback, the placement statistics that seed
SAT phases, and a probing DFS kept for reference.

## Results (practice set)

| Puzzle | Size | Result |
|---|---|---|
| i001–i004 | 17–30 | solved |
| i005 | 44×43 | solved (~12k conflicts) |
| i006 | 49×40 | solved (~2k conflicts) |
| i007–i010 | 60–69 | budget-exhausted (fallback grid) |

Practice score 600,000 / 1,000,000. On a self-generated holdout set
mirroring the generator tiers (20×18 up to 70×64, densities 0.49–0.62,
line-solving alone unable to finish), the solver solved 5 of 7,
including a 62×65.

## Run

```
mkdir -p out
MAKEFUN_INPUT_DIR=<input-dir> MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `<input-dir>/<id>/puzzle.txt`, writes
`<output-dir>/<id>/solution.txt` (rows of `#` / `.`). Node ≥ 22,
standard library only, deterministic.
