# Nonogram Solver — line DP, probing, belief propagation, search

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/sudah-lah/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/sudah-lah/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

[Nonogram Solver on make.fun](https://make.fun/bounty/nonogram-solver-01-run-20261202)

One program, `main.ts` at the repository root, that solves a whole set of
10 nonograms (paint-by-numbers puzzles) in a single run. It reads
`/input/<id>/puzzle.txt` for each instance and writes
`/output/<id>/solution.txt` — one line per row of `#` / `.`, exactly the
puzzle's width per line. Node 22, built-ins only, no network, no clock,
no randomness: two runs on the same set write identical bytes.

## How it solves

1. **Exact line DP.** Each row/column is solved exactly by a
   forward/backward dynamic program over its block clues: for every cell
   it decides whether it can be filled, can be empty, must be one, or
   whether the line is already contradictory. Rows and columns are
   re-solved on a worklist until a fixed point.
2. **Full probing.** Every unknown cell is tried both ways; a value that
   contradicts forces the other (adopting the whole surviving trial
   grid), and cells both trials agree on are forced. Probing runs in
   passes until one moves nothing, with a sample phase first so puzzles
   it cannot help do not burn the budget.
3. **Belief propagation + decimation.** On puzzles where line solving
   and probing settle almost nothing (the 60–70 random planted grids),
   loopy BP computes each cell's posterior marginal from a weighted
   (log-domain) version of the line DP; the most confident cells are
   fixed a few hundred at a time. Every batch is verified with a capped
   probe and dropped if it contradicts, so the grid stays consistent.
4. **Search.** When the grid is small enough, depth-first search
   branches on a whole line — the row/column with the fewest consistent
   placements, most-majority-agreeing first — falling back to one-cell
   branching. The search budget is counted in deterministic work units
   (nodes / line solves), never wall-clock time, so the 60-second wall
   budget is met by work, not by the clock.

## Results on the practice set

| instance | size | result |
|----------|------|--------|
| i001–i004 | 17–30 a side | solved |
| i005–i006 | 40–49 a side | solved |
| i007–i010 | 60–69 a side | solved |

**10/10 solved, score 1,000,000, in ~11 s locally** (whole set, one run).
Two independently drawn fresh sets from the same generator scored 8/10
each, so the solver generalises beyond the practice set rather than
fitting it.

## Run it locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` is plain JavaScript in a `.ts` file (no TypeScript-only
syntax), so it runs as-is on Node 22. It reads `$MAKEFUN_INPUT_DIR`
(default `/input`) and `$MAKEFUN_OUTPUT_DIR` (default `/output`).

## Layout

- `main.ts` — the whole solver (line DP, propagation, probing, belief
  propagation, search, I/O). Nothing else is needed at run time.
- `LICENSE` — MIT.
- `.makefun/owner.json` — the payout wallet claim file.
