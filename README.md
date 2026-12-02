# Nonogram Solver

Deterministic nonogram solver in a single file, stdlib only (Node 22, no
dependencies, no network). Built for the make.fun bounty "Build the best
nonogram solver, 2 December 2026".

## How it works

- **Exact line propagation:** for every row and column, a forward/backward
  dynamic program considers *all* placements consistent with the clue and
  the cells already known, and forces any cell all placements agree on.
- **Deterministic backtracking:** when propagation stalls, the first unknown
  cell (row-major) is tried filled first, then empty, with a fixed
  count-based node budget — no wall clock, no randomness — so two runs
  produce byte-identical output.
- **Best effort:** if a puzzle cannot be finished inside the budget, the
  partial grid is emitted with remaining cells left empty, so every line
  already determined still scores.

## Run

```sh
node main.ts                 # reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
node main.ts --input <dir> --output <dir>   # local testing
```

Input format: first line `width height`, then one clue line per row, then
one per column; a blank line means an empty clue. Output: one line per row,
`#` = filled, `.` = empty.

## Limits

- 10 instances (5x5 … 80x80), 60 s wall total, 1 CPU, 512 MB, no network.
- Single file, stdlib only. Repo under 1 MiB.
