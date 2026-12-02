// Nonogram solver — stdlib only (node:fs, node:path), no network, no deps.
// Grader runs: node /bot/main.ts   (reads /input/<id>/puzzle.txt,
// writes /output/<id>/solution.txt). Local testing: --input <dir> --output <dir>.
// Fully deterministic: no wall clock, no Math.random, fixed iteration order,
// fixed search order (FILLED before EMPTY), count-based search budget.
//
// Method: exact per-line constraint propagation via forward/backward DP
// (every placement consistent with the clue + known cells is considered;
// a cell is forced when all consistent placements agree on it), then
// deterministic backtracking that branches on whole lines: the line with
// the fewest consistent placements is tried placement by placement, with
// a single-cell branch as fallback. A shared count-based node budget
// (never wall clock, never randomness) bounds total work, so two runs
// produce byte-identical output. If no complete solution is found inside
// the budget, an iterated placement-reconstruction fallback yields a grid
// whose rows are all valid placements, so at least half the lines score.
const fs = require('fs');
const path = require('path');

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic node budget for the backtracking search, shared by all
// instances in one run. Count-based (never time-based) so two runs are
// byte-identical, and shared so total work stays bounded. 1500 nodes at
// ~7-10 ms/node on large puzzles bounds the worst case well under the
// 60 s wall limit even on a slower single CPU.
const NODE_LIMIT = 1500;
// Max placements a line may have to be considered for line branching.
const PLACEMENT_CAP = 64;

// Scratch buffers reused across line solves (no allocation in hot loops).
function makeScratch(maxN, maxM) {
  return {
    canFill: new Uint8Array(maxN + 1),
    canEmpty: new Uint8Array(maxN + 1),
    bad: new Int32Array(maxN + 2),
    pref: new Int32Array((maxM + 1) * (maxN + 2)),
    F: new Uint8Array((maxN + 2) * (maxM + 1)),
    B: new Uint8Array((maxN + 2) * (maxM + 1)),
    cells: new Uint8Array(Math.max(maxN, 1)),
    cur: new Uint8Array(Math.max(maxN, 1)),
    out: new Uint8Array(Math.max(maxN, 1)),
  };
}

// Seeded PRNG (mulberry32). Deterministic; Math.random is never used.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Line solver.
// cells: Uint8Array of length n, values UNKNOWN/FILLED/EMPTY. Mutated in
// place: forced cells are written. S: scratch buffers from makeScratch.
// Returns {status, changed} where status is 0 = contradiction (clue cannot
// be satisfied by the known cells), 1 = no change, 2 = at least one cell
// forced. `changed` lists indices that were forced in this call.
// ---------------------------------------------------------------------------
function solveLine(n, clue, cells, S) {
  const m = clue.length;
  const changed = [];
  if (m === 0) {
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return { status: 0, changed };
      if (cells[i] === UNKNOWN) { cells[i] = EMPTY; changed.push(i); }
    }
    return { status: changed.length ? 2 : 1, changed };
  }

  // Padded length n+1: index n is a forced-empty sentinel cell, so a run
  // may end exactly at the last real cell with the sentinel as separator.
  const N = n + 1;
  const canFill = S.canFill;
  const canEmpty = S.canEmpty;
  for (let i = 0; i < n; i++) {
    canFill[i] = cells[i] !== EMPTY ? 1 : 0;
    canEmpty[i] = cells[i] !== FILLED ? 1 : 0;
  }
  canFill[n] = 0;
  canEmpty[n] = 1;

  // Prefix sums of "cannot be filled" for O(1) run-feasibility checks.
  const bad = S.bad;
  for (let i = 0; i < N; i++) bad[i + 1] = bad[i] + (canFill[i] ? 0 : 1);
  const runFillable = (s, len) => bad[s + len] - bad[s] === 0;

  const W2 = m + 1; // stride of the DP tables
  const F = S.F;
  const B = S.B;

  // F[i][j]: first i cells can be tiled by the first j runs, with cell i-1
  // empty (or i == 0) — i.e. position i is at a gap boundary.
  F[0] = 1;
  for (let i = 1; i <= N; i++) F[i * W2] = (F[(i - 1) * W2] && canEmpty[i - 1]) ? 1 : 0;
  for (let j = 1; j <= m; j++) {
    const len = clue[j - 1];
    for (let i = 0; i <= N; i++) {
      let v = 0;
      if (i > 0 && F[(i - 1) * W2 + j] && canEmpty[i - 1]) v = 1;
      else if (i - 1 - len >= 0) {
        const s = i - 1 - len;
        // Run j-1 occupies [s, i-2], cell i-1 is the separator empty.
        if (F[s * W2 + (j - 1)] && runFillable(s, len) && canEmpty[i - 1]) v = 1;
      }
      F[i * W2 + j] = v;
    }
  }
  if (!F[N * W2 + m]) return { status: 0, changed };

  // B[i][j]: suffix starting at i can be tiled by runs j..m-1, with cell
  // i-1 empty (or i == 0) — i.e. position i is at a gap boundary.
  B[N * W2 + m] = 1;
  for (let i = N - 1; i >= 0; i--) B[i * W2 + m] = (B[(i + 1) * W2 + m] && canEmpty[i]) ? 1 : 0;
  for (let j = m - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = N; i >= 0; i--) {
      let v = 0;
      if (i < N && B[(i + 1) * W2 + j] && canEmpty[i]) v = 1;
      else if (i + len <= n && runFillable(i, len) && canEmpty[i + len] && B[(i + len + 1) * W2 + (j + 1)]) v = 1;
      B[i * W2 + j] = v;
    }
  }

  // For each run j, prefix counts of valid starts s: F[s][j] and the run
  // [s, s+len) fillable and followed by an empty separator and a feasible
  // suffix. Then "cell p can be filled" is an O(1) range query per run.
  const pref = S.pref;
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    let acc = 0;
    const base = j * (n + 1);
    pref[base] = 0;
    for (let s = 0; s <= n - len; s++) {
      if (F[s * W2 + j] && runFillable(s, len) && canEmpty[s + len] && B[(s + len + 1) * W2 + (j + 1)]) acc++;
      pref[base + s + 1] = acc;
    }
    for (let s = n - len + 1; s <= n; s++) pref[base + s + 1] = acc;
  }

  for (let p = 0; p < n; p++) {
    if (cells[p] !== UNKNOWN) continue;
    let canBeFilled = 0;
    let canBeEmpty = 0;
    for (let j = 0; j < m && !canBeFilled; j++) {
      const len = clue[j];
      const base = j * (n + 1);
      const lo = Math.max(0, p - len + 1);
      const hi = Math.min(p, n - len);
      if (hi >= lo && pref[base + hi + 1] - pref[base + lo] > 0) canBeFilled = 1;
    }
    for (let j = 0; j <= m && !canBeEmpty; j++) {
      // Prefix of p+1 cells (cell p is the empty separator / trailing
      // empty) tiled by the first j runs, suffix from p+1 by the rest.
      // F[p+1][j] already implies cell p can be empty.
      if (F[(p + 1) * W2 + j] && B[(p + 1) * W2 + j]) canBeEmpty = 1;
    }
    if (!canBeFilled && !canBeEmpty) return { status: 0, changed };
    if (!canBeEmpty) { cells[p] = FILLED; changed.push(p); }
    else if (!canBeFilled) { cells[p] = EMPTY; changed.push(p); }
  }
  return { status: changed.length ? 2 : 1, changed };
}

// ---------------------------------------------------------------------------
// Enumerate every placement of a line consistent with the clue and the
// known cells, in deterministic (leftmost-first) order. A placement is a
// Uint8Array of FILLED/EMPTY of length n. Returns null when the count
// exceeds `cap` (too many to branch on), otherwise the placement list
// (possibly empty when the line is contradictory).
// ---------------------------------------------------------------------------
function linePlacements(n, clue, cells, cap) {
  const placements = [];
  const cur = new Uint8Array(n);
  const m = clue.length;
  // suf[j] = total length of runs j..m-1.
  const suf = new Int32Array(m + 1);
  for (let j = m - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j];

  function rec(j, pos) {
    if (placements.length > cap) return;
    // Cell pos-1 is the mandatory separator after the previous run
    // (absent when the previous run ended exactly at the line end).
    if (j > 0 && pos - 1 < n) {
      if (cells[pos - 1] === FILLED) return;
      cur[pos - 1] = EMPTY;
    }
    if (j === m) {
      for (let i = pos; i < n; i++) {
        if (cells[i] === FILLED) return;
        cur[i] = EMPTY;
      }
      placements.push(cur.slice());
      return;
    }
    const len = clue[j];
    // After this run: one separator + remaining runs + their separators.
    const lastStart = n - len - suf[j + 1] - (m - 1 - j);
    for (let s = pos; s <= lastStart; s++) {
      // Gap [pos, s) must be empty; a FILLED cell there ends the search.
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (cells[i] === FILLED) { ok = false; break; }
        cur[i] = EMPTY;
      }
      if (!ok) break;
      for (let i = s; i < s + len; i++) {
        if (cells[i] === EMPTY) { ok = false; break; }
      }
      if (!ok) {
        for (let i = pos; i < s; i++) cur[i] = 0;
        continue;
      }
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = 0;
      for (let i = pos; i < s; i++) cur[i] = 0;
      if (placements.length > cap) return;
      if (cells[s] === FILLED) break; // this run must cover s; later starts cannot
    }
  }
  rec(0, 0);
  return placements.length > cap ? null : placements;
}

// ---------------------------------------------------------------------------
// Propagation over the grid (queue of dirty lines). `initial` is an array
// of line ids to start from (null = all lines). Returns 'solved' |
// 'stalled' | 'contradiction'. Mutates grid in place. Lines are numbered
// 0..H-1 for rows, H..H+W-1 for columns.
// ---------------------------------------------------------------------------
function propagate(grid, W, H, rowClues, colClues, S, initial) {
  const total = H + W;
  const inQueue = new Uint8Array(total);
  const queue = [];
  const start = initial || null;
  if (start) {
    for (const id of start) {
      if (!inQueue[id]) { queue.push(id); inQueue[id] = 1; }
    }
  } else {
    for (let i = 0; i < total; i++) { queue.push(i); inQueue[i] = 1; }
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    inQueue[id] = 0;
    let n, clue;
    const cells = S.cells;
    if (id < H) {
      n = W;
      clue = rowClues[id];
      for (let x = 0; x < W; x++) cells[x] = grid[id * W + x];
    } else {
      n = H;
      clue = colClues[id - H];
      for (let y = 0; y < H; y++) cells[y] = grid[y * W + (id - H)];
    }
    const res = solveLine(n, clue, cells, S);
    if (res.status === 0) return 'contradiction';
    if (res.status === 2) {
      for (const p of res.changed) {
        if (id < H) {
          grid[id * W + p] = cells[p];
          const c = H + p;
          if (!inQueue[c]) { queue.push(c); inQueue[c] = 1; }
        } else {
          grid[p * W + (id - H)] = cells[p];
          const r = p;
          if (!inQueue[r]) { queue.push(r); inQueue[r] = 1; }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stalled';
  return 'solved';
}

// ---------------------------------------------------------------------------
// Deterministic backtracking search on top of propagation.
// Branching: the most constrained line (fewest unknown cells; its
// placements are enumerated, at most PLACEMENT_CAP) is tried placement by
// placement; if no line is enumerable within the cap, fall back to
// branching on the first unknown cell (FILLED first, then EMPTY).
// `initial` is the dirty-line list for propagation (null = all lines).
// Returns the solved grid, null (proven no solution), or 'abort' (node
// budget exhausted — caller falls back to the partial grid).
// ---------------------------------------------------------------------------
function search(grid, W, H, rowClues, colClues, S, budget, initial) {
  const r = propagate(grid, W, H, rowClues, colClues, S, initial || null);
  if (r === 'contradiction') return null;
  if (r === 'solved') return grid;
  if (budget.count >= budget.limit) return 'abort';
  budget.count++;

  const best = pickBranchLine(grid, W, H, rowClues, colClues, S);
  if (best) {
    for (const pl of best.placements) {
      const g2 = grid.slice();
      const dirty = applyPlacement(g2, W, H, best, pl);
      const res = search(g2, W, H, rowClues, colClues, S, budget, dirty);
      if (res === 'abort') return 'abort';
      if (res) return res;
    }
    return null;
  }

  // Fallback: branch on the first unknown cell.
  let idx = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) { idx = i; break; }
  }
  for (let v = FILLED; v <= EMPTY; v++) {
    const g2 = grid.slice();
    g2[idx] = v;
    const res = search(g2, W, H, rowClues, colClues, S, budget,
      [Math.floor(idx / W), H + (idx % W)]);
    if (res === 'abort') return 'abort';
    if (res) return res;
  }
  return null;
}

// Pick the branching line: among the lines with the fewest unknown cells
// (placements are bounded by 2^unknowns, so these are the most
// constrained), return the one with the fewest consistent placements
// (2..PLACEMENT_CAP), or null when none is enumerable within the cap.
function pickBranchLine(grid, W, H, rowClues, colClues, S) {
  const cands = [];
  const cells = S.cells;
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) u++;
    if (u > 0) cands.push({ isRow: true, idx: y, unknowns: u });
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
    if (u > 0) cands.push({ isRow: false, idx: x, unknowns: u });
  }
  cands.sort((a, b) => a.unknowns - b.unknowns);
  let best = null;
  const tried = Math.min(cands.length, 12);
  for (let k = 0; k < tried; k++) {
    const c = cands[k];
    const n = c.isRow ? W : H;
    const clue = c.isRow ? rowClues[c.idx] : colClues[c.idx];
    if (c.isRow) {
      for (let x = 0; x < W; x++) cells[x] = grid[c.idx * W + x];
    } else {
      for (let y = 0; y < H; y++) cells[y] = grid[y * W + c.idx];
    }
    const pls = linePlacements(n, clue, cells, PLACEMENT_CAP);
    if (!pls || pls.length < 2) continue;
    if (!best || pls.length < best.placements.length) {
      best = { isRow: c.isRow, idx: c.idx, placements: pls };
      if (pls.length === 2) break;
    }
  }
  return best;
}

// Apply a placement to a grid copy's line. Returns the dirty-line list
// (the line itself plus every crossing line whose cell changed).
function applyPlacement(g2, W, H, best, pl) {
  const dirty = [];
  if (best.isRow) {
    dirty.push(best.idx);
    for (let x = 0; x < W; x++) {
      if (g2[best.idx * W + x] === UNKNOWN) {
        g2[best.idx * W + x] = pl[x];
        dirty.push(H + x);
      }
    }
  } else {
    dirty.push(H + best.idx);
    for (let y = 0; y < H; y++) {
      if (g2[y * W + best.idx] === UNKNOWN) {
        g2[y * W + best.idx] = pl[y];
        dirty.push(y);
      }
    }
  }
  return dirty;
}

function solvePuzzle(W, H, rowClues, colClues, budget) {
  if (W <= 0 || H <= 0) return new Uint8Array(0);
  let maxM = 0;
  for (const c of rowClues) maxM = Math.max(maxM, c.length);
  for (const c of colClues) maxM = Math.max(maxM, c.length);
  const S = makeScratch(Math.max(W, H), Math.max(maxM, 1));
  const grid = new Uint8Array(W * H);
  const b = budget || { count: 0, limit: NODE_LIMIT };
  const res = search(grid, W, H, rowClues, colClues, S, b);
  if (res && res !== 'abort') return res;
  // No complete solution found within the budget (or none exists):
  // fall back to iterated placement reconstruction, which always yields
  // a grid whose rows (or columns) are all valid placements.
  const fb = fallbackGrid(grid, W, H, rowClues, colClues, S);
  const out = new Uint8Array(W * H);
  for (let i = 0; i < out.length; i++) out[i] = fb[i] === 1 ? FILLED : EMPTY;
  return out;
}

// ---------------------------------------------------------------------------
// Fallback for puzzles the systematic search cannot finish: iterated
// placement reconstruction. Every round rewrites each column, then each
// row, with a valid placement biased toward the current grid (seeded PRNG,
// deterministic). The best grid seen (most satisfied lines) is kept, so
// the result always has at least max(W, H) satisfied lines.
// `partial` is the propagation partial grid (UNKNOWN/FILLED/EMPTY); its
// known cells are respected as constraints. Returns bits (0/1).
// ---------------------------------------------------------------------------
function lineMatches(grid, off, stride, n, clue) {
  let run = 0, ri = 0;
  for (let i = 0; i <= n; i++) {
    const b = i < n ? grid[off + i * stride] : 0;
    if (b === 1) run++;
    else if (run) {
      if (ri >= clue.length || clue[ri] !== run) return false;
      ri++; run = 0;
    }
  }
  return ri === clue.length;
}

function countSatisfiedLines(grid, W, H, rowClues, colClues) {
  let ok = 0;
  for (let y = 0; y < H; y++) if (lineMatches(grid, y * W, 1, W, rowClues[y])) ok++;
  for (let x = 0; x < W; x++) if (lineMatches(grid, x, W, H, colClues[x])) ok++;
  return ok;
}

// Reconstruct ONE valid placement for a line, biased toward `cur` bits.
// known: Uint8Array(n) of UNKNOWN/FILLED/EMPTY constraints; cur:
// Uint8Array(n) of 0/1 current bits. Returns S.out (FILLED/EMPTY) or null.
function reconstructPlacement(n, clue, known, cur, rand, S) {
  const m = clue.length;
  if (m === 0) {
    for (let i = 0; i < n; i++) if (known[i] === FILLED) return null;
    const out = S.out;
    for (let i = 0; i < n; i++) out[i] = EMPTY;
    return out;
  }
  const N = n + 1;
  const canFill = S.canFill;
  const canEmpty = S.canEmpty;
  for (let i = 0; i < n; i++) {
    canFill[i] = known[i] !== EMPTY ? 1 : 0;
    canEmpty[i] = known[i] !== FILLED ? 1 : 0;
  }
  canFill[n] = 0;
  canEmpty[n] = 1;
  const bad = S.bad;
  for (let i = 0; i < N; i++) bad[i + 1] = bad[i] + (canFill[i] ? 0 : 1);
  const runFillable = (s, len) => bad[s + len] - bad[s] === 0;
  const W2 = m + 1;
  const F = S.F;
  F[0] = 1;
  for (let i = 1; i <= N; i++) F[i * W2] = (F[(i - 1) * W2] && canEmpty[i - 1]) ? 1 : 0;
  for (let j = 1; j <= m; j++) {
    const len = clue[j - 1];
    for (let i = 0; i <= N; i++) {
      let v = 0;
      if (i > 0 && F[(i - 1) * W2 + j] && canEmpty[i - 1]) v = 1;
      else if (i - 1 - len >= 0) {
        const s = i - 1 - len;
        if (F[s * W2 + (j - 1)] && runFillable(s, len) && canEmpty[i - 1]) v = 1;
      }
      F[i * W2 + j] = v;
    }
  }
  if (!F[N * W2 + m]) return null;
  const out = S.out;
  let i = N, j = m;
  while (i > 0) {
    const len = clue[j - 1];
    const canA = F[(i - 1) * W2 + j] && canEmpty[i - 1];
    let canB = false;
    if (j > 0 && i - 1 - len >= 0) {
      const s = i - 1 - len;
      canB = !!F[s * W2 + (j - 1)] && runFillable(s, len) && canEmpty[i - 1];
    }
    if (!canA && !canB) return null;
    let pickB;
    if (canA && canB) {
      let scoreA = cur[i - 1] === 0 ? 1 : 0;
      let scoreB = cur[i - 1] === 0 ? 1 : 0;
      const s = i - 1 - len;
      for (let k = s; k < s + len; k++) if (cur[k] === 1) scoreB++;
      if (scoreA === scoreB) pickB = rand() < 0.5;
      else pickB = scoreB > scoreA;
    } else pickB = canB;
    if (pickB) {
      const s = i - 1 - len;
      for (let k = s; k < s + len; k++) out[k] = FILLED;
      out[i - 1] = EMPTY;
      i = s; j--;
    } else {
      out[i - 1] = EMPTY;
      i--;
    }
  }
  return out;
}

function fallbackGrid(partial, W, H, rowClues, colClues, S) {
  const rand = mulberry32((0x9E3779B9 ^ (W * 131 + H * 17)) >>> 0);
  const grid = new Uint8Array(W * H);
  for (let i = 0; i < grid.length; i++) {
    grid[i] = partial[i] === UNKNOWN ? (rand() < 0.5 ? 1 : 0) : (partial[i] === FILLED ? 1 : 0);
  }
  const ROUNDS = 40;
  let best = grid.slice();
  let bestOk = countSatisfiedLines(grid, W, H, rowClues, colClues);
  const known = S.cells;
  const cur = S.cur;
  for (let r = 0; r < ROUNDS; r++) {
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { known[y] = partial[y * W + x]; cur[y] = grid[y * W + x]; }
      const pl = reconstructPlacement(H, colClues[x], known, cur, rand, S);
      if (!pl) continue;
      for (let y = 0; y < H; y++) grid[y * W + x] = pl[y] === FILLED ? 1 : 0;
    }
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { known[x] = partial[y * W + x]; cur[x] = grid[y * W + x]; }
      const pl = reconstructPlacement(W, rowClues[y], known, cur, rand, S);
      if (!pl) continue;
      for (let x = 0; x < W; x++) grid[y * W + x] = pl[x] === FILLED ? 1 : 0;
    }
    const ok = countSatisfiedLines(grid, W, H, rowClues, colClues);
    if (ok > bestOk) { bestOk = ok; best = grid.slice(); }
    if (ok === W + H) break;
  }
  return best;
}

// ---------------------------------------------------------------------------
// Parsing.
// puzzle.txt: line 1 "width height", then H row-clue lines, then W
// column-clue lines. A blank line means an empty clue (no runs).
// ---------------------------------------------------------------------------
function parseClue(line) {
  const t = line.trim();
  if (t === '') return [];
  return t.split(/\s+/).map(Number).filter((v) => Number.isFinite(v) && v > 0);
}

function parsePuzzle(text) {
  const lines = text.split('\n').map((l) => (l.endsWith('\r') ? l.slice(0, -1) : l));
  const first = (lines[0] || '').trim().split(/\s+/).map(Number);
  const W = first[0] || 0;
  const H = first[1] || 0;
  const rowClues = [];
  const colClues = [];
  for (let y = 0; y < H; y++) rowClues.push(parseClue(lines[1 + y] || ''));
  for (let x = 0; x < W; x++) colClues.push(parseClue(lines[1 + H + x] || ''));
  return { W, H, rowClues, colClues };
}

function gridToText(grid, W, H) {
  let out = '';
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) out += grid[y * W + x] === FILLED ? '#' : '.';
    out += '\n';
  }
  return out;
}

function parseArgs(argv) {
  let inputDir = '/input';
  let outputDir = '/output';
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--input' && i + 1 < argv.length) inputDir = argv[++i];
    else if (argv[i] === '--output' && i + 1 < argv.length) outputDir = argv[++i];
  }
  return { inputDir, outputDir };
}

function main() {
  const { inputDir, outputDir } = parseArgs(process.argv.slice(2));
  let ids;
  try {
    ids = fs.readdirSync(inputDir, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name)
      .sort();
  } catch (e) {
    return; // No readable input directory: nothing to solve.
  }
  // One shared node budget for the whole run: total work stays bounded
  // no matter how many instances are hard (deterministic, count-based).
  const budget = { count: 0, limit: NODE_LIMIT };
  for (const id of ids) {
    const puzzlePath = path.join(inputDir, id, 'puzzle.txt');
    let text;
    try {
      text = fs.readFileSync(puzzlePath, 'utf8');
    } catch (e) {
      continue; // No puzzle file for this instance: skip it.
    }
    const { W, H, rowClues, colClues } = parsePuzzle(text);
    const grid = solvePuzzle(W, H, rowClues, colClues, budget);
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, 'solution.txt'), gridToText(grid, W, H), 'utf8');
  }
}

if (require.main === module) main();

module.exports = { solveLine, solvePuzzle, parsePuzzle, parseClue, gridToText, linePlacements, propagate, makeScratch, reconstructPlacement, fallbackGrid, UNKNOWN, FILLED, EMPTY, NODE_LIMIT, PLACEMENT_CAP };
