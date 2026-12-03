// Nonogram solver — exact line DP propagation + deterministic DFS search.
//
// Strategy (written from scratch for this bounty):
//   1. Exact per-line solver: forward/backward dynamic programming over a
//      line's block clues decides, for every cell, whether it can be filled,
//      can be empty, must be one of them, or whether the line is already
//      contradictory. This is exact for a single line, not a heuristic.
//   2. Propagation: rows and columns are re-solved on a worklist until no
//      line forces any new cell (fixed point).
//   3. Search: when propagation stalls with unknown cells left, branch
//      on a whole line — the row or column with the fewest consistent
//      placements — trying each placement most-majority-agreeing first.
//      Fixing an entire line at once forces far more than guessing one
//      cell. If no line has few enough placements, fall back to guessing
//      one cell of the most constrained line, filled first (planted
//      densities are >= ~0.49). On large puzzles, where line solving and
//      probing settle almost nothing, belief propagation with decimation
//      runs first: weighted line-DP marginals fix the most confident
//      cells a few hundred at a time until the grid is small enough for
//      probing and search to finish. BP is capped per attempt (a small
//      work sub-budget, two attempts at most) so the exact search that
//      follows it still has most of the line-solve budget left: on the
//      failing large puzzles the old code let two uncapped BP attempts
//      plus their probe verifications eat the whole 100k line-solve
//      budget before the search ever ran a node. The search budget is counted in
//      deterministic work units (nodes / line solves), never wall-clock
//      time, so two runs always write identical bytes.
//   4. Fallback: if the budget runs out, the remaining unknown cells are
//      written as empty, so every instance is still answered in the
//      required format (a wrong grid scores 0, an unanswered one also
//      scores 0 but additionally forfeits any reward).
//
// Input:  /input/<id>/puzzle.txt  (or $MAKEFUN_INPUT_DIR/<id>/puzzle.txt)
//   line 1: "<width> <height>", then <height> row clues, then <width>
//   column clues; a clue is space-separated block lengths, "0" = no blocks.
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), one line per
//   row of '#' / '.', exactly <width> cells each.
// Runtime: Node 22, built-ins only, no network, no clock, no randomness.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------------------------------------------------------------------------
// Line solving by forward/backward DP.
// pref[i][j] = the first j blocks fit inside cells [0, i) with no block
//   spilling past cell i-1 (cells outside blocks in the prefix are empty).
// suff[i][j] = blocks j..k-1 fit inside cells [i, n).
// A cell can be filled iff some block can cover it with a fitting prefix
// before it and a fitting suffix after it; it can be empty iff some split
// of the blocks puts it between two finished blocks.
// Returns null on contradiction, else an Int8Array of forced values where
// -1 means "still ambiguous in this line alone".
// ---------------------------------------------------------------------------
// Scratch buffers reused by every solveLine call (single-threaded, and
// solveLine is never re-entered): this avoids allocating four arrays per
// line solve, which dominated the solver's runtime.
const scratch = {
  preF: new Int32Array(256),
  preE: new Int32Array(256),
  pref: new Uint8Array(256 * 64),
  suff: new Uint8Array(256 * 64),
};
function growScratch(n, k) {
  if (scratch.preF.length < n + 1) {
    scratch.preF = new Int32Array(n + 1);
    scratch.preE = new Int32Array(n + 1);
  }
  const need = (n + 1) * (k + 1);
  if (scratch.pref.length < need) {
    scratch.pref = new Uint8Array(need);
    scratch.suff = new Uint8Array(need);
  }
}

function solveLine(known, clue) {
  const n = known.length;
  const k = clue.length;
  growScratch(n, k);
  // Prefix sums of known-filled / known-empty for O(1) segment checks.
  const preF = scratch.preF;
  const preE = scratch.preE;
  for (let i = 0; i < n; i++) {
    preF[i + 1] = preF[i] + (known[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => preF[b] - preF[a] === 0; // cells [a,b) hold no FILLED
  const noEmpty = (a, b) => preE[b] - preE[a] === 0; // cells [a,b) hold no EMPTY

  const W = k + 1;
  const pref = scratch.pref;
  const suff = scratch.suff;
  pref.fill(0, 0, (n + 1) * W);
  suff.fill(0, 0, (n + 1) * W);
  const at = (t, i, j) => t[i * W + j];
  const set = (t, i, j, v) => { t[i * W + j] = v; };

  set(pref, 0, 0, 1);
  for (let i = 1; i <= n; i++) {
    if (at(pref, i - 1, 0) && known[i - 1] !== FILLED) set(pref, i, 0, 1);
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (at(pref, i - 1, j) && known[i - 1] !== FILLED) ok = 1;
      const len = clue[j - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (at(pref, s, 0)) ok = 1;
        } else if (s >= 1 && known[s - 1] !== FILLED && at(pref, s - 1, j - 1)) {
          ok = 1;
        }
      }
      if (ok) set(pref, i, j, 1);
    }
  }
  set(suff, n, k, 1);
  for (let i = n - 1; i >= 0; i--) {
    if (at(suff, i + 1, k) && known[i] !== FILLED) set(suff, i, k, 1);
    for (let j = k - 1; j >= 0; j--) {
      let ok = 0;
      if (known[i] !== FILLED && at(suff, i + 1, j)) ok = 1;
      const len = clue[j];
      const e = i + len;
      if (e <= n && noEmpty(i, e)) {
        if (j === k - 1) {
          if (at(suff, e, k)) ok = 1;
        } else if (e < n && known[e] !== FILLED && at(suff, e + 1, j + 1)) {
          ok = 1;
        }
      }
      if (ok) set(suff, i, j, 1);
    }
  }
  if (!at(pref, n, k)) return null;

  const out = new Int8Array(n);
  for (let c = 0; c < n; c++) {
    let canEmpty = 0;
    let canFilled = 0;
    if (known[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (at(pref, c, j) && at(suff, c + 1, j)) { canEmpty = 1; break; }
      }
    }
    if (known[c] !== EMPTY) {
      for (let j = 0; j < k; j++) {
        const len = clue[j];
        const lo = Math.max(0, c - len + 1);
        const hi = Math.min(c, n - len);
        for (let s = lo; s <= hi; s++) {
          if (!noEmpty(s, s + len)) continue;
          const before = j === 0
            ? at(pref, s, 0)
            : (s >= 1 && known[s - 1] !== FILLED && at(pref, s - 1, j));
          if (!before) continue;
          const e = s + len;
          const after = j === k - 1
            ? at(suff, e, k)
            : (e < n && known[e] !== FILLED && at(suff, e + 1, j + 1));
          if (after) { canFilled = 1; break; }
        }
        if (canFilled) break;
      }
    }
    if (!canEmpty && !canFilled) return null;
    out[c] = canFilled && !canEmpty ? FILLED : (!canFilled && canEmpty ? EMPTY : UNKNOWN);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Puzzle state + propagation.
// ---------------------------------------------------------------------------
class Puzzle {
  constructor(width, height, rows, cols) {
    this.width = width;
    this.height = height;
    this.rows = rows;
    this.cols = cols;
    this.grid = new Int8Array(width * height).fill(UNKNOWN);
    this.lineSolves = 0;
  }
  clone() {
    const p = new Puzzle(this.width, this.height, this.rows, this.cols);
    p.grid.set(this.grid);
    // The BP posterior is read-only after decimation, so clones
    // share the same array: the DFS keeps ordering placements by
    // it at every depth.
    p.post = this.post;
    // lineSolves is NOT copied: each clone's own solves are counted
    // separately, so a trial never re-counts its parent's work.
    return p;
  }
  // Propagate to a fixed point. Returns 'solved' | 'stuck' | 'contradiction'.
  // dirtyRows/dirtyCols seed the worklist: when only a few cells changed
  // (a trial, a branch), only their lines and the lines they touch are
  // re-solved, which makes probing trials cheap. With no arguments every
  // line starts dirty.
  propagate(dirtyRows = null, dirtyCols = null) {
    const { width: W, height: H } = this;
    const rowQ = new Uint8Array(H);
    const colQ = new Uint8Array(W);
    const rowQueue = [];
    const colQueue = [];
    for (let r = 0; r < H; r++) {
      if (dirtyRows === null || dirtyRows[r]) { rowQ[r] = 1; rowQueue.push(r); }
    }
    for (let c = 0; c < W; c++) {
      if (dirtyCols === null || dirtyCols[c]) { colQ[c] = 1; colQueue.push(c); }
    }
    const line = new Int8Array(Math.max(W, H));
    let unknown = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) unknown++;
    while (rowQueue.length > 0 || colQueue.length > 0) {
      while (rowQueue.length > 0) {
        const r = rowQueue.pop();
        rowQ[r] = 0;
        const base = r * W;
        for (let c = 0; c < W; c++) line[c] = this.grid[base + c];
        this.lineSolves++;
        const solved = solveLine(line.subarray(0, W), this.rows[r]);
        if (solved === null) return 'contradiction';
        for (let c = 0; c < W; c++) {
          const v = solved[c];
          if (v !== UNKNOWN && this.grid[base + c] === UNKNOWN) {
            this.grid[base + c] = v;
            unknown--;
            if (!colQ[c]) { colQ[c] = 1; colQueue.push(c); }
          }
        }
      }
      while (colQueue.length > 0) {
        const c = colQueue.pop();
        colQ[c] = 0;
        for (let r = 0; r < H; r++) line[r] = this.grid[r * W + c];
        this.lineSolves++;
        const solved = solveLine(line.subarray(0, H), this.cols[c]);
        if (solved === null) return 'contradiction';
        for (let r = 0; r < H; r++) {
          const v = solved[r];
          if (v !== UNKNOWN && this.grid[r * W + c] === UNKNOWN) {
            this.grid[r * W + c] = v;
            unknown--;
            if (!rowQ[r]) { rowQ[r] = 1; rowQueue.push(r); }
          }
        }
      }
    }
    return unknown === 0 ? 'solved' : 'stuck';
  }
  isSolved() {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return false;
    return true;
  }
}

// Deterministic work budget: counts DFS nodes and line solves so the
// search never depends on the clock. The budget is per puzzle (reset for
// each instance) so one hard puzzle can never starve the rest of the set;
// the per-puzzle caps are sized by the puzzle so the whole set stays
// well inside the 60 s wall budget.
const budget = { nodes: 0, lineSolves: 0, maxNodes: 0, maxLineSolves: 0, maxDepth: 0, branchTotal: 0, branchN: 0 };
function resetBudget(cells) {
  budget.nodes = 0;
  budget.lineSolves = 0;
  budget.maxDepth = 0;
  budget.branchTotal = 0;
  budget.branchN = 0;
  // Medium puzzles get a generous exact-search budget; large puzzles
  // (where exact search cannot finish anyway) get a small one so the
  // remaining budget is spent on the local-search fallback instead.
  if (cells <= 2600) {
    budget.maxNodes = 4000 + cells * 4;
    budget.maxLineSolves = 40000 + cells * 60;
  } else {
    // Large puzzles: the search needs real room too. The old 1500-node
    // cap was never the binding limit (line solves ran out first), but
    // once BP stops eating the budget the node cap must not be the wall
    // that stops a search that is making progress. With dirty
    // propagation and capped line enumeration each node is far
    // cheaper now, so the node cap rises to match: the line-solve
    // budget, not the node count, is what bounds the wall time.
    budget.maxNodes = 8000;
    budget.maxLineSolves = 100000;
  }
}
function budgetLeft() {
  return budget.nodes < budget.maxNodes && budget.lineSolves < budget.maxLineSolves;
}
const DEBUG = process.env.MAKEFUN_DEBUG === '1';

// Pick the branching cell: the unknown cell in the row or column with the
// fewest unknown cells (most constrained line first). Ties break by the
// smallest row, then column, so the choice is fully deterministic.
function pickCell(p) {
  const { width: W, height: H } = p;
  let bestIdx = -1;
  let bestCount = Infinity;
  for (let r = 0; r < H; r++) {
    let cnt = 0;
    let first = -1;
    for (let c = 0; c < W; c++) {
      if (p.grid[r * W + c] === UNKNOWN) { cnt++; if (first < 0) first = r * W + c; }
    }
    if (cnt > 0 && cnt < bestCount) { bestCount = cnt; bestIdx = first; }
  }
  for (let c = 0; c < W; c++) {
    let cnt = 0;
    let first = -1;
    for (let r = 0; r < H; r++) {
      if (p.grid[r * W + c] === UNKNOWN) { cnt++; if (first < 0) first = r * W + c; }
    }
    if (cnt > 0 && cnt < bestCount) { bestCount = cnt; bestIdx = first; }
  }
  return bestIdx;
}

function search(p, depth = 0, dirty = null) {
  budget.nodes++;
  if (depth > budget.maxDepth) budget.maxDepth = depth;
  // A child clone differs from its parent only in the branched line
  // (or the single branched cell), and the parent grid was already at
  // a propagation fixed point, so only the lines touching a changed
  // cell can force anything new. Re-solving every line at every node
  // (~130 line solves a node on a 60-70 puzzle) was the largest
  // single cost in the search; dirty propagation re-solves only
  // what can change. The root call passes no dirty set and still
  // propagates the whole grid.
  const status = dirty ? p.propagate(dirty.rows, dirty.cols) : p.propagate();
  budget.lineSolves += p.lineSolves;
  p.lineSolves = 0;
  if (status === 'solved') return p;
  if (status === 'contradiction') return null;
  if (!budgetLeft()) return null;
  // Full probing at the root stuck node: try every unknown cell both
  // ways; a contradicting value forces the other (adopting the whole
  // surviving trial grid), and cells both trials agree on are forced.
  // Probing is aborted early when a chunk of cells forces nothing, so
  // puzzles it cannot help (large, weakly constrained ones) do not
  // burn the budget. Returns a solved puzzle, null on contradiction,
  // or the (possibly much smaller) stuck puzzle.
  if (depth === 0) {
    const before = countUnknown(p);
    // On large puzzles probing is (almost always) useless, so cap its
    // work: the sample phase still runs and may force a little, but
    // full passes must not eat the budget BP and search need.
    const probeCap = p.width * p.height > 2600 ? 6000 : Infinity;
    const pr = probeRoot(p, probeCap);
    if (pr === null) return null;
    if (DEBUG) {
      process.stderr.write(`probe: unknown ${before} -> ${countUnknown(p)} solved=${pr.solved !== null} lineSolves=${budget.lineSolves}\n`);
    }
    if (pr.solved !== null) return pr.solved;
    if (pr.changed) {
      const st = p.propagate();
      budget.lineSolves += p.lineSolves;
      p.lineSolves = 0;
      if (st === 'solved') return p;
      if (st === 'contradiction') return null;
      if (!budgetLeft()) return null;
    }
    // When propagation and probing stall with a large unknown core,
    // run belief propagation + decimation to shrink the grid, then
    // probe once more on the reduced grid; a second BP pass on the
    // reduced grid can shrink it further. The second pass is the
    // recovery path: a BP pass whose final probe contradicted loses
    // its progress, while a second pass from the reduced grid
    // cascades further. Each attempt is capped (BP 20k, probe 8k)
    // so the two together cost at most ~56k line solves and the
    // exact search still gets the rest — the old uncapped version
    // let two attempts eat the whole 100k before the search ran
    // a node.
    if (countUnknown(p) > 400) {
      for (let attempt = 0; attempt < 2; attempt++) {
        const attemptStart = p.grid.slice();
        // The 0.999 threshold (raised from 0.995): at 0.995 the
        // confident tail still held wrong cells often enough to
        // poison whole BP attempts — the per-round probe could not
        // always tell a batch with one wrong cell from a good one,
        // and the probe after the attempt then threw the whole
        // attempt away. 0.999 fixes fewer cells a round but each
        // one is far safer, and the cheaper DFS now handles the
        // larger core that is left. (A two-tier variant — second
        // attempt at 0.995 with small batches — was tried and
        // reverted: it poisoned G3 i008, which the 0.999 version
        // solves, so both attempts stay at 0.999.)
        const bp = bpDecimate(p, 0.999);
        if (bp !== null) return bp;
        budget.lineSolves += p.lineSolves;
        p.lineSolves = 0;
        if (!budgetLeft()) return null;
        const pr2 = probeRoot(p, 8000);
        if (pr2 === null) {
          p.grid.set(attemptStart);
          p.propagate();
          budget.lineSolves += p.lineSolves;
          p.lineSolves = 0;
          break;
        }
        if (DEBUG) {
          process.stderr.write(`probe2: unknown ${countUnknown(p)} solved=${pr2.solved !== null}\n`);
        }
        if (pr2.solved !== null) return pr2.solved;
        if (pr2.changed) {
          const st = p.propagate();
          budget.lineSolves += p.lineSolves;
          p.lineSolves = 0;
          if (st === 'solved') return p;
          if (st === 'contradiction') {
            p.grid.set(attemptStart);
            p.propagate();
            budget.lineSolves += p.lineSolves;
            p.lineSolves = 0;
            break;
          }
          if (!budgetLeft()) return null;
        }
        if (countUnknown(p) <= 400) break;
      }
    }
  }
  // Branch on a whole line: pick the row/column with the fewest
  // consistent placements and try each placement in turn. Fixing an
  // entire line at once forces far more than guessing one cell, which
  // is what makes large random grids tractable. Placements are tried
  // most-majority-agreeing first (the placement agreeing with the most
  // other placements on each cell), ties by generation order.
  const branch = pickLineBranch(p);
  if (branch !== null) {
    const { isRow, index, placements } = branch;
    for (const placement of placements) {
      const child = p.clone();
      let dirty;
      if (isRow) {
        // Only the columns holding a cell this placement newly
        // fixes can force anything; the branched row itself is
        // fully fixed by the placement and needs no re-solving.
        const dc = new Uint8Array(p.width);
        const dr = new Uint8Array(p.height);
        for (let c = 0; c < p.width; c++) {
          if (p.grid[index * p.width + c] === UNKNOWN) dc[c] = 1;
          child.grid[index * p.width + c] = placement[c];
        }
        dirty = { rows: dr, cols: dc };
      } else {
        const dr = new Uint8Array(p.height);
        const dc = new Uint8Array(p.width);
        for (let r = 0; r < p.height; r++) {
          if (p.grid[r * p.width + index] === UNKNOWN) dr[r] = 1;
          child.grid[r * p.width + index] = placement[r];
        }
        dirty = { rows: dr, cols: dc };
      }
      const found = search(child, depth + 1, dirty);
      if (found !== null) return found;
      if (!budgetLeft()) return null;
    }
    return null;
  }
  // No line had few enough placements: fall back to one-cell branching.
  const idx = pickCell(p);
  if (idx < 0) return p;
  // Order the two values by the BP posterior when one exists
  // (filled first only when the posterior favours it); planted
  // densities are ~0.5-0.66, so filled is the marginally more likely
  // value for an unconstrained cell without a posterior.
  const order = p.post && p.post[idx] < 0.5 ? [EMPTY, FILLED] : [FILLED, EMPTY];
  for (const value of order) {
    const child = p.clone();
    child.grid[idx] = value;
    const dr = new Uint8Array(p.height);
    const dc = new Uint8Array(p.width);
    dr[(idx / p.width) | 0] = 1;
    dc[idx % p.width] = 1;
    const found = search(child, depth + 1, { rows: dr, cols: dc });
    if (found !== null) return found;
    if (!budgetLeft()) return null;
  }
  return null;
}

// Enumerate every placement of a line's blocks consistent with its known
// cells, up to cap+1 entries (the +1 lets the caller tell "too many").
// A placement is an Int8Array of FILLED/EMPTY over the whole line.
//
// Placements are cached by (clue, known pattern): a DFS explores
// siblings that share almost every line, so the same line is
// re-enumerated hundreds of times without the cache. The cache is
// cleared per puzzle (see solvePuzzle), capped so it cannot grow
// without bound, and deterministic — insertion order only, no
// eviction, no randomness. Cached arrays are never mutated by callers.
const placementCache = new Map();
const PLACEMENT_CACHE_MAX = 20000;
// Set by enumeratePlacements: true when the result came from the
// cache (near-free in wall time), false when it was computed.
let lastEnumCached = false;
function enumeratePlacements(known, clue, cap) {
  const n = known.length;
  const k = clue.length;
  let key = null;
  if (placementCache.size < PLACEMENT_CACHE_MAX) {
    key = clue.join(',') + '|' + Array.from(known, (v) => v + 1).join('');
    const hit = placementCache.get(key);
    if (hit !== undefined) {
      lastEnumCached = true;
      return hit.length > cap ? hit.slice(0, cap + 1) : hit;
    }
  }
  lastEnumCached = false;
  const out = [];
  const cur = new Int8Array(n);
  function rec(pos, b) {
    if (out.length > cap) return;
    if (b === k) {
      for (let i = pos; i < n; i++) {
        if (known[i] === FILLED) return;
        cur[i] = EMPTY;
      }
      out.push(Int8Array.from(cur));
      return;
    }
    const len = clue[b];
    let rem = 0;
    for (let j = b; j < k; j++) rem += clue[j];
    rem += k - b - 1;
    for (let s = pos; s + rem <= n; s++) {
      let blocked = false;
      for (let i = pos; i < s; i++) {
        if (known[i] === FILLED) { blocked = true; break; }
      }
      if (blocked) break; // any larger s keeps that filled cell in the gap
      let ok = true;
      for (let i = s; i < s + len; i++) {
        if (known[i] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      for (let i = pos; i < s; i++) cur[i] = EMPTY;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      const next = s + len;
      if (next < n) {
        if (known[next] === FILLED) continue; // separator cell must be empty
        cur[next] = EMPTY;
        rec(next + 1, b + 1);
      } else {
        rec(next, b + 1);
      }
      if (out.length > cap) return;
    }
  }
  rec(0, 0);
  if (key !== null) placementCache.set(key, out);
  return out;
}

// Find the line with the fewest consistent placements (at most 256).
// Returns null when every line with unknowns has more than 256.
// Lines are enumerated cheapest-first (fewest unknown cells first),
// and the scan stops as soon as a line with <= 3 placements is found:
// no line can usefully beat that, and enumerating the remaining
// ~130 lines at every DFS node was the largest single cost in the
// search (hundreds of nodes x every line x up to 256 placements).
function pickLineBranch(p) {
  const { width: W, height: H } = p;
  const CAP = 256;
  const line = new Int8Array(Math.max(W, H));
  const order = [];
  for (let r = 0; r < H; r++) {
    let u = 0;
    for (let c = 0; c < W; c++) if (p.grid[r * W + c] === UNKNOWN) u++;
    if (u > 0) order.push([u, 1, r]);
  }
  for (let c = 0; c < W; c++) {
    let u = 0;
    for (let r = 0; r < H; r++) if (p.grid[r * W + c] === UNKNOWN) u++;
    if (u > 0) order.push([u, 0, c]);
  }
  order.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]) || (a[2] - b[2]));
  let best = null;
  // Enumerate only the 24 cheapest lines (fewest unknown cells):
  // on loose large puzzles enumerating all ~130 lines at every DFS
  // node was the other largest cost in the search, and the line
  // with the fewest placements is almost always among the cheapest
  // lines — few unknowns bound the placement count from above.
  // The scan still stops early on a line with <= 3 placements.
  const ENUM_CAP = 24;
  let enumerated = 0;
  for (const [u, isRowFlag, index] of order) {
    if (best !== null && best.count <= 3) break;
    if (enumerated >= ENUM_CAP) break;
    enumerated++;
      const isRow = isRowFlag === 1;
      const n = isRow ? W : H;
      const clue = isRow ? p.rows[index] : p.cols[index];
      if (isRow) {
        for (let c = 0; c < W; c++) line[c] = p.grid[index * W + c];
      } else {
        for (let r = 0; r < H; r++) line[r] = p.grid[r * W + index];
      }
      const placements = enumeratePlacements(line.subarray(0, n), clue, CAP);
      // A cache hit costs almost nothing in wall time, so it costs
      // nothing in the work budget either: the budget is a proxy
      // for work, and charging full price for a hit is what starved
      // the search (hundreds of nodes x ~130 lines per node).
      if (!lastEnumCached) budget.lineSolves += 1;
      if (placements.length <= 1 || placements.length > CAP) continue;
      if (best === null || placements.length < best.count) {
        best = { isRow, index, count: placements.length, placements };
      }
  }
  if (best === null) return null;
  budget.branchTotal += best.count;
  budget.branchN++;
  // Order placements by agreement with the BP posterior first
  // (when BP ran and left one on the puzzle), majority agreement
  // second: the posterior already folds in every line's constraints,
  // so the placement it favours is usually the planted one, and
  // the DFS then walks almost straight to the solution instead of
  // backtracking through hundreds of wrong first guesses.
  const n = best.isRow ? W : H;
  const filledCount = new Int32Array(n);
  for (const pl of best.placements) {
    for (let i = 0; i < n; i++) if (pl[i] === FILLED) filledCount[i]++;
  }
  const total = best.placements.length;
  const post = p.post;
  const logPost = (idx, filled) => {
    if (!post) return 0;
    const q = Math.min(1 - 1e-6, Math.max(1e-6, post[idx]));
    return filled ? Math.log(q) : Math.log(1 - q);
  };
  const scored = best.placements.map((pl, i) => {
    let majority = 0;
    let postScore = 0;
    for (let c = 0; c < n; c++) {
      majority += pl[c] === FILLED ? filledCount[c] : total - filledCount[c];
      const idx = best.isRow ? best.index * W + c : c * W + best.index;
      postScore += logPost(idx, pl[c] === FILLED);
    }
    return [postScore, majority, i, pl];
  });
  scored.sort((a, b) => (b[0] - a[0]) || (b[1] - a[1]) || (a[2] - b[2]));
  best.placements = scored.map((s) => s[3]);
  return best;
}

// Number of unknown cells in a puzzle grid.
function countUnknown(p) {
  let n = 0;
  for (let i = 0; i < p.grid.length; i++) if (p.grid[i] === UNKNOWN) n++;
  return n;
}

// One trial: set cell idx to value on a copy and propagate only from
// that cell's row and column. Returns {status, puzzle}.
function trial(p, idx, value) {
  const child = p.clone();
  child.grid[idx] = value;
  const dr = new Uint8Array(p.height);
  const dc = new Uint8Array(p.width);
  dr[(idx / p.width) | 0] = 1;
  dc[idx % p.width] = 1;
  const status = child.propagate(dr, dc);
  budget.lineSolves += child.lineSolves;
  child.lineSolves = 0;
  return { status, puzzle: child };
}

// Probe one unknown cell of p (mutating p when cells are forced).
// Returns {kind:'solved', puzzle} | {kind:'contradiction'} |
// {kind:'forced', forced:n} | {kind:'none'}.
function probeOne(p, idx) {
  // A cell that is already known must never be probed: trialling its
  // opposite value rests on a false premise, and the cells both trials
  // then agree on would be forced unsoundly.
  if (p.grid[idx] !== UNKNOWN) return { kind: 'none' };
  const before = countUnknown(p);
  const a = trial(p, idx, FILLED);
  if (a.status === 'solved') return { kind: 'solved', puzzle: a.puzzle };
  if (a.status === 'contradiction') {
    const b = trial(p, idx, EMPTY);
    if (b.status === 'solved') return { kind: 'solved', puzzle: b.puzzle };
    if (b.status === 'contradiction') return { kind: 'contradiction' };
    p.grid.set(b.puzzle.grid);
    return { kind: 'forced', forced: before - countUnknown(p) };
  }
  const b = trial(p, idx, EMPTY);
  if (b.status === 'solved') return { kind: 'solved', puzzle: b.puzzle };
  if (b.status === 'contradiction') {
    p.grid.set(a.puzzle.grid);
    return { kind: 'forced', forced: before - countUnknown(p) };
  }
  // Cells both trials agree on are forced. The grid must be
  // re-propagated from those cells at once: later trials assume the
  // base grid is at a fixed point, and only propagate from their own
  // trial cell.
  const dirtyR = new Uint8Array(p.height);
  const dirtyC = new Uint8Array(p.width);
  let forced = 0;
  for (let i = 0; i < p.grid.length; i++) {
    if (p.grid[i] === UNKNOWN && a.puzzle.grid[i] !== UNKNOWN && a.puzzle.grid[i] === b.puzzle.grid[i]) {
      p.grid[i] = a.puzzle.grid[i];
      dirtyR[(i / p.width) | 0] = 1;
      dirtyC[i % p.width] = 1;
      forced++;
    }
  }
  if (forced > 0) {
    const st = p.propagate(dirtyR, dirtyC);
    budget.lineSolves += p.lineSolves;
    p.lineSolves = 0;
    if (st === 'solved') return { kind: 'solved', puzzle: p };
    if (st === 'contradiction') return { kind: 'contradiction' };
    return { kind: 'forced', forced };
  }
  return { kind: 'none' };
}

// Full probing of a stuck root puzzle p (mutated in place when cells are
// forced). Returns null on contradiction, {solved, changed} otherwise.
// It starts with a sample phase: up to 200 unknown cells spread over
// the whole grid. Only when the sample forces at least 5 cells does it
// run full passes over every unknown cell, since probing is useless on
// puzzles where it forces nothing (large, weakly constrained ones) and
// very strong on puzzles where it forces a little. maxWork caps the
// probing work (line solves) for verification use: on reaching it the
// probe stops early and reports no contradiction found.
function probeRoot(p, maxWork = Infinity) {
  const probeStart = budget.lineSolves;
  const sample = [];
  for (let i = 0; i < p.grid.length; i++) if (p.grid[i] === UNKNOWN) sample.push(i);
  const step = Math.max(1, Math.floor(sample.length / 200));
  let sampleForced = 0;
  let changedAny = false;
  for (let s = 0; s < sample.length; s += step) {
    if (!budgetLeft() || budget.lineSolves - probeStart > maxWork) return { solved: null, changed: changedAny };
    if (p.grid[sample[s]] === UNKNOWN) {
      const r = probeOne(p, sample[s]);
      if (r.kind === 'solved') return { solved: r.puzzle, changed: true };
      if (r.kind === 'contradiction') return null;
      if (r.kind === 'forced') {
        sampleForced += r.forced;
        changedAny = true;
      }
    }
  }
  if (sampleForced < 5) return { solved: null, changed: changedAny };
  // Full passes until one moves nothing. Probing converges slowly (each
  // pass forces only a fraction of what is left), so the pass count is
  // not capped; the probe work itself is capped instead.
  for (let pass = 0; ; pass++) {
    let moved = false;
    for (let idx = 0; idx < p.grid.length; idx++) {
      if (p.grid[idx] !== UNKNOWN) continue;
      if (!budgetLeft() || budget.lineSolves - probeStart > maxWork) {
        return { solved: null, changed: changedAny };
      }
      const r = probeOne(p, idx);
      if (r.kind === 'solved') return { solved: r.puzzle, changed: true };
      if (r.kind === 'contradiction') return null;
      if (r.kind === 'forced') {
        moved = true;
        changedAny = true;
      }
    }
    if (!moved) break;
    const st = p.propagate();
    budget.lineSolves += p.lineSolves;
    p.lineSolves = 0;
    if (st === 'solved') return { solved: p, changed: true };
    if (st === 'contradiction') return null;
  }
  return { solved: null, changed: changedAny };
}

// ---------------------------------------------------------------------------
// Belief propagation + decimation (large puzzles only).
//
// Line solving settles almost nothing on the 60-70 puzzles (a random
// planted grid's clues are too loose), and probing forces nothing there
// either, so exact search has nothing to bite on. Belief propagation
// does: each line's factor is combined with the perpendicular lines'
// messages to give every cell a posterior marginal P(filled); the most
// confident cells are then fixed, the grid is propagated, and the loop
// repeats. The weighted line marginals are the log-domain version of
// solveLine's forward/backward DP: forward/backward log-weights over
// placements, with per-cell log priors, combined by log-sum-exp.
// ---------------------------------------------------------------------------
const NEGLOG = -1e100;
function logaddexp(a, b) {
  if (a <= NEGLOG / 2) return b;
  if (b <= NEGLOG / 2) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}
function logit(p) {
  p = Math.min(1 - 1e-9, Math.max(1e-9, p));
  return Math.log(p / (1 - p));
}
function sigmoid(x) {
  if (x > 30) return 1 - 1e-9;
  if (x < -30) return 1e-9;
  return 1 / (1 + Math.exp(-x));
}

// Posterior P(filled) per cell of one line under its clue, given
// per-cell priors P(filled). Returns null when the line is infeasible
// (impossible with soft priors and a feasible clue).
// Scratch buffers reused by lineMarginals (never re-entered), like
// solveLine's: a marginal call otherwise allocates several large
// Float64Arrays, and BP makes thousands of them.
const bpScratch = {
  lf: new Float64Array(256),
  le: new Float64Array(256),
  preF: new Float64Array(256),
  F: new Float64Array(256 * 64),
  B: new Float64Array(256 * 64),
};
function growBpScratch(n, k) {
  if (bpScratch.lf.length < n) {
    bpScratch.lf = new Float64Array(n);
    bpScratch.le = new Float64Array(n);
    bpScratch.preF = new Float64Array(n + 1);
  }
  const need = (n + 1) * (k + 1);
  if (bpScratch.F.length < need) {
    bpScratch.F = new Float64Array(need);
    bpScratch.B = new Float64Array(need);
  }
}

function lineMarginals(known, clue, priors) {
  const n = known.length;
  const k = clue.length;
  growBpScratch(n, k);
  const lf = bpScratch.lf;
  const le = bpScratch.le;
  for (let c = 0; c < n; c++) {
    // Known cells are near-hard priors (1e-9): a placement that
    // disagrees with one is weighted ~1e-9, effectively zero, while
    // keeping the log-domain prefix sums finite and well behaved.
    // (True -inf sentinels break the prefix-sum differences.)
    let p = priors[c];
    if (known[c] === FILLED) p = 1 - 1e-9;
    else if (known[c] === EMPTY) p = 1e-9;
    p = Math.min(1 - 1e-9, Math.max(1e-9, p));
    lf[c] = Math.log(p);
    le[c] = Math.log(1 - p);
  }
  const preF = bpScratch.preF;
  for (let i = 0; i < n; i++) preF[i + 1] = preF[i] + lf[i];
  const blockW = (s, e) => preF[e] - preF[s];
  const W = k + 1;
  const F = bpScratch.F;
  const B = bpScratch.B;
  F.fill(NEGLOG, 0, (n + 1) * W);
  B.fill(NEGLOG, 0, (n + 1) * W);
  F[0] = 0;
  for (let i = 1; i <= n; i++) F[i * W] = F[(i - 1) * W] + le[i - 1];
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let v = F[(i - 1) * W + j] + le[i - 1];
      const len = clue[j - 1];
      const s = i - len;
      if (s >= 0) {
        let before = NEGLOG;
        if (j === 1) before = F[s * W];
        else if (s >= 1) before = F[(s - 1) * W + j - 1] + le[s - 1];
        if (before > NEGLOG / 2) v = logaddexp(v, before + blockW(s, i));
      }
      F[i * W + j] = v;
    }
  }
  B[n * W + k] = 0;
  for (let i = n - 1; i >= 0; i--) B[i * W + k] = B[(i + 1) * W + k] + le[i];
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k - 1; j >= 0; j--) {
      let v = le[i] + B[(i + 1) * W + j];
      const len = clue[j];
      const e = i + len;
      if (e <= n) {
        let after = NEGLOG;
        if (j === k - 1) after = B[e * W + k];
        else if (e < n) after = le[e] + B[(e + 1) * W + j + 1];
        if (after > NEGLOG / 2) v = logaddexp(v, blockW(i, e) + after);
      }
      B[i * W + j] = v;
    }
  }
  const Z = F[n * W + k];
  if (Z <= NEGLOG / 2) return null;
  const out = new Float64Array(n);
  for (let c = 0; c < n; c++) {
    let sum = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const lo = Math.max(0, c - len + 1);
      const hi = Math.min(c, n - len);
      for (let s = lo; s <= hi; s++) {
        let before = NEGLOG;
        if (j === 0) before = F[s * W];
        else if (s >= 1) before = F[(s - 1) * W + j] + le[s - 1];
        if (before <= NEGLOG / 2) continue;
        const e = s + len;
        let after = NEGLOG;
        if (j === k - 1) after = B[e * W + k];
        else if (e < n) after = le[e] + B[(e + 1) * W + j + 1];
        if (after <= NEGLOG / 2) continue;
        sum += Math.exp(before + blockW(s, e) + after - Z);
      }
    }
    out[c] = Math.min(1 - 1e-9, Math.max(1e-9, sum));
  }
  return out;
}

// BP decimation on a stuck puzzle p (mutated in place). Returns p when
// it solves the puzzle, or null when it stalls / contradicts (p keeps
// whatever cells it fixed, so the caller can still search from there).
function bpDecimate(p, thresh = 0.999) {
  const { width: W, height: H } = p;
  const N = W * H;
  // 6 sweeps per round: the messages must be well converged before
  // any cell is fixed — 3 sweeps left the marginals noisy enough
  // that whole batches of wrong cells got fixed and poisoned the
  // grid (practice i008 regressed). Convergence is worth the cost;
  // the budget protection comes from the caps, not from cheap sweeps.
  const SWEEPS = 6;
  const ROUNDS = 40;
  const THRESH = thresh;
  let filled = 0;
  for (const cl of p.rows) for (const b of cl) filled += b;
  const prior0 = Math.min(0.9, Math.max(0.1, filled / N));
  const priorLogit = logit(prior0);
  const msgR = new Float64Array(N);
  const msgC = new Float64Array(N);
  // Posterior marginals, updated every round and kept on the puzzle
  // for the DFS to use: the search orders line placements by how
  // well they agree with the BP posterior, which is a far better
  // guide to the planted grid than majority agreement among a
  // line's own placements. Known cells get 1 / 0.
  const post = new Float64Array(N);
  for (let i = 0; i < N; i++) post[i] = 0.5;
  p.post = post;
  const lineBuf = new Int8Array(Math.max(W, H));
  const priorBuf = new Float64Array(Math.max(W, H));
  // Work cap for this BP attempt: BP must leave budget for the probe
  // and the search that follow it, so it never eats the whole puzzle.
  // 20k line solves is enough for ~25 rounds at 3 sweeps; the search
  // that follows needs the rest.
  const bpStart = budget.lineSolves;
  for (let round = 0; round < ROUNDS; round++) {
    if (!budgetLeft() || budget.lineSolves - bpStart > 20000) return null;
    for (let s = 0; s < SWEEPS; s++) {
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) {
          lineBuf[c] = p.grid[r * W + c];
          priorBuf[c] = sigmoid(priorLogit + msgC[r * W + c]);
        }
        const marg = lineMarginals(lineBuf.subarray(0, W), p.rows[r], priorBuf.subarray(0, W));
        budget.lineSolves += 1;
        if (marg === null) continue;
        for (let c = 0; c < W; c++) {
          const idx = r * W + c;
          if (p.grid[idx] !== UNKNOWN) continue;
          msgR[idx] = 0.5 * msgR[idx] + 0.5 * (logit(marg[c]) - logit(priorBuf[c]));
        }
      }
      for (let c = 0; c < W; c++) {
        for (let r = 0; r < H; r++) {
          lineBuf[r] = p.grid[r * W + c];
          priorBuf[r] = sigmoid(priorLogit + msgR[r * W + c]);
        }
        const marg = lineMarginals(lineBuf.subarray(0, H), p.cols[c], priorBuf.subarray(0, H));
        budget.lineSolves += 1;
        if (marg === null) continue;
        for (let r = 0; r < H; r++) {
          const idx = r * W + c;
          if (p.grid[idx] !== UNKNOWN) continue;
          msgC[idx] = 0.5 * msgC[idx] + 0.5 * (logit(marg[r]) - logit(priorBuf[r]));
        }
      }
    }
    const cands = [];
    for (let i = 0; i < N; i++) {
      if (p.grid[i] !== UNKNOWN) { post[i] = p.grid[i] === FILLED ? 1 : 0; continue; }
      const b = sigmoid(priorLogit + msgR[i] + msgC[i]);
      post[i] = b;
      const conf = Math.max(b, 1 - b);
      if (conf >= THRESH) cands.push([conf, i, b >= 0.5 ? FILLED : EMPTY]);
    }
    // No lower-confidence fallback: fixing cells below 0.995
    // poisoned grids in testing — a batch that looks confident
    // enough at 0.99 still contains wrong cells, and once fixed
    // they make the whole grid unsatisfiable (the probe after BP
    // then contradicts and all of BP's progress is lost). When
    // nothing reaches the threshold, BP stalls and the search
    // takes over from an honest grid.
    cands.sort((a, b) => b[0] - a[0]);
    // Commit the confident cells in small chunks, most confident
    // first, each chunk verified by propagation alone: a chunk that
    // contradicts is rolled back on its own and the round keeps the
    // chunks that already committed, instead of losing the whole
    // batch to one bad cell. Fixing up to 300 cells a round — the
    // old batch of 100 re-ran 6 BP sweeps per 100 cells, so most
    // of the BP budget went to re-converging the same messages.
    // Each round's batch is still probe-verified before the next
    // round (see below): skipping that check poisoned grids.
    const CHUNK = 50;
    const MAXBATCH = 300;
    const batch = cands.slice(0, MAXBATCH);
    if (DEBUG) {
      process.stderr.write(`bp round ${round}: unknown=${countUnknown(p)} confident=${cands.length} fixing=${batch.length}\n`);
    }
    if (batch.length === 0) return null;
    const saved = p.grid.slice();
    let committed = 0;
    let solved = null;
    for (let start = 0; start < batch.length; start += CHUNK) {
      const chunk = batch.slice(start, start + CHUNK);
      const chunkSaved = p.grid.slice();
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      for (const [, idx, v] of chunk) {
        p.grid[idx] = v;
        dr[(idx / W) | 0] = 1;
        dc[idx % W] = 1;
      }
      const st = p.propagate(dr, dc);
      budget.lineSolves += p.lineSolves;
      p.lineSolves = 0;
      if (st === 'solved') { solved = p; break; }
      if (st === 'contradiction') {
        p.grid.set(chunkSaved);
        p.propagate(dr, dc);
        budget.lineSolves += p.lineSolves;
        p.lineSolves = 0;
        break;
      }
      committed += chunk.length;
    }
    if (solved !== null) return solved;
    if (committed === 0) {
      // Even the most confident chunk contradicted: the posterior
      // is misleading here; keep the grid as it was and let the
      // search take over from an honest grid.
      p.grid.set(saved);
      p.propagate();
      budget.lineSolves += p.lineSolves;
      p.lineSolves = 0;
      return null;
    }
    // Verify the committed batch before moving on: a batch can be
    // jointly inconsistent even when every cell looks confident,
    // and probing exposes that cheaply. On contradiction the whole
    // batch rolls back — earlier rounds' progress is kept. (An
    // earlier version skipped this check to save budget and paid
    // for it: wrong-but-consistent batches poisoned the grid and
    // the probe after the attempt threw away the whole attempt.
    // A cap of 1500 proved too weak — a poisoned batch slipped
    // past it and was only caught by the stronger probe after the
    // attempt — so the cap is 2500, as in the round-1 code.)
    const v = probeRoot(p, 2500);
    if (v === null) {
      p.grid.set(saved);
      p.propagate();
      budget.lineSolves += p.lineSolves;
      p.lineSolves = 0;
      return null;
    }
    if (v.solved !== null) return v.solved;
  }
  return null;
}

function solvePuzzle(width, height, rows, cols) {
  resetBudget(width * height);
  placementCache.clear();
  const p = new Puzzle(width, height, rows, cols);
  const found = search(p);
  if (DEBUG) {
    process.stderr.write(
      `puzzle ${width}x${height} nodes=${budget.nodes} lineSolves=${budget.lineSolves} solved=${found !== null} maxDepth=${budget.maxDepth} avgBranch=${(budget.branchTotal / Math.max(1, budget.branchN)).toFixed(1)}\n`,
    );
  }
  const grid = found !== null ? found.grid : p.grid;
  const lines = [];
  for (let r = 0; r < height; r++) {
    let s = '';
    for (let c = 0; c < width; c++) {
      const v = grid[r * width + c];
      s += v === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function parsePuzzle(text) {
  const raw = text.split('\n').filter((l) => l.length > 0);
  const [width, height] = raw[0].trim().split(/\s+/).map(Number);
  const clue = (line) => {
    const t = line.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let r = 0; r < height; r++) rows.push(clue(raw[1 + r]));
  for (let c = 0; c < width; c++) cols.push(clue(raw[1 + height + c]));
  return { width, height, rows, cols };
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(inputDir).sort()) {
  const { width, height, rows, cols } = parsePuzzle(
    readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'),
  );
  const text = solvePuzzle(width, height, rows, cols);
  mkdirSync(join(outputDir, id), { recursive: true });
  writeFileSync(join(outputDir, id, 'solution.txt'), text);
}
