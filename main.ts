// Nonogram solver: exact DP line solving with a line-result cache, probing,
// and depth-first search that branches over whole line placements, split by
// independent components. All budgets are counted in line solves and search
// nodes, never the clock, so two runs on the same set write identical bytes.
//
// Grid: Int8Array row-major, 0 unknown, 1 filled, 2 empty. One line is
// solved exactly by a two-state forward/backward DP over the block automaton:
// G[j][i] = first j blocks placed in [0,i) ending in a gap, E[j][i] = block
// j-1 ends exactly at i. A cell is forced when every valid placement agrees.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;
const MAXL = 128, MAXK = 64;
const prefE = new Int32Array(MAXL + 1);
const prefF = new Int32Array(MAXL + 1);
const G = new Uint8Array((MAXK + 1) * (MAXL + 1));
const EN = new Uint8Array((MAXK + 1) * (MAXL + 1));
const BG = new Uint8Array((MAXK + 1) * (MAXL + 2));
const fillMark = new Int32Array(MAXL + 1);
const canE = new Uint8Array(MAXL);

// Exact line solve: writes forced cells into `out`, false on contradiction.
export function solveLine(line, L, clue, out) {
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === E ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === F ? 1 : 0);
  }
  const W1 = L + 1;
  G.fill(0, 0, (k + 1) * W1); EN.fill(0, 0, (k + 1) * W1);
  G[0] = 1;
  for (let i = 1; i <= L; i++) G[i] = G[i - 1] && line[i - 1] !== F ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      const s = i - len;
      EN[base + i] = s >= 0 && prefE[i] - prefE[s] === 0 && G[prev + s] ? 1 : 0;
      G[base + i] = (G[base + i - 1] || EN[base + i - 1]) && line[i - 1] !== F ? 1 : 0;
    }
  }
  if (!G[k * W1 + L] && !EN[k * W1 + L]) return false;
  const W2 = L + 2;
  BG.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) BG[k * W2 + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && BG[base + i + 1];
      if (!ok) {
        const e = i + len;
        if (e <= L && prefE[e] - prefE[i] === 0) {
          ok = j === k - 1 ? BG[k * W2 + e] : e < L && line[e] !== F && BG[(j + 1) * W2 + e + 1];
        }
      }
      BG[base + i] = ok ? 1 : 0;
    }
  }
  canE.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if ((G[j * W1 + c] || EN[j * W1 + c]) && BG[j * W2 + c + 1]) { canE[c] = 1; break; }
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (prefE[s + len] - prefE[s] !== 0 || !G[j * W1 + s]) continue;
      const e = s + len;
      const right = j === k - 1 ? BG[k * W2 + e] : e < L && line[e] !== F && BG[(j + 1) * W2 + e + 1];
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

// Count placements of a line (capped), and enumerate them when few.
// Returns {count, list} where list holds full-line assignments (Int8Array)
// when count <= cap, else null. Uses the same forward DP for pruning.
export function linePlacements(line, L, clue, cap) {
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === E ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === F ? 1 : 0);
  }
  // suffix[j]: min cells needed for blocks j..k-1
  const suffix = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffix[j] = suffix[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
  const list = [];
  const cur = new Int8Array(L).fill(E);
  let count = 0;
  const rec = (j, pos) => {
    if (count > cap) return;
    if (j === k) {
      // trailing cells start at the last block's end (pos - 1), not pos
      const from = k === 0 ? 0 : Math.min(pos - 1, L);
      if (prefF[L] - prefF[from] !== 0) return;
      count++;
      if (count <= cap) list.push(cur.slice());
      return;
    }
    const len = clue[j];
    const latest = L - suffix[j];
    for (let s = pos; s <= latest; s++) {
      if (s > pos && line[s - 1] === F) break; // gap cell before block must be empty-able; F at s-1 kills later starts too? no: F must be covered by this block, so s-1 < s means uncovered -> later s worse. break is right.
      if (prefE[s + len] - prefE[s] !== 0) continue;
      if (s + len < L && line[s + len] === F && j < k - 1) {
        // separator cell is filled: this start invalid, but a later start may still work only if that F gets covered... it cannot (block would need to start <= s+len). Keep scanning: later s' > s+len leaves F uncovered -> also invalid; s' in (s, s+len] covers it only if block covers s+len, i.e. s' <= s+len < s'+len -> s' > s. Possible. So continue, not break.
        continue;
      }
      for (let c = s; c < s + len; c++) cur[c] = F;
      rec(j + 1, s + len + 1);
      for (let c = s; c < s + len; c++) cur[c] = E;
      if (count > cap) return;
    }
  };
  rec(0, 0);
  return { count, list: count <= cap ? list : null };
}

// Placement statistics for one line: total placement count (as a float;
// ratios stay meaningful) and, per cell, the fraction of placements that
// fill it. Forward/backward counting DP over the same block automaton.
const cG = new Float64Array((MAXK + 1) * (MAXL + 1));
const cE = new Float64Array((MAXK + 1) * (MAXL + 1));
const cB = new Float64Array((MAXK + 1) * (MAXL + 2));
export function lineStats(line, L, clue, pOut) {
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === E ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === F ? 1 : 0);
  }
  const W1 = L + 1;
  cG.fill(0, 0, (k + 1) * W1); cE.fill(0, 0, (k + 1) * W1);
  cG[0] = 1;
  for (let i = 1; i <= L; i++) cG[i] = line[i - 1] !== F ? cG[i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      const s = i - len;
      cE[base + i] = s >= 0 && prefE[i] - prefE[s] === 0 ? cG[prev + s] : 0;
      cG[base + i] = line[i - 1] !== F ? cG[base + i - 1] + cE[base + i - 1] : 0;
    }
  }
  const total = cG[k * W1 + L] + cE[k * W1 + L];
  if (total === 0) return 0;
  const W2 = L + 2;
  cB.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) cB[k * W2 + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== F ? cB[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && prefE[e] - prefE[i] === 0) {
        v += j === k - 1 ? cB[k * W2 + e] : e < L && line[e] !== F ? cB[(j + 1) * W2 + e + 1] : 0;
      }
      cB[base + i] = v;
    }
  }
  // placements covering cell c: sum over blocks placed over c of
  // (ways before) * (ways after), via a difference array.
  fillMark.fill(0, 0, L + 1);
  const cover = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (prefE[s + len] - prefE[s] !== 0) continue;
      const before = cG[j * W1 + s];
      if (before === 0) continue;
      const e = s + len;
      const after = j === k - 1 ? cB[k * W2 + e] : e < L && line[e] !== F ? cB[(j + 1) * W2 + e + 1] : 0;
      if (after === 0) continue;
      cover[s] += before * after;
      cover[e] -= before * after;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) { run += cover[c]; pOut[c] = run / total; }
  return total;
}

// Min-flip placement for a fully assigned line: the placement minimizing
// Hamming distance to `bits`, sampled among ties by rng. Returns the cost.
// Backward DP: B[j][i] = min flips for blocks j.. in [i,L).
const mB = new Float64Array((MAXK + 1) * (MAXL + 2));
export function minFlipPlacement(bits, L, clue, rng, out) {
  const k = clue.length;
  for (let i = 0; i < L; i++) prefF[i + 1] = prefF[i] + (bits[i] === F ? 1 : 0);
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) mB[k * W2 + i] = prefF[L] - prefF[i];
  for (let j = 0; j < k; j++) mB[j * W2 + L] = Infinity;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2;
    for (let i = L - 1; i >= 0; i--) {
      let best = (bits[i] === F ? 1 : 0) + mB[base + i + 1];
      const e = i + len;
      if (e <= L) {
        const blockFlips = len - (prefF[e] - prefF[i]);
        const rest = j === k - 1 ? mB[k * W2 + e] : e < L ? (bits[e] === F ? 1 : 0) + mB[(j + 1) * W2 + e + 1] : Infinity;
        if (blockFlips + rest < best) best = blockFlips + rest;
      }
      mB[base + i] = best;
    }
  }
  // forward walk choosing min-cost actions, rng among ties
  let j = 0, i = 0;
  while (i < L) {
    if (j === k) { out[i] = E; i++; continue; }
    const len = clue[j];
    const eCost = (bits[i] === F ? 1 : 0) + mB[j * W2 + i + 1];
    let bCost = Infinity;
    const e = i + len;
    if (e <= L) {
      const blockFlips = len - (prefF[e] - prefF[i]);
      const rest = j === k - 1 ? mB[k * W2 + e] : e < L ? (bits[e] === F ? 1 : 0) + mB[(j + 1) * W2 + e + 1] : Infinity;
      bCost = blockFlips + rest;
    }
    const target = mB[j * W2 + i];
    const canE = eCost === target, canB = bCost === target;
    if (canB && (!canE || rng() < 0.5)) {
      for (let c = i; c < e; c++) out[c] = F;
      if (e < L && j < k - 1) out[e] = E;
      i = j === k - 1 ? e : e + 1;
      j++;
    } else { out[i] = E; i++; }
  }
  return mB[0];
}

// Sample a placement of a line respecting known cells (0 = free), with
// per-cell weights wF/wE (product measure). Backward weighted counts, then
// a forward rng walk. Returns false when no placement fits the knowns.
const sW = new Float64Array((MAXK + 1) * (MAXL + 2));
export function samplePlacement(known, L, clue, wF, wE, rng, out) {
  const k = clue.length;
  const W2 = L + 2;
  // range products of wF/wE via prefix products with separate zero counts
  const preF = new Float64Array(L + 1).fill(1);
  const preE = new Float64Array(L + 1).fill(1);
  const zF = new Int32Array(L + 1), zE = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    const f = known[i] === E ? 0 : wF[i], e = known[i] === F ? 0 : wE[i];
    preF[i + 1] = preF[i] * (f === 0 ? 1 : f);
    preE[i + 1] = preE[i] * (e === 0 ? 1 : e);
    zF[i + 1] = zF[i] + (f === 0 ? 1 : 0);
    zE[i + 1] = zE[i] + (e === 0 ? 1 : 0);
  }
  const rangeF = (a, b) => (zF[b] - zF[a] > 0 ? 0 : preF[b] / preF[a]);
  const rangeE = (a, b) => (zE[b] - zE[a] > 0 ? 0 : preE[b] / preE[a]);
  for (let i = 0; i <= L; i++) sW[k * W2 + i] = rangeE(i, L);
  for (let j = 0; j < k; j++) sW[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = (known[i] === F ? 0 : wE[i]) * sW[base + i + 1];
      const e = i + len;
      if (e <= L) {
        const bw = rangeF(i, e);
        if (bw > 0) {
          v += j === k - 1 ? bw * sW[k * W2 + e] : e < L && known[e] !== F ? bw * wE[e] * sW[(j + 1) * W2 + e + 1] : 0;
        }
      }
      sW[base + i] = v;
    }
  }
  if (sW[0] === 0) return false;
  let j = 0, i = 0;
  while (i < L) {
    if (j === k) { out[i] = E; i++; continue; }
    const len = clue[j], e = i + len;
    const wEmpty = (known[i] === F ? 0 : wE[i]) * sW[j * W2 + i + 1];
    let wBlock = 0;
    if (e <= L) {
      const bw = rangeF(i, e);
      if (bw > 0) wBlock = j === k - 1 ? bw * sW[k * W2 + e] : e < L && known[e] !== F ? bw * wE[e] * sW[(j + 1) * W2 + e + 1] : 0;
    }
    if (wBlock > 0 && rng() * (wEmpty + wBlock) < wBlock) {
      for (let c = i; c < e; c++) out[c] = F;
      if (e < L && j < k - 1) out[e] = E;
      i = j === k - 1 ? e : e + 1;
      j++;
    } else { out[i] = E; i++; }
  }
  return true;
}

// Min-flip cost of a line, plus per-cell forced costs: costF[c] / costE[c]
// = min flips over placements with cell c filled / empty. Forward min-cost
// DP (gap/end states) + backward DP, combined per cell.
const fG = new Float64Array((MAXK + 1) * (MAXL + 1));
const fE = new Float64Array((MAXK + 1) * (MAXL + 1));
export function lineFlipCosts(bits, L, clue, costF, costE) {
  const k = clue.length;
  for (let i = 0; i < L; i++) prefF[i + 1] = prefF[i] + (bits[i] === F ? 1 : 0);
  const W1 = L + 1, W2 = L + 2;
  fG.fill(Infinity, 0, (k + 1) * W1); fE.fill(Infinity, 0, (k + 1) * W1);
  fG[0] = 0;
  for (let i = 1; i <= L; i++) fG[i] = fG[i - 1] + (bits[i - 1] === F ? 1 : 0);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      const s = i - len;
      fE[base + i] = s >= 0 ? fG[prev + s] + (len - (prefF[i] - prefF[s])) : Infinity;
      fG[base + i] = Math.min(fG[base + i - 1], fE[base + i - 1]) + (bits[i - 1] === F ? 1 : 0);
    }
  }
  for (let i = 0; i <= L; i++) mB[k * W2 + i] = prefF[L] - prefF[i];
  for (let j = 0; j < k; j++) mB[j * W2 + L] = Infinity;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2;
    for (let i = L - 1; i >= 0; i--) {
      let best = (bits[i] === F ? 1 : 0) + mB[base + i + 1];
      const e = i + len;
      if (e <= L) {
        const rest = j === k - 1 ? mB[k * W2 + e] : e < L ? (bits[e] === F ? 1 : 0) + mB[(j + 1) * W2 + e + 1] : Infinity;
        best = Math.min(best, len - (prefF[e] - prefF[i]) + rest);
      }
      mB[base + i] = best;
    }
  }
  const total = Math.min(fG[k * W1 + L], fE[k * W1 + L]);
  for (let c = 0; c < L; c++) {
    let ce = Infinity;
    for (let j = 0; j <= k; j++) {
      const pre = Math.min(fG[j * W1 + c], fE[j * W1 + c]);
      ce = Math.min(ce, pre + (bits[c] === F ? 1 : 0) + mB[j * W2 + c + 1]);
    }
    costE[c] = ce;
    costF[c] = Infinity;
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      const rest = j === k - 1 ? mB[k * W2 + e] : e < L ? (bits[e] === F ? 1 : 0) + mB[(j + 1) * W2 + e + 1] : Infinity;
      const v = fG[j * W1 + s] + (len - (prefF[e] - prefF[s])) + rest;
      for (let c = s; c < e; c++) if (v < costF[c]) costF[c] = v;
    }
  }
  return total;
}

export function minFlipCost(bits, L, clue) {
  const k = clue.length;
  for (let i = 0; i < L; i++) prefF[i + 1] = prefF[i] + (bits[i] === F ? 1 : 0);
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) mB[k * W2 + i] = prefF[L] - prefF[i];
  for (let j = 0; j < k; j++) mB[j * W2 + L] = Infinity;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2;
    for (let i = L - 1; i >= 0; i--) {
      let best = (bits[i] === F ? 1 : 0) + mB[base + i + 1];
      const e = i + len;
      if (e <= L) {
        const rest = j === k - 1 ? mB[k * W2 + e] : e < L ? (bits[e] === F ? 1 : 0) + mB[(j + 1) * W2 + e + 1] : Infinity;
        best = Math.min(best, len - (prefF[e] - prefF[i]) + rest);
      }
      mB[base + i] = best;
    }
  }
  return mB[0];
}

// Cell-flip min-conflicts: cost = sum of min-flip costs over all lines.
// Each step picks a violated line, ranks its cells by the line's own flip
// delta (from forced costs), checks the perpendicular delta for the best
// few, and flips the winner. Tabu tenure + noise + restarts by budget.
export function flipSearch(pz, budget, rng) {
  const { W, H, rows, cols } = pz;
  const grid = new Int8Array(W * H);
  const out = new Int8Array(Math.max(W, H));
  const known = new Int8Array(Math.max(W, H));
  const wF = new Float64Array(Math.max(W, H)).fill(1);
  const wE = new Float64Array(Math.max(W, H)).fill(1);
  for (let y = 0; y < H; y++) {
    known.fill(U, 0, W);
    samplePlacement(known, W, rows[y], wF, wE, rng, out);
    for (let x = 0; x < W; x++) grid[y * W + x] = out[x];
  }
  const rowCost = new Int32Array(H), colCost = new Int32Array(W);
  const bits = new Int8Array(Math.max(W, H));
  let total = 0;
  for (let y = 0; y < H; y++) { rowCost[y] = 0; }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) bits[y] = grid[y * W + x];
    colCost[x] = minFlipCost(bits, H, cols[x]);
    total += colCost[x];
  }
  const costF = new Float64Array(Math.max(W, H));
  const costE = new Float64Array(Math.max(W, H));
  const tabu = new Int32Array(W * H);
  let bestTotal = total, sinceImprove = 0, step = 0;
  const cand = [];
  while (total > 0) {
    if (budget.left < 8) return null;
    budget.left -= 8;
    step++;
    if (sinceImprove > 4000) return null;
    // pick a violated line: max cost with rng tie-break
    let isRow = true, li = -1, lc = 0;
    for (let y = 0; y < H; y++) if (rowCost[y] > lc || (rowCost[y] === lc && lc > 0 && rng() < 0.2)) { lc = rowCost[y]; li = y; isRow = true; }
    for (let x = 0; x < W; x++) if (colCost[x] > lc || (colCost[x] === lc && lc > 0 && rng() < 0.2)) { lc = colCost[x]; li = x; isRow = false; }
    if (li < 0) break;
    const L = isRow ? W : H;
    if (isRow) for (let x = 0; x < W; x++) bits[x] = grid[li * W + x];
    else for (let y = 0; y < H; y++) bits[y] = grid[y * W + li];
    lineFlipCosts(bits, L, isRow ? rows[li] : cols[li], costF, costE);
    cand.length = 0;
    for (let i = 0; i < L; i++) {
      const cell = isRow ? li * W + i : i * W + li;
      const dLine = (bits[i] === F ? costE[i] : costF[i]) - lc;
      cand.push([dLine + rng() * 0.01, cell, i]);
    }
    cand.sort((a, b) => a[0] - b[0]);
    let flipCell = -1, flipDelta = Infinity;
    const noise = rng() < 0.06;
    if (noise) {
      flipCell = cand[(rng() * cand.length) | 0][1];
    } else {
      for (const [dLine, cell, i] of cand.slice(0, 6)) {
        const y = (cell / W) | 0, x = cell % W;
        // perpendicular delta
        let dPerp;
        if (isRow) {
          for (let yy = 0; yy < H; yy++) bits[yy] = grid[yy * W + x];
          bits[y] = bits[y] === F ? E : F;
          dPerp = minFlipCost(bits, H, cols[x]) - colCost[x];
        } else {
          for (let xx = 0; xx < W; xx++) bits[xx] = grid[y * W + xx];
          bits[x] = bits[x] === F ? E : F;
          dPerp = minFlipCost(bits, W, rows[y]) - rowCost[y];
        }
        const d = dLine + dPerp;
        const tabuBlocked = tabu[cell] > step && total + d >= bestTotal;
        if (!tabuBlocked && d < flipDelta) { flipDelta = d; flipCell = cell; }
      }
      if (flipCell < 0) flipCell = cand[0][1];
    }
    const fy = (flipCell / W) | 0, fx = flipCell % W;
    grid[flipCell] = grid[flipCell] === F ? E : F;
    tabu[flipCell] = step + 12 + ((rng() * 12) | 0);
    for (let x = 0; x < W; x++) bits[x] = grid[fy * W + x];
    const nr = minFlipCost(bits, W, rows[fy]);
    total += nr - rowCost[fy]; rowCost[fy] = nr;
    for (let y = 0; y < H; y++) bits[y] = grid[y * W + fx];
    const nc = minFlipCost(bits, H, cols[fx]);
    total += nc - colCost[fx]; colCost[fx] = nc;
    if (total < bestTotal) { bestTotal = total; sinceImprove = 0; } else sinceImprove++;
  }
  return total === 0 ? grid : null;
}

// ---------- local search (min-conflicts over rows) ----------
// Rows always satisfy their clues. Cost = sum over columns of min flips to
// satisfy the column clue. A step picks a violated column, reads a min-flip
// placement of it, and resamples one disagreeing row conditioned on the
// wanted cell. `budget` counts steps*40 work units.
export function localSearch(pz, budget, rng, transpose) {
  const W = transpose ? pz.H : pz.W, H = transpose ? pz.W : pz.H;
  const rowClues = transpose ? pz.cols : pz.rows;
  const colClues = transpose ? pz.rows : pz.cols;
  const grid = new Int8Array(W * H);
  const line = new Int8Array(Math.max(W, H));
  const out = new Int8Array(Math.max(W, H));
  const wF = new Float64Array(Math.max(W, H)).fill(1);
  const wE = new Float64Array(Math.max(W, H)).fill(1);
  const known = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    known.fill(U, 0, W);
    samplePlacement(known, W, rowClues[y], wF, wE, rng, out);
    for (let x = 0; x < W; x++) grid[y * W + x] = out[x];
  }
  const colCost = new Int32Array(W);
  let total = 0;
  const colBits = new Int8Array(H);
  const computeCol = (x) => {
    for (let y = 0; y < H; y++) colBits[y] = grid[y * W + x];
    return minFlipPlacement(colBits, H, colClues[x], rng, out);
  };
  for (let x = 0; x < W; x++) { colCost[x] = computeCol(x); total += colCost[x]; }
  let bestTotal = total, bestGrid = grid.slice(), sinceImprove = 0;
  const desired = new Int8Array(H);
  while (total > 0) {
    if (budget.left < 40) break;
    budget.left -= 40;
    if (sinceImprove > 900) break;
    // pick a violated column: max cost, rng tie-break
    let bx = -1, bc = 0;
    for (let x = 0; x < W; x++) if (colCost[x] > bc || (colCost[x] === bc && bc > 0 && rng() < 0.3)) { bc = colCost[x]; bx = x; }
    if (bx < 0) break;
    for (let y = 0; y < H; y++) colBits[y] = grid[y * W + bx];
    minFlipPlacement(colBits, H, colClues[bx], rng, desired);
    // candidate rows disagreeing with desired at bx
    const rows = [];
    for (let y = 0; y < H; y++) if (grid[y * W + bx] !== desired[y]) rows.push(y);
    if (!rows.length) { colCost[bx] = 0; continue; }
    const y = rows[(rng() * rows.length) | 0];
    // resample row y conditioned on cell bx = desired[y], with mild weights
    // toward other columns' current majority direction
    known.fill(U, 0, W);
    known[bx] = desired[y];
    for (let x = 0; x < W; x++) { wF[x] = 1; wE[x] = 1; }
    if (!samplePlacement(known, W, rowClues[y], wF, wE, rng, out)) continue;
    const changed = [];
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== out[x]) { grid[y * W + x] = out[x]; changed.push(x); }
    }
    for (const x of changed) {
      const nc = computeCol(x);
      total += nc - colCost[x];
      colCost[x] = nc;
    }
    if (total < bestTotal) { bestTotal = total; bestGrid = grid.slice(); sinceImprove = 0; }
    else sinceImprove++;
    if (rng() < 0.02) { // noise: resample a random row freely
      const ry = (rng() * H) | 0;
      known.fill(U, 0, W);
      if (samplePlacement(known, W, rowClues[ry], wF, wE, rng, out)) {
        for (let x = 0; x < W; x++) if (grid[ry * W + x] !== out[x]) {
          grid[ry * W + x] = out[x];
          const nc = computeCol(x);
          total += nc - colCost[x];
          colCost[x] = nc;
        }
      }
    }
  }
  if (total > 0 && bestTotal > 0) return null;
  const res = total === 0 ? grid : bestGrid;
  if (!transpose) return res;
  const back = new Int8Array(pz.W * pz.H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) back[x * pz.W + y] = res[y * W + x];
  return back;
}

// ---------- CDCL SAT solver over the automaton encoding ----------
// Variables: one per cell (true = filled), plus per line the automaton
// states G[j][i] (first j blocks placed in [0,i), ending in a gap) and
// E[j][i] (block j-1 ends exactly at i), linked by biconditional clauses.
// Unit propagation on this encoding forces exactly the cells line solving
// forces; clause learning (1UIP), VSIDS over cell variables, phase saving
// and Luby restarts do the rest. Deterministic: budgets count conflicts.
export function satSolve(pz, conflictBudget, rng, stats) {
  const { W, H, rows, cols } = pz;
  const N = W * H;
  // literal: var*2 + (negated ? 1 : 0); var ids 0-based
  const lit = (v, neg) => v * 2 + (neg ? 1 : 0);
  const clauses = [];
  let nVars = N;
  const eVars = []; // E-state vars, also used as decision variables
  const addLine = (cells, clue) => {
    const L = cells.length, k = clue.length;
    // Band pruning: block j can only start in [startMin[j], startMax[j]]
    // (earliest/latest placements packed against both ends). G[j][i] is
    // only needed for i in [gLo(j), gHi(j)]; states outside the band are
    // constants (G[j][i]=true below it once the prefix allows, handled by
    // anchoring the chain at gLo with the predecessor term dropped, and
    // false above it, handled by unit clauses pinning cell ranges).
    const startMin = [], startMax = [];
    {
      let acc = 0;
      for (let j = 0; j < k; j++) { startMin.push(acc); acc += clue[j] + 1; }
      acc = L;
      for (let j = k - 1; j >= 0; j--) { acc -= clue[j]; startMax[j] = acc; acc -= 1; }
    }
    const gLo = (j) => (j === 0 ? 0 : startMin[j - 1] + clue[j - 1] + 1);
    const gHi = (j) => (j === k ? L : startMax[j]);
    const G = [], E = [];
    for (let j = 0; j <= k; j++) {
      G.push(new Array(L + 1).fill(-1)); E.push(new Array(L + 1).fill(-1));
      for (let i = gLo(j); i <= gHi(j); i++) G[j][i] = nVars++;
      if (j >= 1) for (let i = startMin[j - 1] + clue[j - 1]; i <= startMax[j - 1] + clue[j - 1]; i++) { E[j][i] = nVars++; eVars.push(E[j][i]); }
    }
    const c = (i) => cells[i]; // var id of cell i
    const g = (j, i) => G[j][i];
    const e = (j, i) => E[j][i];
    clauses.push([lit(g(0, 0), false)]);
    for (let i = 1; i <= gHi(0); i++) {
      // G[0][i] <-> G[0][i-1] & ~c[i-1]
      clauses.push([lit(g(0, i), true), lit(g(0, i - 1), false)]);
      clauses.push([lit(g(0, i), true), lit(c(i - 1), true)]);
      clauses.push([lit(g(0, i), false), lit(g(0, i - 1), true), lit(c(i - 1), false)]);
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      // E[j][i] <-> G[j-1][i-len] & c[i-len..i-1] all filled
      for (let i = startMin[j - 1] + len; i <= startMax[j - 1] + len; i++) {
        const s = i - len;
        clauses.push([lit(e(j, i), true), lit(g(j - 1, s), false)]);
        const big = [lit(e(j, i), false), lit(g(j - 1, s), true)];
        for (let t = s; t < i; t++) { clauses.push([lit(e(j, i), true), lit(c(t), false)]); big.push(lit(c(t), true)); }
        clauses.push(big);
      }
      // G[j][i] <-> (G[j][i-1] | E[j][i-1]) & ~c[i-1], over the band
      for (let i = gLo(j); i <= gHi(j); i++) {
        clauses.push([lit(g(j, i), true), lit(c(i - 1), true)]);
        const gPrev = i - 1 >= gLo(j) ? g(j, i - 1) : -1;
        const ePrev = e(j, i - 1);
        if (gPrev >= 0 && ePrev >= 0) {
          clauses.push([lit(g(j, i), true), lit(gPrev, false), lit(ePrev, false)]);
          clauses.push([lit(g(j, i), false), lit(gPrev, true), lit(c(i - 1), false)]);
          clauses.push([lit(g(j, i), false), lit(ePrev, true), lit(c(i - 1), false)]);
        } else if (ePrev >= 0) {
          clauses.push([lit(g(j, i), true), lit(ePrev, false)]);
          clauses.push([lit(g(j, i), false), lit(ePrev, true), lit(c(i - 1), false)]);
        } else {
          clauses.push([lit(g(j, i), true), lit(gPrev, false)]);
          clauses.push([lit(g(j, i), false), lit(gPrev, true), lit(c(i - 1), false)]);
        }
      }
    }
    if (k === 0) clauses.push([lit(g(0, L), false)]);
    else clauses.push([lit(g(k, L), false), lit(e(k, L), false)]);
  };
  for (let y = 0; y < H; y++) addLine(Array.from({ length: W }, (_, x) => y * W + x), rows[y]);
  for (let x = 0; x < W; x++) addLine(Array.from({ length: H }, (_, y) => y * W + x), cols[x]);

  // initial phases + activities from placement statistics
  const phase = new Int8Array(nVars).fill(1);
  const activity = new Float64Array(nVars);
  {
    const line = new Int8Array(Math.max(W, H)).fill(U);
    const p = new Float64Array(Math.max(W, H));
    const pSum = new Float64Array(N);
    const act = new Float64Array(N);
    for (let y = 0; y < H; y++) {
      const total = lineStats(line, W, rows[y], p);
      const w = 1 / (1 + Math.log2(total + 2));
      for (let x = 0; x < W; x++) { pSum[y * W + x] += p[x]; act[y * W + x] += Math.abs(2 * p[x] - 1) * w; }
    }
    for (let x = 0; x < W; x++) {
      const total = lineStats(line, H, cols[x], p);
      const w = 1 / (1 + Math.log2(total + 2));
      for (let y = 0; y < H; y++) { pSum[y * W + x] += p[y]; act[y * W + x] += Math.abs(2 * p[y] - 1) * w; }
    }
    for (let i = 0; i < N; i++) { phase[i] = pSum[i] >= 1 ? 1 : 0; activity[i] = 0.05 + act[i]; }
    // E vars start unpreferred (phase false) with small activity so cell
    // decisions dominate early; VSIDS raises the useful ones.
    for (const v of eVars) { phase[v] = 0; activity[v] = 0.02; }
  }

  // clause store: flat typed arrays (grown geometrically). Binary clauses
  // propagate through implication lists: imp[lit] holds (otherLit, clauseId)
  // pairs meaning lit true forces otherLit true.
  let poolCap = 1 << 20, poolLen = 0;
  let pool = new Int32Array(poolCap);
  let cCap = 1 << 18, nClauses = 0;
  let cStart = new Int32Array(cCap), cLen = new Int32Array(cCap);
  let cLearnt = new Uint8Array(cCap), cDel = new Uint8Array(cCap);
  let cLbd = new Int32Array(cCap);
  const cAct = [];
  const watches = new Array(nVars * 2);
  const imp = new Array(nVars * 2);
  const growPool = (need) => {
    if (poolLen + need <= poolCap) return;
    while (poolLen + need > poolCap) poolCap *= 2;
    const np = new Int32Array(poolCap); np.set(pool); pool = np;
  };
  const growClauses = () => {
    if (nClauses < cCap) return;
    cCap *= 2;
    const a = new Int32Array(cCap); a.set(cStart); cStart = a;
    const b = new Int32Array(cCap); b.set(cLen); cLen = b;
    const c2 = new Uint8Array(cCap); c2.set(cLearnt); cLearnt = c2;
    const d = new Uint8Array(cCap); d.set(cDel); cDel = d;
    const e2 = new Int32Array(cCap); e2.set(cLbd); cLbd = e2;
  };
  const addClause = (lits, learnt) => {
    growClauses();
    growPool(lits.length);
    const id = nClauses++;
    cStart[id] = poolLen; cLen[id] = lits.length; cLearnt[id] = learnt ? 1 : 0; cLbd[id] = 0; cAct[id] = 0;
    for (let i = 0; i < lits.length; i++) pool[poolLen++] = lits[i];
    if (lits.length === 2) {
      (imp[lits[0] ^ 1] ??= []).push(lits[1], id);
      (imp[lits[1] ^ 1] ??= []).push(lits[0], id);
    } else if (lits.length > 2) {
      (watches[lits[0]] ??= []).push(id);
      (watches[lits[1]] ??= []).push(id);
    }
    return id;
  };
  for (const cl of clauses) addClause(cl, false);

  const assign = new Int8Array(nVars); // 0 unassigned, 1 true, -1 false (var value)
  const level = new Int32Array(nVars);
  const reason = new Int32Array(nVars).fill(-1);
  const seen = new Uint8Array(nVars);
  const trail = [];
  const trailLim = [];
  let qhead = 0;
  const litVal = (l) => { const a = assign[l >> 1]; return a === 0 ? 0 : (a === 1) !== ((l & 1) === 1) ? 1 : -1; };
  const enqueue = (l, rsn) => {
    const v = l >> 1, val = litVal(l);
    if (val !== 0) return val === 1;
    assign[v] = (l & 1) === 0 ? 1 : -1;
    level[v] = trailLim.length;
    reason[v] = rsn;
    trail.push(l);
    return true;
  };
  // unit clauses
  for (let id = 0; id < nClauses; id++) {
    if (cLen[id] === 1) { if (!enqueue(pool[cStart[id]], id)) return null; }
  }

  // VSIDS heap over cell vars
  const heap = [], heapPos = new Int32Array(nVars).fill(-1);
  const heapLess = (a, b) => activity[a] > activity[b] || (activity[a] === activity[b] && a < b);
  const heapSwap = (i, j) => { const a = heap[i], b = heap[j]; heap[i] = b; heap[j] = a; heapPos[a] = j; heapPos[b] = i; };
  const heapUp = (i) => { while (i > 0) { const p = (i - 1) >> 1; if (!heapLess(heap[i], heap[p])) break; heapSwap(i, p); i = p; } };
  const heapDown = (i) => {
    for (;;) {
      let m = i; const l = 2 * i + 1, r = l + 1;
      if (l < heap.length && heapLess(heap[l], heap[m])) m = l;
      if (r < heap.length && heapLess(heap[r], heap[m])) m = r;
      if (m === i) break;
      heapSwap(i, m); i = m;
    }
  };
  const heapPush = (v) => { if (heapPos[v] >= 0) return; heapPos[v] = heap.length; heap.push(v); heapUp(heap.length - 1); };
  const heapPop = () => {
    const top = heap[0], last = heap.pop();
    heapPos[top] = -1;
    if (heap.length) { heap[0] = last; heapPos[last] = 0; heapDown(0); }
    return top;
  };
  const isDecisionVar = new Uint8Array(nVars);
  for (let i = 0; i < N; i++) { isDecisionVar[i] = 1; heapPush(i); }
  for (const v of eVars) { isDecisionVar[v] = 1; heapPush(v); }
  let varInc = 1;
  const bump = (v) => {
    activity[v] += varInc;
    if (activity[v] > 1e100) { for (let i = 0; i < nVars; i++) activity[i] *= 1e-100; varInc *= 1e-100; }
    if (heapPos[v] >= 0) heapUp(heapPos[v]);
  };

  const propagateSat = () => {
    const asg = assign, pl = pool, cs = cStart, cl2 = cLen, cd = cDel;
    while (qhead < trail.length) {
      const p = trail[qhead++]; // p became true
      const imps = imp[p];
      if (imps) {
        for (let t = 0; t < imps.length; t += 2) {
          if (cd[imps[t + 1]]) continue;
          const q = imps[t];
          const a = asg[q >> 1];
          if (a === 0) {
            asg[q >> 1] = (q & 1) === 0 ? 1 : -1;
            level[q >> 1] = trailLim.length;
            reason[q >> 1] = imps[t + 1];
            trail.push(q);
          } else if ((a === 1) === ((q & 1) === 1)) {
            return imps[t + 1];
          }
        }
      }
      const ws = watches[p ^ 1];
      if (!ws) continue;
      let i = 0, j = 0;
      while (i < ws.length) {
        const id = ws[i];
        if (cd[id]) { i++; continue; }
        const st = cs[id], len = cl2[id];
        // ensure the false watched literal is at position 1
        if (pl[st] === (p ^ 1)) { pl[st] = pl[st + 1]; pl[st + 1] = p ^ 1; }
        const first = pl[st];
        const fa = asg[first >> 1];
        if (fa !== 0 && (fa === 1) !== ((first & 1) === 1)) { ws[j++] = id; i++; continue; }
        let found = -1;
        for (let t = 2; t < len; t++) {
          const l = pl[st + t];
          const a = asg[l >> 1];
          if (a === 0 || (a === 1) !== ((l & 1) === 1)) { found = t; break; }
        }
        if (found >= 0) {
          const tmp = pl[st + 1]; pl[st + 1] = pl[st + found]; pl[st + found] = tmp;
          (watches[pl[st + 1]] ??= []).push(id);
          i++;
        } else {
          ws[j++] = id; i++;
          if (fa !== 0) {
            while (i < ws.length) ws[j++] = ws[i++];
            ws.length = j;
            return id;
          }
          if (!enqueue(first, id)) {
            while (i < ws.length) ws[j++] = ws[i++];
            ws.length = j;
            return id;
          }
        }
      }
      ws.length = j;
    }
    return -1;
  };

  const cancelUntil = (lvl) => {
    if (trailLim.length <= lvl) return;
    const target = trailLim[lvl];
    for (let i = trail.length - 1; i >= target; i--) {
      const v = trail[i] >> 1;
      phase[v] = assign[v] === 1 ? 1 : 0;
      assign[v] = 0;
      reason[v] = -1;
      if (isDecisionVar[v]) heapPush(v);
    }
    trail.length = target;
    trailLim.length = lvl;
    qhead = target;
  };

  const learntBuf = [];
  const lbdSeen = new Int32Array(nVars + 2);
  let lbdStamp = 0;
  const analyse = (confId) => {
    learntBuf.length = 0;
    learntBuf.push(0); // placeholder for UIP literal
    let idx = trail.length - 1;
    let pathC = 0;
    let p = -1;
    let cid = confId;
    const dl = trailLim.length;
    lbdStamp++;
    let lbd = 1; // current decision level counts once
    do {
      const st = cStart[cid], len = cLen[cid];
      if (cLearnt[cid]) cAct[cid] += 1;
      for (let t = 0; t < len; t++) {
        const l = pool[st + t], v = l >> 1;
        if (p !== -1 && v === (p >> 1)) continue; // the implied literal of a reason clause
        if (!seen[v] && level[v] > 0) {
          seen[v] = 1;
          bump(v);
          if (level[v] >= dl) pathC++;
          else {
            learntBuf.push(l);
            if (lbdSeen[level[v]] !== lbdStamp) { lbdSeen[level[v]] = lbdStamp; lbd++; }
          }
        }
      }
      while (!seen[trail[idx] >> 1]) idx--;
      p = trail[idx--];
      seen[p >> 1] = 0;
      pathC--;
      cid = reason[p >> 1];
    } while (pathC > 0);
    learntBuf[0] = p ^ 1;
    for (let i = 1; i < learntBuf.length; i++) seen[learntBuf[i] >> 1] = 0;
    // clause minimization: drop literals implied by the rest of the clause
    if (learntBuf.length > 2) {
      let abstractLevels = 0;
      for (let i = 1; i < learntBuf.length; i++) {
        seen[learntBuf[i] >> 1] = 1; // in-clause marker
        abstractLevels |= 1 << (level[learntBuf[i] >> 1] % 31);
      }
      const stack = [];
      const redundant = (lit0) => {
        stack.length = 0;
        stack.push(lit0);
        const touched = [];
        let ok = true;
        while (stack.length && ok) {
          const cur = stack.pop();
          const rsn = reason[cur >> 1];
          if (rsn < 0) { ok = false; break; }
          const st = cStart[rsn], len = cLen[rsn];
          for (let t = 0; t < len; t++) {
            const l = pool[st + t], v = l >> 1;
            if (v === (cur >> 1)) continue;
            if (level[v] === 0 || seen[v] === 1) continue;
            if ((abstractLevels & (1 << (level[v] % 31))) === 0) { ok = false; break; }
            if (seen[v] === 2) continue;
            seen[v] = 2; touched.push(v);
            stack.push(l);
          }
        }
        for (const v of touched) seen[v] = 0;
        return ok;
      };
      let w = 1;
      for (let i = 1; i < learntBuf.length; i++) {
        if (!redundant(learntBuf[i])) learntBuf[w++] = learntBuf[i];
        else seen[learntBuf[i] >> 1] = 0;
      }
      learntBuf.length = w;
      for (let i = 1; i < learntBuf.length; i++) seen[learntBuf[i] >> 1] = 0;
    }
    // backtrack level: max level among learnt[1..]
    let bt = 0, btIdx = 1;
    for (let i = 1; i < learntBuf.length; i++) {
      const lv = level[learntBuf[i] >> 1];
      if (lv > bt) { bt = lv; btIdx = i; }
    }
    if (learntBuf.length > 1) { const tmp = learntBuf[1]; learntBuf[1] = learntBuf[btIdx]; learntBuf[btIdx] = tmp; }
    return { bt, lbd };
  };

  const reduceDb = () => {
    // Lazily delete half the learnt clauses (highest LBD first, LBD<=2 kept):
    // mark deleted; propagation drops them from watch lists as it meets
    // them. Clauses that are current reasons are never deleted.
    const learnt = [];
    for (let id = 0; id < nClauses; id++) if (cLearnt[id] && !cDel[id] && cLbd[id] > 2) learnt.push(id);
    learnt.sort((a, b) => cLbd[b] - cLbd[a] || cAct[a] - cAct[b]);
    const reasonSet = new Set();
    for (let i = 0; i < trail.length; i++) { const r = reason[trail[i] >> 1]; if (r >= 0) reasonSet.add(r); }
    const half = (learnt.length / 2) | 0;
    for (let i = 0; i < half; i++) {
      const id = learnt[i];
      if (!reasonSet.has(id)) cDel[id] = 1;
    }
  };

  let conflicts = 0, restarts = 0, sinceReduce = 0, lbdSum = 0, sinceRestart = 0;
  const lbdWin = [];
  let confl = propagateSat();
  if (confl >= 0) return null;
  while (true) {
    if (conflicts >= conflictBudget) return null;
    // pick decision var
    let dv = -1;
    while (heap.length) { const v = heapPop(); if (assign[v] === 0) { dv = v; break; } }
    if (dv < 0) {
      // all decision vars assigned; cells not yet assigned are forced by
      // propagation to a single value only if assigned — unassigned cells
      // (none, since cells are decision vars) would read as E here.
      const grid = new Int8Array(N);
      for (let i = 0; i < N; i++) grid[i] = assign[i] === 1 ? F : E;
      if (stats) { stats.conflicts = conflicts; stats.restarts = restarts; stats.vars = nVars; stats.clauses = nClauses; }
      return verify(pz, grid) ? grid : null;
    }
    trailLim.push(trail.length);
    enqueue(lit(dv, phase[dv] === 0), -1);
    confl = propagateSat();
    while (confl >= 0) {
      conflicts++; sinceReduce++; sinceRestart++;
      if (trailLim.length === 0) return null;
      const { bt, lbd } = analyse(confl);
      cancelUntil(bt);
      const id = addClause(learntBuf.slice(), true);
      cLbd[id] = lbd;
      enqueue(learntBuf[0], id);
      varInc *= 1 / 0.95;
      lbdSum += lbd;
      lbdWin.push(lbd);
      if (lbdWin.length > 50) lbdWin.shift();
      confl = propagateSat();
      if (conflicts >= conflictBudget) return null;
      // Glucose-style restart: recent LBD average well above global average
      if (sinceRestart >= 50 && lbdWin.length === 50) {
        const winAvg = lbdWin.reduce((a, b) => a + b, 0) / 50;
        if (winAvg > 1.2 * (lbdSum / conflicts)) break;
      }
      if (sinceRestart >= 5000) break;
    }
    if (confl < 0) continue;
    restarts++;
    sinceRestart = 0;
    cancelUntil(0);
    confl = propagateSat();
    if (confl >= 0) return null;
    if (sinceReduce > 2000) { sinceReduce = 0; reduceDb(); }
  }
}

// ---------- puzzle context with line cache ----------
export function makeCtx(pz) {
  const clueKeys = [];
  for (const r of pz.rows) clueKeys.push('r' + r.join(','));
  for (const c of pz.cols) clueKeys.push('c' + c.join(','));
  return { pz, clueKeys, cache: new Map(), stats: new Map(), line: new Int8Array(Math.max(pz.W, pz.H)), out: new Int8Array(Math.max(pz.W, pz.H)), p: new Float64Array(Math.max(pz.W, pz.H)) };
}

function packLine(line, L) {
  let s = '';
  for (let i = 0; i < L; i += 16) {
    let v = 0;
    const n = Math.min(16, L - i);
    for (let j = 0; j < n; j++) v = v * 4 + line[i + j];
    s += String.fromCharCode(v & 0xffff, (v >> 16) & 0xffff);
  }
  return s;
}

// Cached line solve. lineId: row y -> y, col x -> H + x. The budget counts
// every call, hit or miss, so it bounds real work; the cache makes each
// budgeted call cheaper.
function solveLineCached(ctx, lineId, line, L, clue, out, budget) {
  if (budget.left-- <= 0) return 'budget';
  const key = lineId + '|' + packLine(line, L);
  const hit = ctx.cache.get(key);
  if (hit !== undefined) {
    if (hit === null) return false;
    out.set(hit.subarray(0, L));
    return true;
  }
  const ok = solveLine(line, L, clue, out);
  if (ctx.cache.size > 300000) ctx.cache.clear();
  ctx.cache.set(key, ok ? out.slice(0, L) : null);
  return ok;
}

// ---------- propagation ----------
export function propagate(ctx, grid, budget, seedRows, seedCols) {
  const { W, H, rows, cols } = ctx.pz;
  const rowQ = [], colQ = [];
  const inR = new Uint8Array(H), inC = new Uint8Array(W);
  let rHead = 0, cHead = 0;
  const pushR = (y) => { if (!inR[y]) { inR[y] = 1; rowQ.push(y); } };
  const pushC = (x) => { if (!inC[x]) { inC[x] = 1; colQ.push(x); } };
  if (seedRows) for (const y of seedRows) pushR(y); else for (let y = 0; y < H; y++) pushR(y);
  if (seedCols) for (const x of seedCols) pushC(x); else for (let x = 0; x < W; x++) pushC(x);
  const { line, out } = ctx;
  while (rHead < rowQ.length || cHead < colQ.length) {
    while (rHead < rowQ.length) {
      const y = rowQ[rHead++]; inR[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]; if (line[x] === U) unk++; }
      if (!unk) continue;
      const r = solveLineCached(ctx, y, line, W, rows[y], out, budget);
      if (r === 'budget') return 'budget';
      if (!r) return 'contra';
      for (let x = 0; x < W; x++) if (out[x] !== line[x]) { grid[y * W + x] = out[x]; pushC(x); }
    }
    while (cHead < colQ.length) {
      const x = colQ[cHead++]; inC[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]; if (line[y] === U) unk++; }
      if (!unk) continue;
      const r = solveLineCached(ctx, H + x, line, H, cols[x], out, budget);
      if (r === 'budget') return 'budget';
      if (!r) return 'contra';
      for (let y = 0; y < H; y++) if (out[y] !== line[y]) { grid[y * W + x] = out[y]; pushR(y); }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return verify(ctx.pz, grid) ? 'solved' : 'contra';
}

function lineClueOf(cells) {
  const out = []; let run = 0;
  for (const c of cells) { if (c === F) run++; else if (run) { out.push(run); run = 0; } }
  if (run) out.push(run);
  return out;
}
const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
export function verify(pz, grid) {
  const { W, H, rows, cols } = pz;
  for (let y = 0; y < H; y++) if (!sameClue(lineClueOf(grid.subarray(y * W, y * W + W)), rows[y])) return false;
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClueOf(col), cols[x])) return false;
  }
  return true;
}

// ---------- probing ----------
// Probe unknown cells in nearly-settled lines: try both values, rule out a
// contradicting one, merge cells both trials agree on. Returns
// {status, hint} where hint is the highest-impact cell seen (for branching).
export function probe(ctx, grid, budget, maxProbes) {
  const { W, H } = ctx.pz;
  let probes = 0, hint = -1, hintScore = -1;
  for (let moved = true; moved;) {
    moved = false;
    const rowU = new Int32Array(H), colU = new Int32Array(W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (grid[y * W + x] === U) { rowU[y]++; colU[x]++; }
    let minM = Infinity;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === U) minM = Math.min(minM, rowU[y], colU[x]);
    }
    const thresh = Math.max(12, minM + 6);
    const cand = [];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (grid[i] !== U) continue;
      const m = Math.min(rowU[y], colU[x]);
      if (m > thresh) continue;
      let nb = 0;
      if (x > 0 && grid[i - 1] !== U) nb++;
      if (x < W - 1 && grid[i + 1] !== U) nb++;
      if (y > 0 && grid[i - W] !== U) nb++;
      if (y < H - 1 && grid[i + W] !== U) nb++;
      cand.push([m * 8 - nb, i]);
    }
    cand.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    for (const [, cell] of cand) {
      if (grid[cell] !== U) continue;
      if (probes >= maxProbes || budget.left <= 0) return { status: 'stuck', hint };
      probes++;
      const y = (cell / W) | 0, x = cell % W;
      const ga = grid.slice(); ga[cell] = F;
      const sa = propagate(ctx, ga, budget, [y], [x]);
      if (sa === 'solved') { grid.set(ga); return { status: 'solved', hint }; }
      if (sa === 'budget') return { status: 'stuck', hint };
      const gb = grid.slice(); gb[cell] = E;
      const sb = propagate(ctx, gb, budget, [y], [x]);
      if (sb === 'solved') { grid.set(gb); return { status: 'solved', hint }; }
      if (sb === 'budget') return { status: 'stuck', hint };
      if (sa === 'contra' && sb === 'contra') return { status: 'contra', hint };
      let settled = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === U && (ga[i] !== U || gb[i] !== U)) settled++;
      if (settled > hintScore) { hintScore = settled; hint = cell; }
      let changed = false;
      if (sa === 'contra') { grid.set(gb); changed = true; }
      else if (sb === 'contra') { grid.set(ga); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && ga[i] !== U && ga[i] === gb[i]) { grid[i] = ga[i]; changed = true; }
        }
        if (changed) {
          const s = propagate(ctx, grid, budget);
          if (s !== 'stuck') return { status: s, hint };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', hint };
}

// ---------- components ----------
export function components(pz, grid) {
  const { W, H } = pz;
  const rowCells = Array.from({ length: H }, () => []);
  const colCells = Array.from({ length: W }, () => []);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if (grid[i] === U) { rowCells[y].push(i); colCells[x].push(i); }
  }
  const seen = new Uint8Array(grid.length);
  const comps = [];
  const stack = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== U || seen[i]) continue;
    const comp = [];
    stack.push(i); seen[i] = 1;
    while (stack.length) {
      const c = stack.pop(); comp.push(c);
      const y = (c / W) | 0, x = c % W;
      for (const j of rowCells[y]) if (!seen[j]) { seen[j] = 1; stack.push(j); }
      for (const j of colCells[x]) if (!seen[j]) { seen[j] = 1; stack.push(j); }
    }
    comps.push(comp);
  }
  comps.sort((a, b) => a.length - b.length);
  return comps;
}

// ---------- search ----------
function search(ctx, grid, budget, nodes, depth, rng) {
  let s = propagate(ctx, grid, budget);
  if (s !== 'stuck') return s;
  let hint = -1;
  if (depth <= 1) {
    const pr = probe(ctx, grid, budget, depth === 0 ? 220 : 80);
    if (pr.status !== 'stuck') return pr.status;
    hint = pr.hint;
  }
  if (budget.left <= 0 || nodes.left-- <= 0) return 'budget';
  const { W, H, rows, cols } = ctx.pz;
  const comps = components(ctx.pz, grid);
  const comp = comps[0];
  // Candidate lines touching this component, fewest unknowns first. For each
  // compute placement statistics (cached per line state); branch on the line
  // with the fewest placements.
  const rowU = new Map(), colU = new Map();
  for (const i of comp) {
    const y = (i / W) | 0, x = i % W;
    rowU.set(y, (rowU.get(y) || 0) + 1);
    colU.set(x, (colU.get(x) || 0) + 1);
  }
  const candLines = [];
  for (const [y, u] of rowU) candLines.push([u, true, y]);
  for (const [x, u] of colU) candLines.push([u, false, x]);
  candLines.sort((a, b) => a[0] - b[0]);
  const line = ctx.line;
  let best = null; // {isRow, idx, total, p}
  for (const [, isRow, idx] of candLines.slice(0, 14)) {
    const L = isRow ? W : H;
    if (isRow) for (let x = 0; x < W; x++) line[x] = grid[idx * W + x];
    else for (let y = 0; y < H; y++) line[y] = grid[y * W + idx];
    const lineId = isRow ? idx : H + idx;
    const key = lineId + '|' + packLine(line, L);
    let st = ctx.stats.get(key);
    if (!st) {
      if (budget.left-- <= 0) return 'budget';
      const total = lineStats(line, L, isRow ? rows[idx] : cols[idx], ctx.p);
      st = { total, p: ctx.p.slice(0, L) };
      if (ctx.stats.size > 200000) ctx.stats.clear();
      ctx.stats.set(key, st);
    }
    if (st.total === 0) return 'contra';
    if (!best || st.total < best.total) best = { isRow, idx, total: st.total, p: st.p };
    if (best.total <= 2) break;
  }
  const { isRow, idx, total, p } = best;
  const L = isRow ? W : H;
  if (total <= 160) {
    if (isRow) for (let x = 0; x < W; x++) line[x] = grid[idx * W + x];
    else for (let y = 0; y < H; y++) line[y] = grid[y * W + idx];
    const { list } = linePlacements(line, L, isRow ? rows[idx] : cols[idx], 160);
    // order placements by agreement with marginals + known-neighbour majority
    const scored = list.map((pl) => {
      let sc = rng() * 2;
      for (let i = 0; i < L; i++) {
        const cell = isRow ? idx * W + i : i * W + idx;
        if (grid[cell] !== U) continue;
        sc += pl[i] === F ? p[i] : 1 - p[i];
        const y = (cell / W) | 0, x = cell % W;
        let f = 0, e = 0;
        if (x > 0) grid[cell - 1] === F ? f++ : grid[cell - 1] === E ? e++ : 0;
        if (x < W - 1) grid[cell + 1] === F ? f++ : grid[cell + 1] === E ? e++ : 0;
        if (y > 0) grid[cell - W] === F ? f++ : grid[cell - W] === E ? e++ : 0;
        if (y < H - 1) grid[cell + W] === F ? f++ : grid[cell + W] === E ? e++ : 0;
        sc += (pl[i] === F ? f - e : e - f) * 0.3;
      }
      return [sc, pl];
    });
    scored.sort((a, b) => b[0] - a[0]);
    for (const [, pl] of scored) {
      const g = grid.slice();
      for (let i = 0; i < L; i++) g[isRow ? idx * W + i : i * W + idx] = pl[i];
      const r = search(ctx, g, budget, nodes, depth + 1, rng);
      if (r === 'solved') { grid.set(g); return 'solved'; }
      if (r === 'budget') return 'budget';
    }
    return 'contra';
  }
  // Many placements: branch on the most biased unknown cell of this line
  // (or the probing hint when it lies in this line), majority value first.
  let cell = -1, cellP = 0.5, bestBias = -1;
  for (let i = 0; i < L; i++) {
    const c = isRow ? idx * W + i : i * W + idx;
    if (grid[c] !== U) continue;
    const bias = Math.abs(p[i] - 0.5) + rng() * 0.05;
    if (bias > bestBias) { bestBias = bias; cell = c; cellP = p[i]; }
  }
  if (hint >= 0 && grid[hint] === U) {
    const hy = (hint / W) | 0, hx = hint % W;
    if ((isRow && hy === idx) || (!isRow && hx === idx)) { cell = hint; cellP = p[isRow ? hx : hy]; }
  }
  const first = cellP >= 0.5 ? F : E;
  for (const v of [first, first === F ? E : F]) {
    const g = grid.slice(); g[cell] = v;
    const r = search(ctx, g, budget, nodes, depth + 1, rng);
    if (r === 'solved') { grid.set(g); return 'solved'; }
    if (r === 'budget') return 'budget';
  }
  return 'contra';
}

function makeRng(seed) {
  let s = seed >>> 0 || 1;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
export function puzzleSeed(pz) {
  let h = 2166136261;
  const mix = (n) => { h ^= n + 1; h = Math.imul(h, 16777619); };
  mix(pz.W); mix(pz.H);
  for (const r of pz.rows) { mix(r.length); for (const v of r) mix(v); }
  for (const c of pz.cols) { mix(c.length); for (const v of c) mix(v); }
  return h >>> 0;
}

const luby = (i) => {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
};

// Solve one puzzle within `budgetTotal` uncached line solves, restarting
// with Luby node budgets and reseeded tie-breaking. The line cache persists
// across restarts of the same puzzle.
export function solvePuzzle(pz, budgetTotal) {
  const ctx = makeCtx(pz);
  const seed = puzzleSeed(pz);
  const budget = { left: budgetTotal };
  let best = null, bestKnown = -1;
  for (let restart = 1; budget.left > 0; restart++) {
    const grid = new Int8Array(pz.W * pz.H);
    const nodes = { left: 700 * luby(restart) };
    const s = search(ctx, grid, budget, nodes, 0, makeRng(seed + restart * 7919));
    if (s === 'solved') return grid;
    let known = 0;
    for (const c of grid) if (c !== U) known++;
    if (known > bestKnown) { bestKnown = known; best = grid; }
    if (s === 'contra') break;
  }
  return best ?? new Int8Array(pz.W * pz.H);
}

export function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

// ---------- driver ----------
// CDCL SAT over the band-pruned automaton encoding does the solving; the
// DFS line search remains only as a fallback grid builder for puzzles the
// SAT budget could not finish (its propagated cells plus a marginal fill
// still produce a format-valid grid). Budgets count SAT conflicts, never
// wall time, so output is byte-identical across runs.
function fallbackGrid(pz) {
  const ctx = makeCtx(pz);
  const grid = new Int8Array(pz.W * pz.H);
  propagate(ctx, grid, { left: 20000 });
  const pSum = new Float64Array(pz.W * pz.H);
  const line = new Int8Array(Math.max(pz.W, pz.H));
  const p = new Float64Array(Math.max(pz.W, pz.H));
  for (let y = 0; y < pz.H; y++) {
    for (let x = 0; x < pz.W; x++) line[x] = grid[y * pz.W + x];
    lineStats(line, pz.W, pz.rows[y], p);
    for (let x = 0; x < pz.W; x++) pSum[y * pz.W + x] += p[x];
  }
  for (let x = 0; x < pz.W; x++) {
    for (let y = 0; y < pz.H; y++) line[y] = grid[y * pz.W + x];
    lineStats(line, pz.H, pz.cols[x], p);
    for (let y = 0; y < pz.H; y++) pSum[y * pz.W + x] += p[y];
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) grid[i] = pSum[i] >= 1 ? F : E;
  return grid;
}

if (!process.env.MAKEFUN_LIB) {
  const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(IN).sort();
  const puzzles = ids.map((id) => readPuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')));
  const grids = new Array(ids.length).fill(null);
  // Conflict pool for the whole set, spent smallest-area first (cheap
  // puzzles finish in tens of conflicts; the mid tier needs ~12k), then
  // the remainder is split among the large puzzles with rollover: a large
  // puzzle that solves early frees its unused share for the rest.
  let pool = 55000;
  const order = ids.map((_, i) => i).sort((a, b) => puzzles[a].W * puzzles[a].H - puzzles[b].W * puzzles[b].H);
  const trySat = (i, cap) => {
    const stats = {};
    const g = satSolve(puzzles[i], cap, makeRng(puzzleSeed(puzzles[i])), stats);
    pool -= Math.min(cap, stats.conflicts ?? cap);
    if (g && verify(puzzles[i], g)) { grids[i] = g; return true; }
    return false;
  };
  for (const i of order) {
    if (puzzles[i].W * puzzles[i].H < 2500) trySat(i, Math.min(20000, pool));
  }
  const large = order.filter((i) => !grids[i]);
  for (let n = 0; n < large.length; n++) {
    const i = large[n];
    const share = Math.floor(pool / (large.length - n));
    if (share > 0) trySat(i, share);
  }
  for (let n = 0; n < ids.length; n++) if (!grids[n]) grids[n] = fallbackGrid(puzzles[n]);
  for (let n = 0; n < ids.length; n++) {
    const pz = puzzles[n], grid = grids[n];
    const lines = [];
    for (let y = 0; y < pz.H; y++) {
      let row = '';
      for (let x = 0; x < pz.W; x++) row += grid[y * pz.W + x] === F ? '#' : '.';
      lines.push(row);
    }
    mkdirSync(join(OUT, ids[n]), { recursive: true });
    writeFileSync(join(OUT, ids[n], 'solution.txt'), lines.join('\n') + '\n');
  }
}
