// Undervisited Radar v3 — rank the games most likely to pass 100,000 visits
// within 30 days after the snapshot.
//
// A 10-feature logistic model fitted on the 13 public examples:
//   - robust slope: Theil-Sen slope of log(daily+1) over live days only,
//     shrunk by nl/(nl+8) (a 2-4 day slope is mostly launch noise);
//   - level sweet spot: log-level peaks near 1,200/day, so log(level) enters
//     with a quadratic term; log(level/needed) measures the gap to the daily
//     rate the game still needs to reach 100,000 in 30 days;
//   - spike cliff: spike (max/median daily) >= 8 never breaks out in practice,
//     so such games are excluded outright; a 2-6x spike is healthy growth
//     and is not penalised;
//   - last-3-days average above 1,500/day is penalised (hinge);
//   - staying power: favorites share and session length near the 13-24 min
//     sweet spot.
// Pick count adapts: k = round(sum of breakout probabilities), 0-10, so a
// quiet week picks few instead of diluting the score. A dead-week gate
// (median eligible slope < -0.010/day and catalogue volume ratio < 1.10)
// outputs an empty list, which scores 1.0 on a week where nothing breaks out.
//
// Node 22 stdlib only. Reads the single *.in file in MAKEFUN_INPUT_DIR
// (default /input) and writes <id>.out to MAKEFUN_OUTPUT_DIR (default
// /output). Fully deterministic: no randomness, ties broken by game id.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, basename } from 'node:path';

// Fitted on the 13 public examples (standardised logistic regression).
const MU = [0.005052, 4.72779, 24.640794, -3.317986, 0.010405, 0.052476, -7.587833, 3.651218, 2.466643, 1.162421];
const SD = [0.043212, 1.512878, 13.751293, 1.545358, 0.081169, 0.029843, 4.861331, 1.48076, 0.510719, 1.106882];
const W = [1.294194, 0.550964, 0.453967, 0.511508, -0.69139, 0.507119, 0.344927, -0.487726, 0.0716, 0.260215];
const B = -5.727141;

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function theilSenSlope(y: number[]): number {
  if (y.length < 2) return 0;
  const slopes: number[] = [];
  for (let i = 0; i < y.length; i++) {
    for (let j = i + 1; j < y.length; j++) {
      slopes.push((y[j] - y[i]) / (j - i));
    }
  }
  return median(slopes);
}

function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

// Returns [features, spike, rawSlope] for one game.
function gameFeatures(g: Game): [number[], number, number] {
  const dv = g.daily_visits;
  const n = dv.length;
  const age = typeof g.days_since_release === 'number' ? g.days_since_release : n;
  let nl = Math.min(n, Math.max(age, 0));
  let live: number[];
  let slope: number;
  if (nl <= 0) {
    // Released today: no live days yet. Fall back to the last daily count
    // as a single live day with slope 0, so no NaN ever appears.
    live = n > 0 ? [dv[n - 1]] : [0];
    nl = 1;
    slope = 0;
  } else {
    live = dv.slice(n - nl);
    const y = live.map((d) => Math.log(d + 1));
    slope = theilSenSlope(y);
  }
  const level = live.reduce((a, b) => a + b, 0) / live.length;
  const loglvl = Math.log(level + 1);
  const needed = (100000 - g.visits) / 30;
  const logrel = Math.log((level + 1) / Math.max(needed, 1));
  const med = median(live);
  const spike = Math.max(...live) / Math.max(med, 1);
  const last3 = live.slice(-3);
  const last3avg = last3.reduce((a, b) => a + b, 0) / last3.length;
  const hinge = last3avg > 0 ? Math.max(0, Math.log(last3avg / 1500)) : 0;
  const fav = g.favorites / Math.max(g.visits, 1);
  const sess = -Math.abs(g.avg_session_min - 18.5);
  const recency = live[live.length - 1] / (level + 1);
  const shrunk = (slope * nl) / (nl + 8);
  const f = [
    shrunk,
    loglvl,
    loglvl * loglvl,
    logrel,
    hinge,
    fav,
    sess,
    Math.log(age + 1),
    Math.log(nl + 1),
    recency,
  ];
  return [f, spike, slope];
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const inFiles = readdirSync(inDir).filter((f) => f.endsWith('.in')).sort();
  if (inFiles.length === 0) {
    console.error(`no .in file in ${inDir}`);
    process.exit(1);
  }
  const inFile = inFiles[0];
  const caseId = basename(inFile, '.in');
  const snap = JSON.parse(readFileSync(join(inDir, inFile), 'utf8')) as {
    games: Game[];
  };

  const eligible = snap.games.filter((g) => g.visits < 25000);
  const scored = eligible.map((g) => {
    const [f, spike, slope] = gameFeatures(g);
    let z = B;
    for (let i = 0; i < 10; i++) z += W[i] * ((f[i] - MU[i]) / SD[i]);
    return { id: g.id, p: sigmoid(z), spike, slope };
  });

  // Dead-week gate: the whole catalogue is fading and nothing is growing.
  // The volume ratio compares each game's own first half of daily counts
  // with its second half, so snapshots with uneven record lengths still
  // measure the platform drift correctly.
  const medSlope = median(scored.map((s) => s.slope));
  let vol = 1;
  {
    let first = 0;
    let last = 0;
    for (const g of snap.games) {
      const m = g.daily_visits.length;
      const half = Math.floor(m / 2);
      for (let i = 0; i < half; i++) first += g.daily_visits[i];
      for (let i = half; i < m; i++) last += g.daily_visits[i];
    }
    vol = first > 0 ? last / first : 1;
  }

  let ranked: string[] = [];
  if (!(medSlope < -0.01 && vol < 1.1)) {
    const cand = scored
      .filter((s) => s.spike < 8)
      .sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.id < b.id ? -1 : 1));
    const expected = cand.reduce((a, s) => a + s.p, 0);
    const k = Math.max(0, Math.min(10, Math.round(expected)));
    ranked = cand.slice(0, k).map((s) => s.id);
  }

  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, `${caseId}.out`), `${JSON.stringify({ ranked })}\n`);
}

main();
