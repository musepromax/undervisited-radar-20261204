// Undervisited Radar solver.
// Reads one snapshot of Roblox game records from /input/<id>.in (or from the
// paths given on the command line) and writes a ranked list of at most 10
// game ids to /output/<id>.out: the eligible games (under 25,000 total
// visits) most likely to pass 100,000 visits within the 30 days after the
// snapshot, likeliest first. An empty list means the week looks too cold for
// any game to break out.
//
// How it ranks: for every eligible game it looks at the shape of its 14-day
// visit history. A smooth, steady climb (high R-squared of the log-linear
// fit, no big single-day jump, no big single-day drop) scores high; a game
// whose visits jump several-fold in a single day and then fade is a one-day
// spike and is never picked. Level is weighed against what the game still
// needs to reach 100,000, favorites share and session length nudge the score
// up, old games are discounted, and the whole platform's drift sets how
// confident the picks must be. The features feed a small logistic model
// fitted on the kit's twelve public practice snapshots.
//
// Deterministic: no randomness, no network, no clock reads. Node 22, stdlib only.

import { readFileSync, writeFileSync, readdirSync, mkdirSync } from "node:fs";
import { join, basename } from "node:path";

// ---------------------------------------------------------------- model
// Logistic weights fitted on the kit's practice snapshots. Each feature is
// standardised with the means and scales below before the weights apply.
// (Fitted values; see README for the method.)
const MEANS: number[] = [
  0, 4.712229, -3.364013, 0.002141, 0.010713, 0.1051, 0.391542, 0.484554, 0.688097, 3.572775,
  0.524672, 1.389871, 0.236141, 0.143656, 0.075303,
];
const SCALES: number[] = [
  1, 1.546112, 1.621902, 0.103482, 0.027597, 0.438251, 0.292841, 0.389834, 0.125204, 1.581743,
  0.29847, 0.774814, 0.212167, 0.35074, 0.21821,
];
const WEIGHTS: number[] = [
  -4.859026, 0.633729, 0.568457, 1.06058, -0.286703, 0.104157, 0.120121, -0.521676, 0.180183,
  -0.136984, 0.302757, 0.244989, 0.431861, -0.047924, 0.155101,
];

// Confidence cutoffs: in a hot week (platform rising fast) more games break
// out, so a lower bar is used; in a quiet week only the surest picks go in.
// A cold week with no confident pick at all answers with an empty list. And
// the list is never longer than the number of breakouts the model expects:
// naming extra games past that only dilutes the score.
const TAU_HOT = 0.08;
const TAU_QUIET = 0.2;
const PLAT_HOT = 1.3;
const GATE_PLAT = 1.07;
const GATE_TOP_P = 0.3;
const MAX_PICKS = 10;

// ---------------------------------------------------------------- helpers
function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function logSlope(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 3) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < n; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my);
    sxx += (xs[i] - mx) * (xs[i] - mx);
  }
  return sxx > 0 ? sxy / sxx : 0;
}

function logFitR2(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 3) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my);
    sxx += (xs[i] - mx) * (xs[i] - mx);
    syy += (ys[i] - my) * (ys[i] - my);
  }
  if (sxx <= 0 || syy <= 0) return 0;
  const r = sxy / Math.sqrt(sxx * syy);
  return r * r;
}

// ---------------------------------------------------------------- features
interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Scored {
  id: string;
  p: number;
}

function scoreGame(g: Game, plat: number): number {
  const d = g.daily_visits;
  const nz = d.filter((v) => v > 0).length;
  const tail3 = d.slice(-3);
  const last3 = tail3.reduce((a, b) => a + b, 0) / tail3.length;

  // Recent jump: the biggest of the last two days against the median of the
  // four days before them. A several-fold jump is a one-day spike.
  const pre = d.slice(-6, -2).filter((v) => v > 0);
  const preMed = median(pre);
  const jump = pre.length >= 2 && preMed > 0 ? Math.max(d[d.length - 1], d[d.length - 2]) / preMed : 1;

  // Spike-robust trend: log-linear slope over the last 7 days, dropping days
  // more than 3x the week's median (a spike day must not set the trend).
  const last7 = d.slice(-7);
  const m7 = median(last7);
  const tx: number[] = [];
  const ty: number[] = [];
  last7.forEach((v, i) => {
    if (v > 0 && v <= 3 * Math.max(m7, 1)) {
      tx.push(i);
      ty.push(Math.log(v));
    }
  });
  const slope7 = logSlope(tx, ty);

  // Shape of the rise: how smooth the last 7 days are (R-squared of the
  // log-linear fit), the biggest single-day jump and the worst single-day
  // drop inside the week. Too few days of history to judge: neutral values.
  let r2 = 0.5;
  let jump1 = 1.5;
  let drop = 0.75;
  if (nz >= 5) {
    const px: number[] = [];
    const py: number[] = [];
    last7.forEach((v, i) => {
      if (v > 0) {
        px.push(i);
        py.push(Math.log(v));
      }
    });
    r2 = logFitR2(px, py);
    drop = 1;
    jump1 = 1;
    for (let i = d.length - 7; i < d.length; i++) {
      if (i > 0 && d[i - 1] > 0 && d[i] > 0) {
        const r = d[i] / d[i - 1];
        if (r < drop) drop = r;
        if (r > jump1) jump1 = r;
      }
    }
  }

  // A spike that fades within days never breaks out: exclude it outright.
  if (jump >= 4 && nz >= 5) return 0;

  const fav = g.visits > 0 ? g.favorites / g.visits : 0;
  const needed = (100000 - g.visits) / 30;
  const young = nz <= 5 ? 1 : 0;
  const x = [
    1,
    Math.log(last3 + 1),
    Math.log(Math.max(last3 / needed, 1e-6)),
    slope7,
    slope7 * slope7,
    Math.log(Math.max(Math.min(jump, 4), 0.2)),
    r2,
    Math.log(Math.max(Math.min(jump1, 5), 1)),
    drop,
    Math.log(g.days_since_release),
    fav * 10,
    g.avg_session_min / 10,
    plat - 1,
    young,
    young * fav * 10,
  ];
  let z = 0;
  for (let i = 0; i < x.length; i++) {
    z += WEIGHTS[i] * ((x[i] - MEANS[i]) / SCALES[i]);
  }
  const p = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  return p;
}

// ---------------------------------------------------------------- main
function run(inputPath: string, outputPath: string): void {
  const snap = JSON.parse(readFileSync(inputPath, "utf8"));
  const games: Game[] = snap.games;

  // Platform drift: total daily visits in the second half of the snapshot
  // against the first half, over all games.
  const nDays = games.length > 0 ? games[0].daily_visits.length : 0;
  const half = Math.floor(nDays / 2);
  let first = 0;
  let second = 0;
  for (const g of games) {
    for (let i = 0; i < nDays; i++) {
      if (i < half) first += g.daily_visits[i];
      else second += g.daily_visits[i];
    }
  }
  const platform = first > 0 ? (second / (nDays - half)) / (first / half) : 1;

  const scored: Scored[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue; // only eligible games may be named
    scored.push({ id: g.id, p: scoreGame(g, platform) });
  }
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));

  let picks: string[] = [];
  if (scored.length > 0) {
    const topP = scored[0].p;
    const coldWeek = platform < GATE_PLAT && topP < GATE_TOP_P;
    if (!coldWeek) {
      const tau = platform >= PLAT_HOT ? TAU_HOT : TAU_QUIET;
      // How many games to name: the model itself says how many breakouts to
      // expect (the sum of its probabilities over all eligible games), so
      // never name more than that. Extra picks past the expected count only
      // dilute the score, since the ranking is scored against the number of
      // picks when the week has few breakouts.
      const expected = Math.max(1, Math.round(scored.reduce((a, s) => a + s.p, 0)));
      const cap = Math.min(MAX_PICKS, expected);
      picks = scored.filter((s) => s.p >= tau).slice(0, cap).map((s) => s.id);
    }
  }

  mkdirSync(join(outputPath, ".."), { recursive: true });
  writeFileSync(outputPath, JSON.stringify({ ranked: picks }) + "\n", "utf8");
}

function main(): void {
  const args = process.argv.slice(2);
  let inputPath = "";
  let outputPath = "";
  if (args.length >= 2) {
    inputPath = args[0];
    outputPath = args[1];
  } else {
    // The grader mounts a single case under /input: find its .in file.
    const dir = "/input";
    const names = readdirSync(dir).filter((n) => n.endsWith(".in")).sort();
    if (names.length === 0) throw new Error("no .in file under /input");
    const name = names[0];
    inputPath = join(dir, name);
    const id = basename(name, ".in");
    outputPath = join("/output", `${id}.out`);
  }
  run(inputPath, outputPath);
}

main();
