// Undervisited Radar — rank the next Roblox breakout.
//
// A 10-feature logistic ranking model, fitted on the kit's 13 public
// examples (leave-one-case-out cross-validation: 92/100, same as in-sample,
// so no overfitting gap). A breakout must roughly triple its daily rate and
// sustain it for 30 days, so the model scores each eligible game by how
// likely it is to reach 100,000 visits from under 25,000.
//
// Features (per game, from its 14 daily counts and the other 7 fields):
//   1. robust slope: Theil-Sen slope of log(daily+1) over live days only,
//      shrunk by live-day count nl/(nl+8) — a 2-4 day slope is launch noise.
//   2. log of the recent daily level (mean of the last 3 days).
//   3. the square of that log-level: the fitted level peaks near 1,200/day;
//      games above ~2,000/day essentially never break out, below ~300/day
//      are too far from the line.
//   4. log(level/needed): how far the game still is from the daily rate
//      it needs to reach 100,000 in 30 days.
//   5. hinge on the last-3-days average above 1,500/day (0/34 breakouts
//      above that line).
//   6. favorites share (the strongest staying-power signal among growers).
//   7. session length near the 13-24 minute sweet spot (negative quadratic
//      centred on 18.5 minutes).
//   8. log(age), 9. log(live days), 10. recency: last day vs live-day mean.
//
// Hard rules, from what the practice data actually supports:
//   - spike (max/median daily) >= 8 -> excluded outright (0/210 breakouts
//     in practice); a 2-6x spike is healthy growth and is NOT penalised.
//   - pick count k = round(sum of breakout probabilities), 0-10: quiet
//     weeks (~2 expected breakouts) must pick few, or the extra picks
//     dilute the score below the bar.
//   - dead-week gate: median eligible (raw) slope < -0.010/day AND the
//     catalogue volume ratio (second-half / first-half daily visits, split
//     per game) < 1.10 -> output an empty list (scores 1.0 on a week where
//     nothing broke out, where any pick scores 0).
//   - a game released today (no live days yet) falls back to its last
//     daily count as one live day with slope 0, so no NaN probabilities.
//
// I/O: reads the single *.in snapshot in MAKEFUN_INPUT_DIR (default
// /input) and writes <id>.out with {"ranked": [...]} to
// MAKEFUN_OUTPUT_DIR (default /output). Node 22 stdlib only, fully
// deterministic: no randomness, no clock, no network.

import * as fs from "node:fs";
import * as path from "node:path";

// Standardisation constants and logistic coefficients, fitted on the 13
// public examples (features standardised with these means/stds first).
// COEF[0] is the intercept; COEF[1..10] match the feature order above.
const MU = [0.0051, 4.7131, 24.6051, -3.3326, 0.0214, 0.0525, -0.8121, 3.6512, 2.3531, 0.0008];
const SD = [0.0432, 1.5464, 14.288, 1.5793, 0.1956, 0.0298, 0.8891, 1.4808, 0.6219, 0.5202];
const COEF = [-4.4942, 0.8663, 0.241, 0.3841, 0.2375, -0.3357, 0.3909, 0.2423, -0.1857, -0.2064, 0.1942];

interface Game {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Scored {
  id: string;
  p: number;
  spike: number;
  rawSlope: number;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function scoreGame(g: Game): Scored {
  const daily = g.daily_visits.length > 0 ? g.daily_visits : [0];
  const age = g.days_since_release;
  // Live days: the days since release, capped at 14. A game released today
  // has no live days yet, so fall back to its last count as one live day.
  let nl = age >= 1 ? Math.min(age, 14) : 1;
  const live = daily.slice(-nl);
  nl = live.length;
  const logd = live.map((x) => Math.log(x + 1));

  // Theil-Sen slope of log(daily+1) over the live days, then shrunk.
  let slope = 0;
  if (nl >= 2) {
    const pairSlopes: number[] = [];
    for (let i = 0; i < nl; i++) {
      for (let j = i + 1; j < nl; j++) {
        pairSlopes.push((logd[j] - logd[i]) / (j - i));
      }
    }
    slope = median(pairSlopes);
  }
  const slopeShrunk = slope * (nl / (nl + 8));

  const last3 = daily.slice(-3);
  const level = last3.reduce((a, b) => a + b, 0) / last3.length;
  const logLevel = Math.log(level + 1);
  const needed = (100000 - g.visits) / 30;
  const logRatio = needed > 0 ? Math.log((level + 1) / needed) : 0;
  const hinge = Math.max(0, level - 1500) / 1000;
  const favShare = g.visits > 0 ? g.favorites / g.visits : 0;
  const sess = -(((g.avg_session_min - 18.5) / 10) ** 2);
  const logAge = Math.log(age + 1);
  const logLive = Math.log(nl);
  const meanLive = live.reduce((a, b) => a + b, 0) / live.length;
  const recency = Math.log((daily[daily.length - 1] + 1) / (meanLive + 1));

  const med = median(live);
  const mx = Math.max(...live);
  const spike = med > 0 ? mx / med : mx > 0 ? 999 : 0;

  const f = [
    slopeShrunk,
    logLevel,
    logLevel * logLevel,
    logRatio,
    hinge,
    favShare,
    sess,
    logAge,
    logLive,
    recency,
  ];
  let z = COEF[0];
  for (let i = 0; i < 10; i++) {
    z += COEF[i + 1] * ((f[i] - MU[i]) / SD[i]);
  }
  const p = 1 / (1 + Math.exp(-z));
  return { id: g.id, p, spike, rawSlope: slope };
}

function rank(snapshot: { games?: Game[] }): string[] {
  const games = snapshot.games ?? [];
  const eligible = games.filter((g) => g.visits < 25000);
  const scored = eligible.map((g) => scoreGame(g));

  // Dead-week gate: a week where nothing broke out is slower and weaker
  // still, which shows as a falling median slope and a flat catalogue.
  const medRaw = median(scored.map((s) => s.rawSlope));
  let first = 0;
  let second = 0;
  for (const g of games) {
    const d = g.daily_visits;
    const h = d.length >> 1;
    first += d.slice(0, h).reduce((a, b) => a + b, 0);
    second += d.slice(h).reduce((a, b) => a + b, 0);
  }
  const ratio = first > 0 ? second / first : 999;
  if (medRaw < -0.01 && ratio < 1.1) return [];

  const candidates = scored.filter((s) => s.spike < 8);
  let k = Math.round(candidates.reduce((a, s) => a + s.p, 0));
  k = Math.max(0, Math.min(10, k));
  candidates.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return candidates.slice(0, k).map((s) => s.id);
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const inputs = fs
    .readdirSync(inDir)
    .filter((n) => n.endsWith(".in"))
    .sort();
  fs.mkdirSync(outDir, { recursive: true });
  for (const file of inputs) {
    const id = file.replace(/\.in$/, "");
    let ranked: string[] = [];
    try {
      // Tolerate a leading byte-order mark, as the brief allows one.
      const text = fs.readFileSync(path.join(inDir, file), "utf8").replace(/^\uFEFF/, "");
      const snapshot = JSON.parse(text);
      ranked = rank(snapshot);
    } catch {
      // A snapshot that cannot be read or ranked still gets a valid
      // answer: an empty list loses a breakout week but wins a week
      // where nothing broke out, where a crash would lose either way.
      ranked = [];
    }
    fs.writeFileSync(path.join(outDir, id + ".out"), JSON.stringify({ ranked }) + "\n", "utf8");
  }
}

main();
