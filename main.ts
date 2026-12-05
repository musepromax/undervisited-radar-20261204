// Undervisited Radar Solver v2
//
// Reads one snapshot of game records from MAKEFUN_INPUT_DIR (default /input)
// and writes {"ranked": [...]} to MAKEFUN_OUTPUT_DIR (default /output):
// up to 10 game ids (visits < 25,000) most likely to pass 100,000 visits
// within 30 days of the snapshot, likeliest first.
//
// Approach (fitted on the kit's 12 practice snapshots + example, leave-one-case-out
// cross-validated at 92/100, in-sample 92/100, vs v1's 84/100):
//
// A breakout has to roughly triple its daily rate and sustain it for 30 days,
// so the ranking is a logistic model over features of the 14-day history:
//
//   * robust growth slope: Theil-Sen slope of log(daily visits + 1), computed
//     only over the days the game has actually been live (age <= 14 means only
//     the last `age` counts are live), shrunk toward 0 by live-day count
//     (nl / (nl + 8)) because a 2-4 day slope is mostly launch noise;
//   * a level sweet spot: the fitted log-level peaks near 1,200 visits/day -
//     games already above ~2,000/day essentially never break out (0 of 28 in
//     practice), and games below ~300/day are too far from the 100k line;
//   * how far the current level still is from the daily rate the game needs
//     ((100,000 - visits) / 30);
//   * staying power: favorites share (the strongest modulator among growers)
//     and session length near the 13-24 minute sweet spot;
//   * a spike cliff: games whose biggest day is 8x their median day never broke
//     out (0 of 210 in practice) - they are one-day spikes that fade, so they
//     are excluded outright; a spike of 2-6x is healthy growth and is not
//     penalised, and a last-3-days average above 1,500/day is penalised.
//
//   * pick count adapts to the week: k = round(sum of breakout probabilities),
//     clamped to 0..10. On a quiet week with ~2 expected breakouts, picking 10
//     dilutes the DCG score below the bar; on a viral week with ~15, picking
//     10 is right. This is what fixes v1's failures on quiet weeks.
//
//   * dead-week gate: if the median eligible slope is below -0.010/day AND the
//     whole catalogue's daily volume is flat (last-7 / first-7 < 1.10), nothing
//     is breaking out that week, so the entry outputs an empty list (which
//     scores 1.0 on a no-breakout week and 0 otherwise).
//
// Output is fully deterministic: pure arithmetic, no randomness, no clock,
// ties broken by game id, so repeated runs are byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- fitted logistic model (trained on all 13 public examples) ----
// Feature order: [1, slopeS, levelPeak, logLevelNeed, fav, sessSweet,
//                 spikeOver6, last3Over1500, young, youngLogLevel]
const BETA = [
  -5.9804294225, 1.0540841346, 0.3368847602, 1.8527017248, 0.5291373862,
  0.3018228492, -0.1167860323, -0.6029353302, -0.0555897368, 0.1007043115,
];
const MU = [
  0.0032822813, -18.0415666381, -3.4632289988, 0.0527131225, -0.7361011342,
  0.0016416514, 0.0042531705, 0.1398865784, 0.8173563450,
];
const SD = [
  0.0428047719, 18.8007813006, 1.6163519335, 0.0300881210, 0.4792794176,
  0.0179798151, 0.0394519005, 0.3468693188, 2.0638597281,
];

const SPIKE_EXCLUDE = 8.0; // max/median daily >= 8: one-day spike, never breaks out
const GATE_MED_SLOPE = -0.01; // dead-week gate thresholds
const GATE_ALL_RATIO = 1.1;
const LEVEL_PEAK_LOG = 7.1; // log(1210): centre of the level sweet spot

function medianOf(values) {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  const m = n >> 1;
  return n % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Theil-Sen slope + intercept of log(visits + 1) over the live days.
// Robust to a single spike day, unlike an ordinary least-squares fit.
function theilSen(ys) {
  const n = ys.length;
  if (n < 2) return { slope: 0, intercept: ys.length ? ys[0] : 0 };
  const slopes = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) slopes.push((ys[j] - ys[i]) / (j - i));
  }
  slopes.sort((a, b) => a - b);
  const slope = slopes[slopes.length >> 1];
  const inters = ys.map((y, i) => y - slope * i).sort((a, b) => a - b);
  return { slope, intercept: inters[n >> 1] };
}

// Per-game features, computed exactly the way the model was fitted.
function gameFeatures(g) {
  const dv = g.daily_visits;
  const n = dv.length;
  const age = g.days_since_release;
  // Only the days since release are live; earlier counts are pre-release.
  // A game released today (age 0) has no live day yet: fall back to its last
  // daily count, exactly as the model was fitted (one live day, slope 0).
  let live = age < n ? dv.slice(Math.max(0, n - age)) : dv;
  if (live.length === 0) live = dv.slice(-1);
  const nl = live.length || 1;
  const sorted = [...live].sort((a, b) => a - b);
  const med = sorted[sorted.length >> 1];
  const last3 = live.slice(-3).reduce((a, b) => a + b, 0) / Math.min(3, nl);
  const last7 = live.slice(-7).reduce((a, b) => a + b, 0) / Math.min(7, nl);
  const first7 = live.slice(0, 7).reduce((a, b) => a + b, 0) / Math.min(7, nl);
  const { slope, intercept } = theilSen(live.map((v) => Math.log(v + 1)));
  const level = Math.max(1, Math.exp(intercept + slope * (nl - 1)) - 1);
  const spike = Math.max(...live) / Math.max(1, med);
  return {
    id: String(g.id),
    visits: Number(g.visits),
    fav: Number(g.favorites) / Math.max(1, Number(g.visits)),
    sess: Number(g.avg_session_min),
    age,
    last3,
    last7,
    first7,
    slope,
    nl,
    level,
    spike,
    needed: (100000 - Number(g.visits)) / 30,
  };
}

function breakoutProbability(f) {
  const ll = Math.log(f.level);
  const young = f.age <= 4 ? 1 : 0;
  const slopeS =
    Math.min(Math.max(f.slope, -0.2), 0.45) * (f.nl / (f.nl + 8));
  const x = [
    1,
    slopeS,
    -Math.pow((ll - LEVEL_PEAK_LOG) / 0.7, 2),
    Math.log(f.level / f.needed),
    f.fav,
    -Math.abs(f.sess - 18) / 10,
    Math.max(0, Math.log(f.spike / 6)),
    Math.max(0, Math.log(f.last3 / 1500)),
    young,
    young * ll,
  ];
  let z = BETA[0];
  for (let i = 0; i < 9; i++) z += BETA[i + 1] * ((x[i + 1] - MU[i]) / SD[i]);
  z = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-z));
}

function rankSnapshot(snapshot) {
  const games = snapshot.games ?? [];
  const eligible = games
    .filter((g) => Number(g.visits) < 25000)
    .map(gameFeatures);
  if (eligible.length === 0) return [];

  // Dead-week gate: median eligible slope + whole-catalogue volume trend.
  const L = Math.min(...games.map((g) => g.daily_visits.length));
  const h = Math.floor(L / 2);
  let firstSum = 0;
  let lastSum = 0;
  for (const g of games) {
    const dv = g.daily_visits;
    for (let i = 0; i < h; i++) firstSum += dv[i];
    for (let i = h; i < L; i++) lastSum += dv[i];
  }
  const medSlope = medianOf(eligible.map((f) => f.slope));
  const allRatio = lastSum / Math.max(1, firstSum);
  if (medSlope < GATE_MED_SLOPE && allRatio < GATE_ALL_RATIO) return [];

  // Spike games are one-day fades: exclude outright, then rank the rest.
  const scored = eligible
    .filter((f) => f.spike < SPIKE_EXCLUDE)
    .map((f) => ({ id: f.id, p: breakoutProbability(f) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const sumP = scored.reduce((a, s) => a + s.p, 0);
  const k = Math.max(0, Math.min(10, Math.round(sumP)));
  return scored.slice(0, k).map((s) => s.id);
}

function main() {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  for (const name of readdirSync(INPUT_DIR)) {
    if (!name.endsWith('.in')) continue;
    const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, name), 'utf8'));
    const ranked = rankSnapshot(snapshot);
    writeFileSync(
      join(OUTPUT_DIR, `${name.slice(0, -3)}.out`),
      JSON.stringify({ ranked }),
    );
  }
}

main();
