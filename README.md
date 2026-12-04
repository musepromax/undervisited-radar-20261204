# Undervisited Radar

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/musepromax/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/musepromax/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for make.fun's [Undervisited Radar](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty: given one snapshot of Roblox game records, it ranks the eligible games (under 25,000 total visits) most likely to pass 100,000 visits within the 30 days after the snapshot, likeliest first, at most 10 picks.

## Run

```sh
node main.ts
```

The program reads the snapshot JSON from `/input/<id>.in` and writes its answer to `/output/<id>.out`. For a local check, copy a snapshot to `/input/<id>.in` first (the paths are the ones the grader mounts).

## How it ranks

For every eligible game it looks at the shape of its 14-day visit history, not just its level:

- **Sustained growth beats a spike.** It fits the log-linear trend of the last 7 days and measures how smooth that rise is (R² of the fit), the biggest single-day jump, and the worst single-day drop. A smooth, steady climb scores high; a game whose visits jump several-fold in a single day and then fade is a one-day spike and is never picked.
- **Level versus what is needed.** It compares the recent daily level with the daily average the game still needs to reach 100,000 visits, so a game already close to the bar needs less growth to get there.
- **Staying power.** The share of visits that became favorites and the average session length nudge the score up; very old games are discounted, since their growth has usually faded.
- **The week itself.** It measures the whole platform's drift (total daily visits in the second week of the snapshot versus the first). In a cold week where nothing is rising, it answers with an empty list instead of guessing.

The features feed a small logistic model whose weights were fitted on the kit's twelve public practice snapshots, and the picks are cut off by a confidence threshold that is lower in hot weeks (when many games break out) than in quiet ones. The list is never longer than the number of breakouts the model itself expects (the sum of its probabilities over all eligible games) — naming extra games past that only dilutes the score.

## License

MIT. See [LICENSE](LICENSE).
