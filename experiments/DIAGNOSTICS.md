# Diagnostics, observability & attribution

Tooling to answer **where and why the bot loses**, so strength work targets a
measured weakness instead of guessing levers. Built after 046/050/051 — three
intervention-first experiments that each lost at a ceiling we did not understand.

The guiding split:

- **Observability** — capture what the search actually saw and did, per decision.
- **Attribution** — assign each loss to *luck* (unwinnable even for a high-budget
  oracle) vs *misplay* (win-rate the bot conceded that the oracle kept), and
  localize misplays by game phase and move type.
- **Diagnostics** — aggregate it into a report that points at the next lever.

Nothing here changes search behavior; it is pure instrumentation over the public
API (`top_moves`, `estimated_value`, `last_search_stats`, `try_enumerate_*`).

## 1. `trace-games` (binary) — observability + blunder attribution

Plays `--num-seeds` seeded games with the production searcher (exactly the
`play-many` move sequence, so the trace is the *real* bot) and emits JSONL: one
`"rec":"decision"` per move + one `"rec":"game"` per game. With
`--oracle-sims > 0`, every searched decision is re-evaluated by a high-budget
reference search to produce the blunder signal.

```
trace-games --target-score 800 --initial-hands 4 --initial-discards 3 \
    --num-seeds 60 --search-sims 200000 --oracle-sims 1000000 > t800.jsonl
```

Per-decision fields (selected):

| field | meaning |
|---|---|
| `forced` | `none` searched / `win` / `loss` — game-mechanic shortcut fired (no real search; search stats null) |
| `score_needed`, `hands_left`, `discards_left`, `min_win_size`, `best_play_score`, `can_win_now` | phase + difficulty context (sufficient statistics, not strategy heuristics) |
| `chosen_q`, `chosen_visits`, `runner_q`, `margin` | the picked move's win estimate, its visit count, and the decision margin to the 2nd move (confidence) |
| `tree_nodes`, `tree_hits`, `pruned`, `instant_wins`, `instant_losses`, `elapsed_ms` | search health |
| `agree`, `oq_chosen`, `oq_oracle`, `q_gap` | oracle agreed?; oracle's win-estimate for the bot's move and its own; `q_gap = oq_oracle − oq_chosen` = win-rate conceded (oracle's view) |

`oq_oracle` on **ply 0** is the oracle's estimate of the deal's winnability — the
basis for the luck-vs-misplay split.

## 2. `diag_report.py` — attribution report

```
experiments/scripts/diag_report.py t800.jsonl [--blunder 0.05] [--unwinnable 0.10]
```

Sections:

- **Outcomes** — win rate, plies/game.
- **Loss attribution** — each loss bucketed: `unwinnable` (ply-0 oracle estimate
  below `--unwinnable`), `misplayed` (some decision's `q_gap ≥ --blunder`), or
  `close/variance` (winnable, no clear blunder, lost anyway). Lists the
  worst-misplayed seeds for replay.
- **Blunder localization** — mean `q_gap` and blunder rate by `phase(H,D)`, by
  `move_kind`, and by `move` (kind+size). *This is the "where to fix it" map.*
- **Search health** — forced-move fraction; decision-margin distribution and the
  share of near-indifferent decisions (search not discriminating); chosen-move
  visit counts (root starvation); rollout dead-end (`instant_losses`) and tree
  size by phase.

## 3. `budget_curve.sh` — aggregate headroom vs ceiling

```
experiments/scripts/budget_curve.sh ./target/release 800 4 3 200 \
    20000 50000 200000 800000
```

Win rate vs sim budget over a fixed seed set (via `play-many`, deterministic).
**Still climbing → search quality is the lever** (better per-sim search has
headroom). **Plateaued → remaining losses are winnability/luck.** This is the
aggregate complement to the per-decision blunder map.

## Reading them together

1. `budget_curve.sh` first — is there search headroom at all, and up to what budget?
2. If yes, `trace-games --oracle-sims … | diag_report.py` — *where* (phase, move
   type) does the bot concede the most, and how much of the loss column is luck
   vs misplay?
3. Build the intervention matched to the localized weakness — not the next
   plausible-sounding lever.

## Findings log

**2026-06-05, first run (bot=20K vs oracle=200K, N=40 each, t800/t1200).**

- **The bot barely blunders.** 0/21 (t800) and 3/26 (t1200) losses contained a
  single decision conceding ≥5% oracle win-prob; mean `q_gap` ≈ 0.01. The 20K
  bot's move *ranking* is already close to the 200K oracle's — consistent with
  046/050/051 finding ~no per-move ranking headroom for a same-rollout search.
- **Huge calibration gap (signal compression).** Oracle mean ply-0 root-Q ≈
  **0.03** vs realized win rate ≈ **0.48** (t800) / 0.02 vs 0.35 (t1200). Leaf
  values are deflated by the weak default rollout while real play re-searches
  each step. **Root-Q is therefore NOT a winnability estimate** — the original
  "unwinnable" attribution bucket was an artifact and was removed.
- **~50% of decisions are near-indifferent** (top-two margin < 0.01); chosen
  move gets a **median ~100 visits** at 20K sims (root starved / spread thin).
- **Open question the data can't yet split:** (A) compression artifact — a
  stronger leaf eval would decompress the signal and add win-rate headroom; vs
  (B) genuine indifference — moves really are close and the ceiling is deal-luck.
  Tiny `q_gap` is consistent with both. Resolved by: (1) a **playout-based
  winnability oracle** (play each opening out M times with the strong searcher —
  the correct winnability measure, TODO), and (2) the **greedy-rollout** test
  (052) — a stronger rollout that decompresses the signal ⇒ (A), flat ⇒ (B).
