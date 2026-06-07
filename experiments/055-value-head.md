# 055 — Learned value head as leaf evaluator

**Status**: **PLANNED** (2026-06-05). Design + experiment plan only; no code yet.
**Branch / worktree**: TBD `exp/055-value-head` (from master `3e6a6cc`).
**Baseline**: master `3e6a6cc` (053 discard-aware greedy + 054 rollout/tree split,
greedy-on). **Algorithmic — judged by E1 (greedy-on) at fixed sims AND fixed
wall-clock**; `--greedy-rollout`-style in-binary control to be added for the A/B.

This doc is the consolidated plan for the value-head line (the old 047 idea),
grounded in the literature pass (`RESEARCH-value-learning.md`) and the three
cheap experiments that already probed leaf-estimate quality (046, 050, 051).

---

## 0. The bar this has to clear (read first)

Three cheap interventions now point the same way: **move ranking at t800/t1200 is
not bottlenecked by leaf-estimate quality.**

- **046** — a *worse* rollout policy (uniform random) hurt a lot (−12pp t1200).
- **050** — *lower-variance* leaf estimates (average c exact draws at the
  terminal frontier) gave no gain at all 9 cells, monotonically worse with c.
- **051** — *bias-corrected toward max* (power-mean backup) was significantly
  harmful (−14.75pp t1200); the mean (expectation) is the right chance-node value.

So full greedy rollout + mean backup is already close to the right operator. A
value head wins **only** via a mechanism none of those touched. There are three:

1. **Speed** — a net cheaper than a rollout buys more sims in the *time-based*
   production budget. Weak here: rollouts are ≤8 cheap plies, so a net may not be
   cheaper. (And the net must NOT use features that require `hand.hands()` — see §2.)
2. **Policy improvement** — estimate value under a *better-than-greedy* policy.
   The greedy rollout's terminal outcome is a *biased* estimate of value under
   optimal play; a value learned from search-improved play changes the *signal*,
   not its noise. This is the ExIt mechanism (option C).
3. **Exact-terminal exploitation** — backward induction from the closed-form last
   ply, a structural asset 050/051 never used (option B).

Every option below is built around one of these, and the gates in §4 are set high
enough that a model winning only on variance reduction *fails*.

---

## 1. The four shapes

| | How it learns | Where applied | Win mechanism |
|---|---|---|---|
| **A. Outcome regression** | Supervised, MSE vs raw 0/1 terminal `z`, current-bot self-play (few positions/game) | Replaces greedy playout at every expanded leaf | calibrated mean vs *biased greedy* — weakest |
| **B. Backward-induction FVI** | Fitted value iteration *outward from the exact last ply* | Truncated rollout: greedy a few plies, then bootstrap V; deepest plies need no net | exact-terminal (#3) |
| **C. Value-only ExIt** | Iterated: train on the *search's* root value, fold net back in, repeat | Leaf evaluator co-improving with search | policy improvement (#2) — highest ceiling |
| **D. λ-mixed leaf (GATE)** | Same supervised target as A | `(1−λ)·net + λ·rollout`, **only at single-visit frontier** | cheapest falsification of the whole premise |

**Plan: D gates everything, then B is the real bet, C is the heavy fallback.**
A is just D at λ=0 — kept only as the implementation baseline.

- **A — Outcome regression.** Textbook AlphaGo-value baseline. Target is the raw
  0/1 outcome `z` (the research correction: value target is `z`, NOT bootstrapped
  root-Q — the "train on Q" advice from 033 was about the *policy* head). Inherits
  the greedy rollout's policy bias, so it's mostly a variance/cost play — exactly
  the lever 050 said isn't binding. Likeliest to come back neutral; build it only
  as λ=0 inside D.
- **B — Backward-induction fitted value iteration.** Best theoretical fit to *our*
  game. Targets built outward from the exact last ply (§3 confirms it's genuinely
  closed-form at `hands_left==1 && discards_left==0`). Horizon ≤8 makes FVI
  tractable. Applied as a *truncated* rollout. Targets are under *optimal-given-V*
  play, so unlike A it sheds the greedy bias. Most engineering; best answer to
  "why would this beat a full rollout."
- **C — Value-only ExIt.** Train on the search's improved root value, fold the net
  back in, iterate. The ONLY option whose mechanism is policy improvement. But
  ExIt's canonical gains come from the *policy* head (branching reduction at our
  ~436); going value-only keeps the expensive part and drops the effective one —
  justified only by 033's local failure. Highest ceiling, slowest to falsify.
- **D — λ-mixed single-visit leaf (the gate).** `V_leaf = (1−λ)·net + λ·rollout`,
  applied **only at the single-visit frontier** — the millions of nodes the low
  transposition rate leaves with zero leaf averaging, the one place a
  deterministic estimate adds information. λ is the knob: sweep it in E1; if the
  optimum is λ=1 (pure rollout), the value head is dead and we've spent the least
  to learn it. If any λ<1 wins, *that* justifies building B or C.

---

## 2. Features (confirmed against `src/game.rs`)

State is exactly six fields: `{target_score, score, discards_left, hands_left,
hand, deck}`. `hand`/`deck` are 52-bit `CardSet` masks with cheap
`rank_histogram() -> [u8;13]` / `suit_histogram() -> [u8;4]` helpers.

**Two lossless reductions** (symmetry, not heuristics):
- `score`/`target_score` matter only as `gap = target.saturating_sub(score)` —
  scoring is independent of the absolute total.
- `hand`/`deck` masks are the sufficient statistic for both current playable hands
  and the future-draw distribution; histograms alone lose the suit↔rank joint that
  flushes/straight-flushes need.

**Starting feature vector (~151 dims):**

| feature | dim | encoding |
|---|---|---|
| `gap` | 1 | normalized (`gap/target`) |
| `hands_left` | 6 | one-hot (0..=5) |
| `discards_left` | 5 | one-hot (0..=4) |
| `hand` mask | 52 | binary |
| `deck` mask | 52 | binary |
| `hand` rank/suit histograms | 17 | counts (lossless aggregations) |
| `deck` rank/suit histograms | 17 | counts (lossless aggregations) |

Output squashed to [0,1] (logistic) so it plugs into the Hoeffding pruning bound.

**Deliberately EXCLUDED from the first cut: `best_hand_score`** (= `max over
hand.hands() of score_hand`) and the greedy trigger `best_hand_score >=
gap.div_ceil(hands_left)`. Three converging reasons:
1. **Clean experiment** — the question is whether *learning* beats the greedy
   rollout. Feed it the greedy heuristic as a feature and a "win" tells us nothing.
2. **No injected priors** — baking the greedy trigger in is the rejected
   hand-coded-heuristic injection in a different hat.
3. **Hot-loop cost (the big one)** — `best_hand_score` requires `hand.hands()`,
   *the expensive part of the rollout the net was meant to replace*. The unbiased
   feature set (masks + histograms, pure bit/popcount work) is also the *cheap*
   one. Happy alignment.

Keep `best_hand_score` as a **single named ablation arm**: if the
sufficient-statistic model can't beat greedy rollout but adding that one feature
suddenly does, the model is memorizing the heuristic, not finding structure — a
precise, informative result.

**Model class:** start with a **GBT** over the ~151-dim vector — discovers
suit↔rank combos via splits without encoding them, inference is a few hundred
comparisons (cheap), tolerates raw masks. Logistic/linear over histograms-only is
cheaper but blind to flushes/straights (likely too weak vs the §0 bar). Tiny MLP
only if the GBT plateaus.

---

## 3. Exact ground truth — the asset that makes validation unusually strong

Verified in `src/game.rs`:
- At the **terminal decision** (`hands_left == 1 && discards_left == 0`) there is
  no draw left; every legal move is a `Play` from the fixed hand, so
  `V ∈ {0,1}` *exactly*: `1` iff `try_enumerate_best_move().is_some()`, else `0`
  (and `try_enumerate_definitive_loss` already encodes this). **This whole ply is
  exact ground truth — no integration, no sampling.**
- One level up (`hands_left == 1 && discards_left > 0`, or `hands_left == 2 &&
  discards_left == 0`) is *one* draw-integral over the exact base case: enumerate
  or heavily sample the draw, then the play is exact. Call this the
  **one-draw-integrated reference** (near-exact, cheap).
- Deeper states: high-sample Monte Carlo of greedy play (≫10k draws) as a
  high-accuracy reference only.

This is precisely the B (backward-induction) base case, and it lets gate 2 check
the model against *truth*, not noisy labels, for an entire ply — most value-head
projects can't do this at all.

---

## 4. Validation — three gated questions (cheap → expensive)

A model must pass each gate before earning the next. Never spend search time on a
model that failed gate 1; never trust an E1 number from a model that failed gate 2.

### Gate 1 — Is the learning helping? (offline, no MCTS)

Held-out self-play positions with realized 0/1 outcomes.
- **Primary baseline = the thing it replaces: a single greedy rollout.** For each
  held-out position the current leaf estimate *is* one greedy playout's outcome.
  Compare, against the true outcome, **Brier + log-loss** of net vs
  single-greedy-rollout. The net helps **only if** Brier(net) beats
  Brier(1 rollout) by a margin — the offline analogue of the 050 null.
- **Floor baselines:** base-rate constant (Brier floor) and a `gap`-only logistic.
  Can't beat `gap`-only ⇒ features unused.
- **Split by GAME, not position** (positions in a game share the outcome; a
  position split leaks — AlphaGo's few-positions-per-game discipline at the split).
- **PASS:** `Brier(net) < Brier(1 greedy rollout) − margin` AND `< Brier(gap-only)`.
  Fail ⇒ stop, don't wire it in.

### Gate 2 — Does it accurately learn P(win)? (calibration vs ground truth)

It claims a probability; for UCB + Hoeffding it must be *calibrated*, and the
diagnostics suite already flagged leaf Q as "deflated/compressed."
- **Exact depth-1 check (the killer asset, §3):** for every terminal-decision
  state, compare the net to the exact `{0,1}` value. Real bias/variance
  decomposition; also validates the B base case.
- **Reliability diagram + ECE** across prediction deciles (predicted vs empirical
  win freq). Discriminative-but-miscalibrated mis-ranks under UCB.
- **Invariant probes** on a grid: V rises as `gap` shrinks; never decreases with
  more `hands_left`/`discards_left`; →1 when `gap` trivially reachable, →0 when
  unreachable. Violations = learned-wrong even if Brier looks fine.
- **Slice by target (t300/t800/t1200) and gap bucket.** The headwind lives at
  t800/t1200 (rare wins, class imbalance); calibrated at t300 but garbage at
  t1200 localizes the failure before E1.
- **PASS:** low overall ECE, matches exact depth-1 truth within tolerance, no
  invariant violations, calibrated *specifically at t800/t1200*.

### Gate 3 — Does it actually improve win rate? (E1 — the only verdict)

- **Fast E1 recipe, in-batch control:** N=400, 20K sims, `--single-threaded-mcts`,
  3-target suite. Value-OFF arm runs in the **same batch** and must reproduce the
  verified baseline to the win count — never compare to a memorized constant
  (the `verified-master-baseline` rule). Two-proportion z-test per cell.
- **λ-mix is the gate:** sweep λ in `(1−λ)·net + λ·rollout`. Optimum at λ=1 ⇒ dead.
- **Fixed-sims AND fixed-wall-clock — both.** Production is time-based and the net
  is likely *slower per leaf*. A fixed-sims win that becomes a fixed-wall-clock
  loss (fewer sims in 5 s) is not a real win — the 054 lesson applied to strength.
  Report both; the time-based number is the production verdict.
- **Distribution-shift check (the ExIt tell):** the first model trains on
  greedy-rollout self-play but, once inserted, the search visits different states.
  Collect a second position set **with the net active** and re-run gate-2
  calibration. Holds off-distribution ⇒ one-shot supervised (A/B) suffices;
  collapses ⇒ empirical signal that we need to iterate (C / ExIt), not a guess.
- **ADOPT criterion:** non-regressing at all three targets AND significant gain at
  ≥1 of t800/t1200 (t300 is ceiling), at fixed-sims, confirmed at fixed-wall-clock.

---

## 5. Shared plumbing (one-time, gates all options)

Folds in the deferred `mcts.rs` de-crust (`SearchParams`, comment cleanup) per
`defer-refactor-to-value-head`.
- **Fractional leaf values in [0,1].** Current stats are integer win/visit; the
  net returns fractions. Swap **Wilson → Hoeffding** for the hopeless-pruning
  bound (in UCT's proven regime, `Cp=1/√2`).
- **Keep mean backup** (051: the expectation is the right chance-node value).
- **Evaluate the net at POST-draw states** (the expanded leaf) so the parent
  chance edge averages over draws via the existing backup — expectation semantics
  preserved.
- **In-binary A/B toggle** (`--value-head off|<path>`) so the OFF arm stays
  byte-identical to master for the in-batch control.

---

## 6. Experiment plan (phased, each phase gates the next)

**Phase 0 — plumbing + data (no model).**
Add fractional-value support (Wilson→Hoeffding, `SearchParams`), the
`--value-head` toggle, and a self-play position dumper (few positions/game,
game-level split, with realized outcomes). Also build the **exact depth-1 value
oracle** (§3) and the MC reference for deeper states. Deliverable: a dataset +
oracle, master still byte-identical with the head off.

**Phase 1 — Gate 1 (offline, option A model).**
Train the GBT on outcome `z`, sufficient-statistic features (§2). Report
Brier/log-loss vs single-greedy-rollout, vs gap-only, vs base rate.
*Gate: beat one rollout offline, or stop.*

**Phase 2 — Gate 2 (calibration).**
Reliability/ECE, exact depth-1 check, invariant probes, t800/t1200 slices on the
*same* model. *Gate: calibrated, matches exact truth, no invariant violations.*
(If gate 1 passes but gate 2 fails on calibration, recalibrate — isotonic/Platt —
before E1.)

**Phase 3 — Gate 3 (D, the λ sweep).**
Wire the model in as the λ-mixed single-visit leaf. E1 λ-sweep
`λ ∈ {1.0, 0.75, 0.5, 0.25, 0.0}`, 3 targets, in-batch off-arm, fixed-sims.
Confirm the best λ at fixed-wall-clock. Run the distribution-shift re-calibration.
*Gate: some λ<1 non-regressing everywhere AND significant at t800/t1200.*

**Phase 4 — escalate per the gate-3 evidence.**
- Distribution shift held + λ<1 won ⇒ promote to **B** (backward-induction FVI
  with truncated rollout) for a cleaner-bias model and re-run gate 3.
- Distribution shift collapsed ⇒ build **C** (ExIt iteration).
- λ=1 won everywhere ⇒ **DROP**; record that the value head failed its cheapest
  honest test, consistent with 046/050/051, and update
  `mt-ceiling-structural-chance-nodes`.

---

## 7. Risks / open questions

- **The §0 headwind is real and adversarial.** Three experiments say leaf-estimate
  quality isn't binding. Gate 1 (beat one rollout offline) and gate 3 (λ<1 must
  win) are deliberately set to kill a marginal model cheaply.
- **Feature cost vs rollout cost.** If the net (incl. feature extraction) isn't
  cheaper than a ≤8-ply rollout, the speed mechanism (#1) is gone and only #2/#3
  remain — hence excluding `hands()`-dependent features and measuring
  fixed-wall-clock.
- **Class imbalance at t1200** (few wins) may starve the value target exactly
  where we need it; the t-slice in gate 2 surfaces this early.
- **Distribution shift** between training (greedy self-play) and deployment
  (net-guided search) — handled as an explicit gate-3 measurement that routes to
  one-shot (A/B) vs iterated (C), rather than assumed.
- **`gap` sufficiency** assumes nothing in `score_hand`/the LUT depends on the
  absolute score — confirmed by inspection (`terminal_reward`/`outcome` compare to
  `target_score` only), but worth a unit assertion in Phase 0.

---

## 8. Results log

### Phase 0 — DONE (branch `exp/055-value-head`, code `bfa0d6c`)
Offline foundation, no search-path change (master byte-identical):
`BalatroState::{gap, exact_value}` + tests; `src/features.rs` (150-dim vector,
`value_features`/`feature_names`, 5 tests); `mcts::greedy_rollout_value` (gate-1
baseline, byte-faithful to the leaf rollout); `bin/dump-positions` (reservoir
self-play dumper → CSV with `game_id`, `rollout_pred`, `exact`, 150 features).
126 lib tests pass; dump byte-deterministic; `rollout_pred==exact` at every
last-decision row.

### Phase 1 — Gate 1 PASS at t800 (`experiments/scripts/055_gate1.py`)
Dataset: t800, 8000 games, 20K sims, 2 pos/game → 15,995 rows (77% win, matches
master). LightGBM (63 leaves, lr 0.05, early-stop), **game-level** 70/15/15 split.

| predictor | Brier | logloss | AUC |
|---|---|---|---|
| **value-net (lgbm)** | **0.1345** | **0.419** | **0.811** |
| single greedy rollout | 0.3239 | 4.47 | 0.692 |
| gap-only logistic | 0.1767 | 0.534 | 0.588 |
| base-rate constant | 0.1808 | 0.548 | 0.500 |

Beats one rollout by ΔBrier +0.189 and gap-only by +0.042 → **GATE 1 PASS**.

**Honest reading (the §0 caveat applies):** the rollout's Brier is inflated
because `rollout_pred` is a single 0/1 Bernoulli sample (high variance); Brier
punishes that vs a calibrated probability. The *meaningful* edge is **AUC 0.81 vs
0.69** — the net discriminates genuinely better than a single rollout, and
gap-only (0.59) confirms the masks/histograms carry signal beyond `gap`. But gate
1 only proves the net is a better **single-sample** leaf estimate. In-search,
edges that are visited many times average many rollouts; the net's variance edge
shrinks there (the 050 null). The net's thesis therefore rests on the **millions
of single-visit nodes** (low transposition rate) that get exactly one rollout —
which is exactly where option D applies it. Gate 3 is the real test.

### Phase 2 preview (free, same model) — encouraging, with one real finding
- **Calibration: ECE = 0.021**, reliability deciles track closely (conf≈acc
  across all 10 bins). Well-calibrated out of the box → no isotonic/Platt needed yet.
- **Exact-row check (158 test last-decision rows):** Brier(net vs exact) 0.128,
  but **mean |net−exact| = 0.315** — the net is *fuzzy exactly where the value is
  deterministic*. Expected: those states are decided by whether some 5-card subset
  clears the gap, which needs `hand.hands()` — the enumeration we deliberately
  excluded. **Implication for Phase 3:** keep the exact last-hand short-circuit
  (027) and do *not* apply the net at the terminal frontier; the net is for the
  interior single-visit nodes, not the resolvable leaves.
- **Data integrity:** `label == exact` on 158/158 exact rows → no last-decision
  blunders, dumper labels are sound.

### Phase 1 — Gate 1 also PASS at t1200, and the COMBINED (deployable) model
t1200 (12K rows, 28% win): net Brier 0.1748 / AUC 0.733 vs rollout 0.2183 / 0.660
vs gap-only 0.2009 → **PASS**, but a *smaller* edge (ΔBrier +0.0435 vs +0.189 at
t800). Honest note: at t1200 a single rollout's Brier (0.218) is barely better
than base-rate (0.205) — the single-sample leaf signal is weak there, the §0
headwind's home turf. The net still extracts AUC 0.733. ECE 0.027 (good).

**Combined model (t800+t1200, 28K rows — the artifact Phase 3 deploys):** one
LightGBM over both targets. Gate 1 **PASS**: Brier **0.1645** / AUC **0.834** vs
rollout 0.297 / 0.720 vs gap-only 0.223 / 0.632. **ECE 0.0103** — excellent
calibration across the full target range (all 10 deciles track). Exact rows
clean, label==exact 373/373. Trains in 4.5 s. Saved `data/055/combined.model.txt`.
So a single deployable model generalizes across targets and is well-calibrated.

### Infra (055 feedback): streaming, observable, killable-with-value
`dump-positions` now streams CSV rows to stdout as games finish and prints a
stderr progress line every `--progress-every` games: `[n/total] elapsed, ETA |
win_rate + Wilson CI | rows (games/s)`. A killed run keeps a usable partial dump.
This pattern is required for all long-running 055 binaries (esp. the Phase-3 E1).

**Next:** Phase 2 finish (invariant/monotonicity probes) then **Phase 3** — the
real test: wire option D (λ-mixed leaf at single-visit interior nodes, keeping the
027 exact short-circuit), export `combined.model.txt` to a small pure-Rust
evaluator, and a **streaming** λ-sweep E1 (running CI per arm). Decision: trainer
is Python LightGBM (offline only; production stays pure Rust).

### Phase 3a — pure-Rust evaluator, EXACT lightgbm parity (`0c4209a`)
`src/value_model.rs` loads the exported flat-tree dump and computes
`sigmoid(Σ leaf)`; unit test `parity_with_lightgbm` matches `bst.predict` to
max_raw_err = max_prob_err = **0.0** over 64 rows. Production carries no Python.

### Phase 3b — option D wired into `mcts.rs` (off-arm byte-identical to master)
- `LeafEval{model, λ}` at the expanded leaf: `V = (1-λ)·net + λ·rollout`. Applied
  **only** at interior single-visit nodes — the 027 last-hand exact `{0,1}`
  short-circuit runs *before* expansion, so the (Gate-2-fuzzy) net never touches
  a resolvable terminal. λ=1 or no model ⇒ no net query, no extra rng ⇒ the exact
  master path.
- Fractional leaf values need a fractional reward sum: `wins` is now a fixed-point
  `AtomicU64` (`Σ round(reward·2²⁰)`); power-of-two scale makes the 0/1 off-arm
  bit-exact (`k·2²⁰ / 2²⁰ == k`). Wilson pruning kept: for a `[0,1]` reward the
  Bernoulli variance `p(1-p)` is the max, so Wilson stays a *conservative* (valid)
  upper bound — no Hoeffding reparameterization needed.
- **Off-arm verification (055 rule):** `value-sweep` λ=1 at t800/sims=5000/N=24
  → wins=9 = `play-many --single-threaded-mcts` wins=9, **exact**. The fixed-point
  change perturbs nothing. 127 lib tests pass.

### Phase 3c — λ-sweep E1: Gate 3 **FAIL** (the net's cost is not repaid)
`src/bin/value-sweep.rs` (streaming, killable): every seed plays all arms on the
SAME deck (paired), running per-arm Wilson CI + **McNemar** paired delta vs the
λ=1 off-arm. Combined model, λ ∈ {1,.75,.5,.25,0}, t800+t1200, N=300, 8 threads.

**Fixed-sims (5000/move) — looks like a win:** a moderate blend lifts win rate,
significant at *both* targets, with the AlphaGo shape (mix beats either extreme):

| target | off (λ=1) | λ=.75 | λ=.5 | λ=.25 | λ=0 |
|---|---|---|---|---|---|
| t800 | 0.607 | +.073 (z1.96) | **+.087 (z2.48\*)** | +.047 | −.117 (z−3.18\*) |
| t1200 | 0.167 | **+.070 (z2.25\*)** | **+.067 (z2.16\*)** | −.007 | −.050 |

**But fixed-sims hands the net free compute.** Measured: the net leaf is **~1.71×
slower per sim** (off 60 games 1.22 s → +2.09 s for the λ=.5 arm). At equal sims
the net arm is doing ~1.7× more wall-clock work than the off-arm.

**Fixed-wall-clock (30 ms/move, off-arm ≈ its 5000-sim strength) — the fair test,
and the blend advantage collapses:**

| target | off (λ=1) | λ=.75 | λ=.5 | λ=.25 | λ=0 |
|---|---|---|---|---|---|
| t800 | 0.650 | −.090 (z−2.42\*) | −.013 | −.017 | −.140 (z−3.50\*) |
| t1200 | 0.177 | −.060 (z−2.22\*) | ±.000 | −.017 | −.040 |

**No λ<1 arm beats the pure-rollout off-arm at either target.** The light blends
(λ=.25–.5) are statistically *compute-neutral*; heavier net weighting (λ≥.75,
pure net) significantly *regresses*. The entire fixed-sims "+7–9pp" was the net
spending ~1.7× more compute per sim — give that compute back to plain rollouts
and the edge is gone.

**Verdict — 055 DROPPED.** This is the cleanest confirmation yet of the §0
headwind. Every *offline* gate passed: the net genuinely learns `P(win|state)`
(combined AUC 0.834, ECE 0.010, exact-parity Rust inference). Yet move ranking is
**not bottlenecked by leaf-estimate quality** — a strictly better leaf, paid for
honestly, does not improve play. The binding constraint remains **compute/speed**,
echoing 046 (random policy worse), 050 (variance reduction null), 051 (power-mean
harmful). The value-head premise (the old 047 line) is now empirically closed for
this engine at this operating point.

**What would change the verdict (not pursued now):** make the net effectively
free — a far smaller/quantized tree or SIMD batch-eval so the per-sim tax drops
well below ~1.1× — at which point the compute-neutral λ=.25 blend could edge
positive. That is a *speed* project, not a *learning* one, which is the whole
point. The deployable artifacts (`combined.model.*`, `value_model.rs`,
`value-sweep`) and the off-arm-exact option-D plumbing remain for that follow-up.

### Phase 4 — "stronger / faster for the same speed?" (`055_auc_sweep.py`)
Re-opening the DROP: Gate-3 sat *exactly* at break-even (λ=.5 was −.013 t800 /
±.000 t1200), so a small move on EITHER side of `b > cost(τ× fewer sims)` could
flip it. Studied both knobs on the existing 28K-row data (game-level split).

- **Knee (AUC vs n_trees):** test AUC peaks at **176 trees (0.834) then DECLINES**
  (.833→.831→.829 at 250/350/500) — 176 is already optimal, more trees overfit.
  AUC@130 = .8325 ≈ AUC@176: we can run **~130 trees for −.001 AUC**, a ~1.35×
  cut on the tree-walk portion of the 1.71× tax (the *faster-same-strength* lever).
- **Stronger @ fixed speed (tuning):** holding num_leaves=63 AND n_trees=176 (so
  inference cost is pinned), a 54-config grid's best is lr.05 / **min_data=50** /
  l2=0 / **feat_frac=1.0** → AUC **0.834 → 0.838** (+.004; t1200 .727→.734). Real
  but small — confirms we are NOT tuning-limited.
- **Learning curve (the real lever):** test AUC at 25/50/75/100 % of train games
  = .803 / .814 / .826 / **.833**, *still rising +.007 over the last 2450 games,
  no plateau*. We are **data-limited, not at a label-noise ceiling.** More
  self-play raises AUC at **zero inference cost** (same trees ⇒ same speed) — the
  strongest "stronger-for-the-same-speed" path, ~10× the tuning gain per doubling.

**Synthesis / revised stance:** 055 is at break-even, not dead. Two free-at-
inference levers stack and attack *both* sides of the inequality: (1) **more data**
→ higher AUC → bigger leaf-ranking benefit `b`; (2) **run at the ~130-tree knee**
→ lower tax `τ`. Tuning adopts min_data=50/feat_frac=1.0 for a small extra `b`.
Plan: generate 2–4× more self-play, retrain at the tuned config, export at the
knee, re-run Gate-3 fixed-wall-clock. If the paired delta moves off zero, the
learning approach is alive; if more data + lower tax still can't clear break-even,
that is decisive evidence the headwind is structural and we stop.

### Phase 4b — cheap retest: tax-reduction lever ALONE (`055_train_deploy.py`)
Tested the *speed* lever in isolation before committing to data-gen. Trained the
tuned config (lr.05/leaves63/**min_data50**/**ff1.0**) at the **130-tree knee** on
all 28K rows (held-out AUC **0.8338** = the 176-tree deployable — the tuning gain
needs the full 176 trees, so at the knee AUC is held ≈constant and only τ moves).
Measured tax **1.71× → 1.38×**. Re-ran Gate-3 fixed-wall-clock (same 30 ms off-arm,
N=300, t800+t1200):

| target | 176-tree τ1.71 | **130-tree τ1.38** |
|---|---|---|
| t800 λ=.75 | −.090 (z−2.42\*) | **−.003** |
| t800 λ=.5  | −.013 | **+.003** |
| t800 λ=0   | −.140 (z−3.50\*) | **−.050** |
| t1200 λ=.75| −.060 (z−2.22\*) | **+.037** (z1.15) |
| t1200 λ=.5 | ±.000 | −.020 |

**The break-even model is confirmed and responsive:** lowering τ lifted every
delta — the previously *significant-negative* arms (λ≥.75, pure-net) became
**statistically neutral**. But with AUC held constant `b` did not grow, so **no arm
crossed into significant-positive** — we moved *to* break-even, not *past* it.
(The N=150 t1200 λ=.75 z=3.02 was small-sample/seed-subset noise; it settled to
z1.15 by N=300. Timed runs aren't bit-reproducible, so only the *within-run paired*
McNemar delta is read, not cross-run off-arm rates.)

**Conclusion:** the *speed* lever alone (constant AUC) lands at neutral; clearing
break-even requires the *AUC/data* lever. This both validates the mechanism and
isolates the deciding variable → the deferred **more-data** path is now the
well-justified next move (learning curve still climbing at 100 % data). Artifacts:
`data/055/tuned130.model.*`.

---

## Phase 5 — broad-coverage retrain, absolute-gap ablation, τ-decomposition (2026-06-06)

Two levers from Phase 4 (`b` via data, `τ` via speed) attacked with fresh tooling.

### Broad data generation (`dump-positions` extended)
Added `--seed-offset`, `--target-min/--target-max`, `--hands-set`, `--discards-set`.
Per-game `(target, hands, discards)` sampled from a separate per-seed config RNG
(reproducible, never perturbs play/label streams). Run: target ~ U[300,1500],
hands ∈ {1..5}, discards ∈ {0..4}, 40 000 games, 20 000 sims, **half power (7/14
cores)** → `data/055/broad.csv`, 77 395 rows, 36 % win. Coverage: all 1201
targets; **the previously-dead one-hot slots hands_left=5 (3 559 rows) and
discards_left=4 (5 388 rows) are now populated**; 18 739 rows in the new >1200
region.

### Absolute-gap ablation (`055_broad_retrain.py`)
The model's only score signal is `gap/target` (scale-blind). `gap_abs = target−score`
and `gap_per_hand = gap_abs/hands_left` are derivable from existing CSV columns, so
the fix was tested with **no re-dump**. Corpus = broad + t800 + t1200 + t800_ext
(137 381 rows, game_ids offset per source so the game-level split can't leak).
Tuned GBT @130 trees.

**(A) Interpolation (random game split, full corpus, WITH abs-gap):** overall test
AUC **0.938**, ECE **0.012**; per-target-bucket AUC 0.84–0.97, every bucket
ECE < 0.024 incl. t[1350-1500] AUC 0.947 / ECE 0.015. *Caveat: 0.938 ≫ old 0.834
is NOT an improvement — the broad distribution is easier on average (trivially
won/lost tails inflate AUC). Apples-to-apples is per-bucket: t[1200-1350]=0.834
matches the old regime.* Takeaway: **trained on broad data, one model handles the
full target range incl. 1500, well-calibrated.**

**(B) Extrapolation (train target≤1200, test target≥1400) — the t1500 question:**

| arm | AUC (t≥1400) | ECE |
|---|---|---|
| WITHOUT abs-gap (gap/target only — current design) | 0.928 | **0.217** |
| WITH abs-gap (gap_abs + gap_per_hand) | 0.956 | **0.052** |

**Confirms the scale-blindness hypothesis exactly:** extrapolating up, *ranking
survives* (AUC fine) but *calibration collapses* (ECE 0.217 = ~22 pp optimism).
The absolute-gap feature is the fix — **ECE 4.2× better (0.217→0.052)**, AUC also
up. Conclusion: deploy on broad data (covers the range) AND add abs-gap (handles
residual extrapolation + makes the model scale-aware). The feature is cheap and is
NOT a scoring heuristic (raw state arithmetic, unlike the excluded `best_hand_score`).

### τ-decomposition (`tau-profile` microbench, tuned130 model)
Splits the net-leaf tax into feature-extraction vs tree-traversal vs the rollout
it replaces (best-of-25, single-thread, warm cache):

| | feat-extract | model eval (130 trees) | rollout (base) | τ=net/rollout |
|---|---|---|---|---|
| target 800 | 148 ns (**3%**) | 4 143 ns (**97%**) | 3 244 ns | 1.27× |
| target 1400 | 146 ns (3%) | 4 242 ns (97%) | 3 703 ns | 1.15× |

**Feature extraction is essentially free; the entire tax is tree traversal.** So
(a) the "incremental features" idea is dead (nothing to save there), and (b) a
cheaper *model* cuts the tax ~proportionally. A linear/FM eval (~10–30× cheaper
than 130 trees) would make the net leaf **cheaper than a rollout (τ<1)** — flipping
break-even: a pure-net leaf would then afford *more* sims at fixed wall-clock.
This is the decisive motivation for the distilled cheap-model arm.

### Next
- Add `gap_abs` (+ `gap_per_hand`) to `features.rs`; retrain deployable on the full
  corpus; re-run **Gate-3 fixed-wall-clock** with the stronger, scale-aware model
  (does more data + better model now clear break-even?).
- **Architecture arm** (sklearn available; no torch needed — `MLPClassifier`
  covers MLP): distill linear / FM / tiny-MLP students from the GBT's probabilities,
  measure offline AUC **and eval-ns**. Goal: τ<1 at usable `b`.

### Architecture sweep (`055_arch_sweep.py`) — cheap students vs GBT teacher
Motivated by τ-decomposition (tax = model, not features). Corpus + abs-gap feats
as above (152 feats). Students trained on hard labels AND distilled from the GBT
logit; dense models StandardScaler'd. AUC on broad corpus (tail-inflated — read
per-bucket).

| model | AUC | ECE | eval cost | t[1200-1500] AUC |
|---|---|---|---|---|
| GBT-130 (teacher) | 0.9382 | 0.0120 | ~4143 ns (measured) | 0.8736 |
| MLP-32 distilled | 0.9270 | 0.0100 | ~4900 MACs | 0.8579 |
| FM-k8 distilled | 0.9230 | 0.0119 | ~2584 MACs | 0.8572 |
| linear (hard) | 0.9095 | 0.0186 | 152 MACs | 0.8188 |
| linear (distilled) | 0.9081 | 0.0275 | 152 MACs | 0.8155 |

Findings: (1) **distillation helps the NONLINEAR students** (MLP +.010 AUC / ECE
.022→.010; FM +.001 / better ECE) but NOT linear (no capacity to absorb the
nonlinear surface). (2) FM/MLP keep ~98-99% of the teacher's per-bucket AUC; linear
loses ~5.5pp in the hard t1500 regime. (3) **Cost flips break-even:** projecting
MACs→ns vs rollout(3244ns)/feat(148ns): linear leaf ~200ns τ≈0.06×, FM ~450ns
τ≈0.14×, MLP ~750ns τ≈0.23× — all **tax-NEGATIVE** (cheaper than the rollout they
replace), so a pure-net leaf affords **4-16× MORE sims** at fixed wall-clock vs the
GBT's τ>1 (fewer sims). DECISIVE next test: implement linear+FM leaf in Rust (linear
= dot product; FM = +low-rank), microbench REAL τ, run Gate-3 fixed-wall-clock. If a
near-free leaf with ~98% of the signal still can't beat rollouts, the §0 headwind is
structural even at τ<1.

### Cheap leaves implemented in Rust + real-τ microbench (2026-06-06)
Built the deployable path for the decisive test:
- `features.rs`: appended `gap_abs`, `gap_per_hand` (NUM_FEATURES 150→**152**, at the
  end so all existing GBT tree indices stay valid; GBT parity test still passes).
- `value_model.rs`: `trait LeafValue { fn leaf_value(&state)->f64 }`, impl for the GBT.
- `cheap_model.rs` (NEW): pure-Rust `LinearModel` + `FmModel` (folded StandardScaler
  μ/σ) behind `enum CheapModel`, impl `LeafValue`. Text format + parser.
- `mcts.rs`: option-D leaf now holds `Arc<dyn LeafValue>` (GBT | linear | FM), one
  vtable hop per leaf (negligible). `value-sweep`/`tau-profile` auto-detect model kind.
- `055_export_cheap.py`: distils linear (ridge-on-logit) + FM-k8 from the GBT logit on
  the full 152-feat corpus → `data/055/{linear,fm}.cheap.txt` (+ parity refs).
- **Rust↔Python parity verified** (`cheap_model::tests`): linear/FM raw err <1e-4.

**Real τ (tau-profile microbench, target 800), confirming the Phase-5 projection:**

| leaf | model-eval ns | net-leaf ns | rollout ns | τ=net/rollout | fixed-clock effect |
|---|---|---|---|---|---|
| linear | 62 | 176 | 3256 | **0.054×** | ~18× MORE sims |
| FM-k8 | 650 | 742 | 3186 | **0.233×** | ~4.3× MORE sims |
| GBT-130 | 4031 | 4764 | 3420 | 1.393× | ~1.4× fewer sims |

Both cheap leaves are strongly **tax-negative** (cheaper than the rollout they
replace) — the regime flip is real. CHECKPOINT before the CPU-heavy decisive test:
Gate-3 fixed-wall-clock with linear & FM as λ=0 arms across targets incl t1500.

### Gate-3 at τ<1 — the decisive test (2026-06-06): cheap-net leaf vs rollout
Linear & FM as **λ=0 (pure-net, the only tax-negative config — any λ>0 also pays the
rollout so τ≳1)** vs the rollout off-arm. Fixed 30ms/move, N=300, half power (7/14),
t800/1200/1500. Within-run paired McNemar Δ (timed ⇒ trust only within-run deltas):

| target | linear (τ≈0.05, ~18× sims) | FM-k8 (τ≈0.23, ~4× sims) |
|---|---|---|
| t800  | +0.007 (z+0.19) | −0.023 (z−0.63) |
| t1200 | **−0.073 (z−2.52\*)** | +0.017 (z+0.49) |
| t1500 | −0.017 (z−1.04) | +0.030 (z+1.57) |

**No arm clears the bar. Even tax-negative (4–18× MORE sims), the learned leaf does
not beat plain rollouts.** Linear regresses at t1200 (its weakest AUC regime — more
sims on a mis-ranked leaf = confidently wrong); FM is neutral everywhere with one
non-significant flicker at t1500, but slightly negative at t800 ⇒ fails the
all-targets ADOPT bar.

**VERDICT — 055 line CLOSED.** Across the whole reachable (AUC × τ) space —
high-AUC/τ>1 (GBT, Phase 4b: neutral), low-AUC/τ<1 (linear: regresses),
mid-AUC/τ<1 (FM: neutral) — NO (accuracy, speed) combination yields a clear win.
Move ranking is structurally NOT bottlenecked by leaf-estimate quality OR sim count.
The §0 headwind (046/050/051/055) is confirmed structural. Retire the
value-leaf-for-STRENGTH approach.

**Salvage:** the broad-trained, abs-gap, well-calibrated value model (GBT ECE 0.012;
FM exact-explainable) is dead for strength but ALIVE for EXPLAINABILITY — a truthful
"P(win)≈X" readout and per-feature attribution. The infra (LeafValue trait,
cheap_model.rs, broad-coverage dump, 152-feat set) is reusable. Pivot: strength→legibility.
