# 033 — PUCT with distilled LightGBM policy prior

**Status**: dropped — every PUCT configuration tested underperformed
UCB1 at fixed sim budget, often by 5-10pp.
**Branch / worktree**: this worktree.
**Baseline**: `0466d32` master (post-030).

## Hypothesis

Replace UCB1 selection with PUCT (`Q + c · P(a) · √N / (1 + N_a)`) using
a learned policy prior `P(a)` distilled from high-budget MCTS itself.
AlphaZero showed this dominates UCB1 for branching factors like
Balatro's (~218 plays + 218 discards) given a decent prior.

Plan:
1. Collect `(state, action) → visit_count` data from MCTS at 20K sims
2. Train a small GBT (LightGBM) to predict log(1+visits) per action
3. At each new MCTS node, evaluate top-K candidates with the policy,
   softmax-normalize, use as PUCT prior
4. Keep the existing hopeless-pruning + instant-win short-circuit
5. Top-K filter at expansion to bound inference cost

Pre-bench prediction:
- **At fixed sim budget**: E1 wins by 3-8pp from better sample efficiency
- **Wall-clock overhead**: ~20% from inference (32 actions × 171 ns × 5000
  nodes ≈ 27 ms per move on top of 135 ms current step-mid)

## What was built

### Data collection (`src/bin/record-mcts-data.rs`)

New binary plays full games at high MCTS sim budget and dumps every
`(state, full action visit distribution)` triple as JSONL. Used the
existing `MonteCarloTreeSearch::top_moves(usize::MAX)` accessor.

Production dataset: 75 253 states across three target_scores (500, 1000,
1200), 27 million action rows, collected in ~10 minutes at 20K sims per
search.

### Featurization (Python + Rust)

24 features, identical in both languages:

- **State (13)**: target, score, score_needed, hl, dl,
  score_per_hand_needed, hand_size, deck_size, suits 0-3 in hand,
  max_suit_in_hand
- **Action (11)**: is_play, is_discard, action_k, action_score,
  action_ht, would_win, action_max_chip, action_sum_chip,
  action_max_rank, kept_size_after, max_suit_after_action

Cross-validated Python featurization → Rust featurization → LightGBM
prediction matches `model.predict()` within 1.3 × 10⁻⁶ (FP32 noise).

### Training (`train/train.py`)

LightGBM regression on `log(1 + visit_count)`, train/val split by
`state_id`, NDCG@5 + top-1 accuracy on held-out states.

Three model sizes were trained:

| Model | Trees × leaves | Val L2  | NDCG@5 | Top-1 acc | Top-3 hit | ns/eval |
|-------|----------------|---------|--------|-----------|-----------|---------|
| full  | 230 × 127      | 0.145   | 0.743  | 0.271     | 0.346     | 6 866   |
| small | 100 × 31       | 0.150   | 0.735  | 0.246     | 0.323     | 1 202   |
| tiny  | 40 × 15        | 0.160   | 0.724  | 0.243     | 0.296     | **171** |

Baseline ranker (raw `action_score` only): NDCG@5 = 0.534, top-1 = 0.086.

Each model is far above the baseline ranker. Quality plateaus quickly
beyond 40 trees. **Tiny was selected** for deployment.

### Inference (`src/policy.rs`)

Hand-rolled parser for LightGBM native text format. Tree walk verified
bit-for-bit equal to `Booster.predict()`. 171 ns / eval for the tiny
model is near the floor for a tabular GBT in tight Rust — limited by
the data-dependent branches in the tree walks.

### MCTS integration (`src/mcts.rs`)

Added on top of the existing UCB1 path (gated by `Option<Arc<Policy>>`):

- `TreeNode` gains `puct_candidates: Option<Vec<(BalatroMove, f32)>>`,
  populated lazily on first visit
- On expansion, enumerate all legal moves, sort Plays by raw_score and
  Discards by negative chip-sum, take top-K of each, evaluate policy on
  each, softmax with temperature
- Selection: PUCT score over candidates only; hopeless pruning preserved

## Results

### E1 at target=1000, sims=5000, N=200

Run with the same per-seed deterministic harness as `play-many`. Baseline
is UCB1 with c = 0.5 (the established post-010 constant). PUCT uses the
**tiny** model. K denotes `top_k_play = top_k_disc`.

| Config                    | Wins/200 | Rate   | Δ vs baseline |
|---------------------------|----------|--------|---------------|
| **Baseline UCB1**         | 59       | 0.295  | —             |
| PUCT c=4.0 τ=1.0  K=16    | 55       | 0.275  | **−2.0pp**    |
| PUCT c=1.5 τ=1.0  K=16    | 52       | 0.260  | −3.5pp        |
| PUCT c=0.5 τ=1.0  K=16    | 48       | 0.240  | −5.5pp        |
| PUCT c=1.5 τ=3.0  K=16    | 48       | 0.240  | −5.5pp        |
| PUCT c=4.0 τ=3.0  K=16    | 47       | 0.235  | −6.0pp        |
| PUCT c=0.5 τ=3.0  K=16    | 44       | 0.220  | −7.5pp        |
| PUCT c=4.0 τ=6.0  K=16    | 48       | 0.240  | −5.5pp        |
| PUCT c=1.5 τ=6.0  K=16    | 46       | 0.230  | −6.5pp        |
| PUCT c=0.5 τ=6.0  K=16    | 33       | 0.165  | −13.0pp       |
| PUCT c=4.0 τ=12.0 K=16    | 46       | 0.230  | −6.5pp        |
| PUCT c=1.5 τ=12.0 K=16    | 43       | 0.215  | −8.0pp        |
| PUCT c=0.5 τ=12.0 K=16    | 34       | 0.170  | −12.5pp       |

A pre-N=200 N=80 sweep also tested K ∈ {16, 32, 64} at c ∈ {0.5, 1.0,
2.5}; every cell lost to baseline.

Best configuration found (c=4.0, τ=1.0, K=16) still loses by 2pp. CIs
overlap baseline so the single best cell is consistent with noise — but
**11 of 12 sweep cells regress in the same direction**. That joint
signal is far below baseline at 95% confidence.

### Wall-clock

PUCT wall-clock per game at K=16 was ~3× slower than baseline at the
same sim count. ~5× of that was inference (matches the eval-rate
estimate); the rest came from non-vectorized per-candidate state walks
and slightly worse cache behavior in the candidates vector.

## Verdict

**Dropped.** The decision criterion (≥3pp E1 lift at step-mid) was
missed decisively in the wrong direction across every parameter cell.
Inference cost on top doubled the wall-clock penalty.

## Post-mortem: why the predicted win didn't materialize

### 1. The top-K filter excludes too much

At target=1000, `min_winning_size = 5`, so only k=5 plays can win
outright. There are C(8,5) = 56 k=5 hands per 8-card state. K_PLAY=16
keeps barely a quarter of them. UCB1 enumerates all 56 — and 028's
instant-win check has already excluded the rest of the play sizes — so
it's effectively comparing 56 candidates while PUCT compares 16 + 16 =
32 with a bias toward the "obvious" high-chip plays.

Several runs in the early N=80 sweep tested K=64 (and even K=∞ would be
worth trying), but they regressed too. So the filter is part of the
story but not all.

### 2. Sharp priors over-commit to wrong moves

The model's **top-1 accuracy is 24%**. PUCT's prior-weighted exploration
schedule means the alleged best action receives most early visits. When
it's wrong (76% of the time at this distillation quality), MCTS spends
significant simulation budget refuting it before Q-values can correct.
UCB1's `+infinity` for unvisited children spreads early visits
*uniformly*, which is the right default policy when priors are this
noisy.

τ ∈ {3, 6, 12} flattened the softmax but didn't help — and at high τ,
the prior signal is so washed-out that c needs to drop to recover
UCB1-like behavior, at which point the prior is contributing nothing.

### 3. Visit counts are a flawed distillation target *in this codebase*

The teacher's visit distribution is shaped not just by move quality but
by:

- **028's instant-win check** — winning plays return immediately without
  recording visits on competing moves at that node. Some states have a
  k=5 winner reached on the first visit; the rest of the action
  distribution at that state is from sims that *didn't* see the win, so
  it's biased low for high-EV k=5 plays.
- **Hopeless pruning** (`is_hopeless` z=1.96, threshold=0.01) — moves
  identified as hopeless after ≥10 visits stop accruing visits, so the
  delta between hopeless and surviving moves is artificially inflated.
- **The 027 fast-path's first-pick rule** — the very first visit at any
  new state goes to `Play(first_hand)`, giving that move a free visit.
  At 20K sims, this is noise; at the per-state level in our training
  data, it's a systematic offset.

A cleaner training target would have been **per-move Q value** (avg
reward at the root after high-budget search), not visit count. Q is
what PUCT directly compares against, not π.

### 4. PUCT scale mismatch with [0, 1] Q

AlphaZero uses Q ∈ [−1, 1]. We use reward ∈ [0, 1]. The exploration
constant c that's optimal at one scale is typically half the optimal at
the other (the U term needs to match the swing in Q). A c search with
finer granularity in [0.1, 1.0] might find something better, but
nothing in the sweep suggested c was the dominant lever — varying it
3-8× moved the rate within the CI of any fixed (τ, K).

### 5. The post-028 tree shape doesn't reward priors as much as classic MCTS

028's instant-win check + 027's fast first-pick already give the
existing UCB1 path strong opening behavior. PUCT's value at the root —
"point exploration at the right top-K branches" — is largely already
captured by these heuristics for Balatro. The marginal value of a
learned prior is therefore lower than in a classic MCTS-on-Go setting,
and it has to clear a much higher bar to be net positive.

## Lessons

1. **Distillation quality alone doesn't justify deployment.** NDCG@5 =
   0.72 vs baseline 0.53 looks impressive offline, but the top-1
   accuracy (24%) is what dominates early MCTS exploration. Offline
   metrics must include "how often is the model's top move actually
   best at *this* sim budget?", not just ranking quality.

2. **Top-K filters interact badly with already-tight game-mechanic
   gates.** 028 already filters to k ≥ min_winning_size; layering a
   K=16 prior filter on top compounds, cutting moves UCB1's
   infinity-default would still have explored.

3. **PUCT in [0, 1] reward space needs FPU.** Without first-play
   urgency, unvisited children pin themselves to Q=0 and only get
   visited through the U term — meaning a sharp prior on a wrong move
   wastes the most visits.

4. **Visit count is a noisy target when the upstream MCTS uses pruning
   shortcuts.** The 028 / hopeless-pruning artifacts that distort our
   training distribution would not affect AlphaZero-style distillation
   (no such shortcuts there). For this codebase, train on Q (avg
   reward), not π.

5. **Inference cost is real even at 171 ns / eval.** At 5K-sim
   step-mid, the prior evaluation chain visits 32 × ~5000 = 160K paths
   per move. The wall-clock penalty would have been acceptable for a
   meaningful E1 lift; it's prohibitive when the algorithmic change
   itself regresses E1.

## What's salvageable for future work

- The data collection binary (`record-mcts-data`) is generic and could
  feed any future learning experiment; the 75K-state dataset is on disk
  (~1.5 GB of JSONL).
- The featurization is shared Python/Rust and can be reused.
- The LightGBM text-format parser + tree-walk inference is fast
  (171 ns / eval for a 40×15 GBT in pure Rust) and could be useful for
  any other tabular regression in this codebase.

The right next experiments, if anyone returns to learned priors, would
be:

1. **Re-distill on Q values, not visits.** This is the proximate fix for
   the visit-count artifacts identified in §3.
2. **Use the prior at the root only.** Replace MCTS's root-action choice
   with the policy's argmax; let UCB1 handle the rest of the tree.
   Inference cost becomes negligible (1 eval per move).
3. **Try a linear policy first.** Avoids the tree-walk branch
   mispredictions entirely; can fit in L1 trivially; sets a clear
   baseline before reaching for GBT.
4. **Add FPU.** Unvisited children's Q should be set to (parent_Q − ε)
   so they're not over-explored by a sharp prior.

## Rollback

`git checkout -- src/` reverts the integration code. Files added solely
for this experiment that should also be removed:

- `src/policy.rs`
- `src/policy_features.rs`
- `src/bin/bench-policy.rs`
- `src/bin/featurize-check.rs`
- `src/bin/record-mcts-data.rs`
- `train/` directory (Python pipeline)
- The `pub mod policy*` lines in `src/lib.rs`

Training artifacts (`data/policy-*.txt`, `data/mcts-*.jsonl`) are
gitignored / not tracked; kept on disk in case anyone wants to revisit.
Tests pass 122/122 after revert.
