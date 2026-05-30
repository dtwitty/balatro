# 020 — first-visit fast path in `Worker::simulate`

**Status**: adopted
**Branch / worktree**: none — change is small (one file, ~40 LOC),
landing on master directly.
**Baseline**: `93e553c` master (post-018 score_hand specialization;
post-019 dropped record). See `experiments/BASELINE.md`.

## Hypothesis

When `Worker::simulate` visits a state for the first time, `node.children`
is empty. Every per-child operation in the current selection loop is
either trivially-zero work, vacuously-true, or returns the same answer:

- `node.children.get(&m)` returns `None` for every move (50–250 misses)
- `ucb_score(None, _, _)` returns `+∞` for every move
- `is_hopeless` returns `false` for every move (no visits ⇒ early-out)
- The strict-`>` UCB tiebreak picks the **first legal move**
- `best_move == best_non_hopeless` (no children are hopeless)

So the entire selection loop boils down to "iterate `legal_moves`,
run the instant-win check, return the first legal move." The HashMap
probes, UCB math, hopeless math, and best-tracking arithmetic are all
wasted work.

Add a fast path that detects the first-visit case (`is_new_node`,
which the code already computes) and skips straight to that
simpler shape.

Pre-bench predictions:

- **S2 step-mid wall-clock: −10% to −20%.** First-visit fraction at
  step-mid (20K sims at initial state) is ~85% per `PROFILE.md`;
  selection loop is roughly the work that's eliminated. With
  `Worker::simulate` at 69.5% self-time and the fast path skipping
  ~70% of that loop body for ~85% of visits, the math is
  0.695 × 0.85 × 0.7 ≈ 41% of profile in scope. Real win is bounded
  by what doesn't get skipped (legal_moves iteration + instant-win
  check still run), so 10–20% is the realistic band.
- **S2 step-easy: similar or larger** (fewer sims → first-visit
  fraction even higher).
- **S2 step-hard: smaller** (50K sims → first-visit fraction lower,
  maybe ~75%). Predict −8% to −15%.
- **S1 game-mid: −5% to −12%**. Per the per-turn transposition log
  (`balatro --target-score 1300 --verbose`), first-visit fractions
  go 82% → 76% → 69% → 38% → 2% over a 5-turn game. The fast path
  wins big on early turns (which dominate wall-clock) and barely
  matters on late turns (which are already cheap via transposition
  hits + 014 leaf shortcut).
- **E1 byte-identical** at every target. The fast path returns the
  same move the existing loop would have returned (first legal move,
  by the strict-`>` tiebreak proof above) and runs the same
  instant-win check.

Falsifiable two ways:

1. E1 isn't byte-identical → the equivalence argument has a hole.
2. Bench gate: S2 step-mid ≤ −5% with p < 0.01 AND step-hard
   directionally negative; otherwise the first-visit selection
   wasn't as wasteful as the model says.

## Motivation

Per `PROFILE.md` (step-mid, total samples 11,318):

| Frame | self time |
|---|---|
| `Worker::simulate` (body) | 69.5% |
| `game::score_hand` | 16.5% |
| `mcts::ucb_score` | 8.3% |
| `NodeStats::is_hopeless` | 2.5% |

The selection loop currently does, per child:
1. Instant-win check on Play moves (calls `score_hand`).
2. HashMap probe `node.children.get(&m)`.
3. `ucb_score` call (sqrt + 2 divs + mul + add, ≥1 cycle fn-call
   overhead each).
4. `is_hopeless` call (early-out for `visits < min_visits` but still
   pays fn-call overhead).
5. Best-tracking compare + maybe-update.

For a brand-new node, steps 2–5 are entirely wasted. The first-visit
fraction at step-mid is ~85% (`PROFILE.md` transposition discussion:
"Transposition rate ≈ 14.5%"). So we waste steps 2–5 on ~85% of all
selection-loop iterations.

Per-child cost of steps 2–5 (back-of-envelope on M4 Pro):
- HashMap miss: ~10–15 cycles
- `ucb_score` call + math: ~20 cycles (currently a function call w/
  `#[inline(never)]`, so call overhead included)
- `is_hopeless` early-out + call: ~5 cycles
- Best-tracking: ~3 cycles
- **Total: ~40 cycles per child wasted on first-visit**

With branching factor ~50–250 per state and ~100K first-visits per
step-mid run, that's 100K × ~100 × 40 ≈ 400M cycles wasted
(~130ms at M4 Pro core clock). Step-mid wall-clock is ~286ms, so
the upper bound on this optimization is ~45%. Real win will be
smaller (we still pay for legal_moves iteration + score_hand
instant-win check + the bookkeeping that the fast path keeps), but
the 10–20% S2 band is well-founded.

### Per-turn transposition rate (from `balatro --verbose`, target=1300)

| Turn | hands_left | first-visit fraction |
|---|---|---|
| 1 | 4 | 82% |
| 2 | 3 | 76% |
| 3 | 2 | 69% |
| 4 | 1 (no discards) | 38% |
| 5 | 3 | 2% |
| 6 | 2 | ~0% |

The fast path is most effective on early turns (which dominate
S1 wall-clock) and lowest-impact on late turns (which are already
cheap via transposition hits and the 014 leaf-shortcut).

## Approach

### Code change in `src/mcts.rs`

In `Worker::simulate`, after `node.visits += 1`, split into two paths
based on `is_new_node` (already computed earlier in the same block):

```rust
let (selected_move, hopeless_count) = {
    use std::collections::hash_map::Entry;
    let entry = self.tree.entry(state);
    let is_new_node = matches!(&entry, Entry::Vacant(_));
    if !is_new_node {
        self.tree_hits += 1;
    }
    let node = entry.or_insert_with(TreeNode::new);
    node.visits += 1;

    let score_needed = state.target_score.saturating_sub(state.score);

    if is_new_node {
        // ── Fast path ────────────────────────────────────────────
        // `node.children` is empty. Every `ucb_score` would return
        // +∞; every `is_hopeless` returns false; the strict-`>`
        // tiebreak picks the FIRST legal move. So just iterate to
        // run the instant-win check and grab the first move along
        // the way.
        let mut first_move: Option<BalatroMove> = None;
        for m in state.legal_moves() {
            if let BalatroMove::Play(hand) = m {
                if crate::game::score_hand(hand) >= score_needed {
                    self.instant_wins += 1;
                    return 1.0;
                }
            }
            if first_move.is_none() {
                first_move = Some(m);
            }
        }
        (first_move.expect("undecided state has legal moves"), 0u64)
    } else {
        // ── Slow path ────────────────────────────────────────────
        // Existing full selection-loop body, unchanged.
        let total_visits = node.visits as f64;
        let ln_total = total_visits.ln();
        let c = self.exploration_constant;
        let hopeless_cfg = self.hopeless_config;

        let mut best_move: Option<(BalatroMove, OrderedFloat<f64>)> = None;
        let mut best_non_hopeless: Option<(BalatroMove, OrderedFloat<f64>)> = None;
        let mut hopeless_count = 0u64;

        for m in state.legal_moves() {
            if let BalatroMove::Play(hand) = m {
                if crate::game::score_hand(hand) >= score_needed {
                    self.instant_wins += 1;
                    return 1.0;
                }
            }

            let stats = node.children.get(&m);
            let score = ucb_score(stats, ln_total, c);

            if best_move.map_or(true, |(_, best_score)| score > best_score) {
                best_move = Some((m, score));
            }

            let is_hopeless = stats.map_or(false, |s| {
                s.is_hopeless(hopeless_cfg.threshold, hopeless_cfg.z_score, hopeless_cfg.min_visits)
            });

            if is_hopeless {
                hopeless_count += 1;
            } else if best_non_hopeless.map_or(true, |(_, best_score)| score > best_score) {
                best_non_hopeless = Some((m, score));
            }
        }

        let m = best_non_hopeless
            .or(best_move)
            .map(|(m, _)| m)
            .expect("legal_moves should not be empty for undecided state");
        (m, hopeless_count)
    }
};
```

After the block: `self.pruned_moves += hopeless_count` (0 on fast
path), then `apply_move`, recurse, backprop — all unchanged.

### What does not change

- `apply_move`, recursion, backprop: untouched.
- `legal_moves`: still called once per visit on both paths.
- The instant-win check: still runs for every Play on both paths.
- 014 leaf shortcut at top of `simulate`: still fires first.
- `ucb_score`, `is_hopeless`, their `#[inline(never)]` diagnostic
  hints: untouched.
- E1 win-rate distribution: must be byte-identical, by the
  equivalence argument above.

### Correctness argument

Let `S0` = the selected_move returned by the existing code when
`is_new_node == true`.

Claim: `S0` is the first move yielded by `state.legal_moves()` for
which the instant-win check does *not* fire.

Proof sketch:
1. All `node.children.get(&m)` return `None` (empty map).
2. `ucb_score(None, _, _) == OrderedFloat(f64::INFINITY)`.
3. The first iteration sets `best_move = Some((m1, +∞))`.
   For subsequent moves with the same score, the strict
   `score > best_score` check is false, so `best_move` does not
   update. The first iter wins.
4. `is_hopeless` for `None` is `stats.map_or(false, ...) == false`,
   so every move is non-hopeless. Same argument applies to
   `best_non_hopeless`: first iter wins.
5. `best_non_hopeless.or(best_move).map(|(m, _)| m)` returns
   `m1` = first legal move not killed by an instant-win short-circuit.

The fast path returns exactly that move. Therefore for every
sequence of random draws, the descent through the tree on a
first-visit step is identical to the slow path's descent. E1
byte-identical.

### Rollback

`git checkout -- src/mcts.rs`. Single-file scope.

### What's deliberately NOT in this experiment

- Removing `#[inline(never)]` from `ucb_score` / `is_hopeless` —
  separate concern, can be done in a follow-up commit. Keeping
  them lets us measure 020's effect in isolation.
- Hoisting `c * sqrt(ln_total)` out of `ucb_score` — slow-path
  optimization, slated for a separate experiment (021). The
  fast path doesn't call `ucb_score` so this experiment is
  unaffected by it.
- Any change to backprop, `apply_move`, or hopeless filtering.

## Results

Bench tag: `exp020`. Baseline tag: `exp018` (= master `93e553c`,
which is post-018; 019 was dropped without code change).
hyperfine n=30 (n=40 for step-easy after the 018-era thermal
spread), warmup=3, on M4 Pro 48 GB.

### S2 (per-call wall-clock)

| Scenario | baseline mean ± σ (s) | candidate mean ± σ (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.0843 ± 0.0156 | 0.0647 ± 0.0031 | **−23.3%** | 5.4e-08 |
| step-mid  | 0.3140 ± 0.0341 | 0.2561 ± 0.0073 | **−18.4%** | 2.3e-10 |
| step-hard | 0.7213 ± 0.0324 | 0.6539 ± 0.0116 | **−9.3%**  | 7.8e-13 |

step-easy delta is partly an artifact of the inflated baseline σ
(documented in BASELINE.md as 3 thermal outliers on the 018 run);
the 020 σ is back to the post-017-style 5% range, so the bench is
also noticeably steadier on this scenario. Even using the 018
median (~0.078 s) the candidate is a clear win.

step-mid and step-hard sit inside their predicted bands (10–20%
and 8–15% respectively). All three reach significance well below
the p < 0.01 gate.

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean ± σ (s) | candidate mean ± σ (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.2868 ± 0.0054 | 0.2669 ± 0.0085 | **−6.9%** | 1.4e-14 |

Inside the predicted 5–12% band. The full-game wall-clock
includes turns 4–6 where the first-visit fraction collapses to
~2% / ~0% — those turns don't benefit, but the early-turn savings
are large enough that the whole-game number still moves 7%.

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 352/400 (88.00%) | 352/400 (88.00%) | +0.00 | 1 |
| 1000 | 115/400 (28.75%) | 115/400 (28.75%) | +0.00 | 1 |
| 1200 |  78/400 (19.50%) |  78/400 (19.50%) | +0.00 | 1 |

**Byte-identical at every target.** This confirms the equivalence
argument: on first-visit the slow path's selection collapses to
"first legal move not killed by the instant-win check," which is
exactly what the fast path returns. Each worker tree explores the
same sequence of states with the same RNG, so every decision
matches.

### Profile delta (step-mid)

Not re-recorded in this experiment. The change in cost structure
is large — `Worker::simulate` self-time should drop substantially
on the fast path, with `ucb_score`, `is_hopeless`, and the
inlined HashMap probe each losing ~85% of their call rate (the
first-visit fraction at step-mid). A re-profile is left as a
follow-up if a future experiment targets the *slow-path*
selection loop and needs an updated per-frame picture; for now
the wall-clock numbers are the load-bearing signal.

## Verdict

**Adopted.** All three S2 scenarios cleared the p < 0.01 gate
with Δ ≤ −5%, S1 game-mid likewise, and E1 is byte-identical at
every target. The model of the wasted work was correct, the
predicted bands held, and the fast-path branch added negligible
overhead to the slow path (step-hard, where the first-visit
fraction is lowest of the S2 scenarios, still showed a 9% win
rather than a regression).

### Decision criteria

- **Adopt** if E1 byte-identical at every target AND Δ S2 step-mid
  ≤ −5% with p < 0.01.
- **Drop** if E1 moves by ≥1pp at any target (correctness bug).
- **Drop** if Δ S2 step-mid > −2% (the model of the wasted work was
  wrong, or the branch added enough overhead to swallow the win).
- **Inconclusive** if step-mid wins but step-hard regresses — the
  first-visit fraction might be lower at 50K sims than the model
  predicts, AND the extra branch is costing more than it saves on
  the slow path. Re-bench with the cumulative `Worker::simulate`
  asm dump in the writeup.

### Expected post-mortem if dropped

The two failure modes worth distinguishing:

1. **Branch-predictor cost on the slow path.** Adding the `if
   is_new_node` branch at the top of the selection block runs on
   every visit, even slow-path ones. The branch is highly
   predictable (the first ~50% of root visits are first-visit,
   the rest are revisits — but the transition is not random, it's
   monotone in visit count), so cost should be near-zero. If
   step-hard regresses while step-mid wins, the predictor isn't
   handling the regime change as well as I think.
2. **The "first move" isn't actually what the slow path picks.**
   Some subtle interaction with `state.legal_moves()` iteration
   order vs. the strict-`>` tiebreak. If E1 shifts, this is the
   likely cause. Diagnostic: log `selected_move` from both paths
   for the same seed on first-visit and compare.
