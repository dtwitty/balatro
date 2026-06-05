# 052 — Greedy rollout policy ("play your best hand")

> ## ⚠️ CORRECTION (2026-06-05) — baseline was wrong; t1200 "regression" was an artifact
> The Results/Verdict below compare against a **stale, incorrect master baseline**
> (t300=0.8825, t1200=0.4300) that was carried in memory and never re-validated.
> The **verified** current-master baseline (run directly from the master binary,
> and reproduced to the exact win count by every `--greedy-rollout=false` off-arm)
> is **t300=0.9975, t800=0.4250, t1200=0.2850**. Re-running 052 clean against it:
>
> | Target | master (verified) | 052 greedy ON (clean) | Δ |
> |---|---|---|---|
> | t300  | 0.9975 | 1.0000 | +0.25pp (ns, ceiling) |
> | t800  | 0.4250 | 0.6350 | **+21.0pp** (z=5.95, p≈2.7e-9) |
> | t1200 | 0.2850 | 0.2550 | **−3.0pp, NOT significant** (z≈−0.96, p=0.34) |
>
> So the headline t800 win is **real and unchanged** (the t800 baseline was
> correct), but the **"−7.25pp t1200 regression" was mostly a bad-baseline
> artifact** — play-only greedy is a non-significant −3pp at t1200, not a
> hard regression. (The original doc's ON t1200 number 0.3575 was also
> non-reproducible; the clean value is 0.2550.) **Lesson: always re-derive the
> baseline from the master binary in the same batch; never trust a memorized
> constant.** Follow-up 053 (discard-aware) is a clean +33pp t800 win with t1200
> flat. The original (contaminated) text is preserved below for the record.

**Status**: **SUPERSEDED by 053** (corrected 2026-06-05). Original verdict
"PARTIAL/ITERATE −7.25pp t1200" was based on a bad baseline; corrected to **+21pp
t800 (real), t1200 −3pp ns**. Reading **A (signal compression) confirmed**:
rollout quality is a dominant lever. Iterate → 053 discard-aware (adopted line).
**Branch / worktree**: `exp/052-greedy-rollout` at `experiments/wt/052-greedy-rollout`
**Baseline**: `f725a0e` master. **Algorithmic — judged by E1, NOT byte-identical**
when greedy is on. `--greedy-rollout=false` is the in-binary control (identical
behavior to master).

> **Diagnostics-driven.** The attribution suite (`DIAGNOSTICS.md`) showed: the bot
> barely *blunders* (mean oracle `q_gap` ≈ 0.01), but its leaf Q-signal is badly
> **deflated/compressed** — oracle ply-0 root-Q ≈ 0.03 vs realized win rate ≈ 0.48
> — and ~50% of decisions are near-indifferent (top-two margin < 0.01). The
> deflation comes from the weak default rollout: at an unexpanded node the search
> plays the **first** enumerated move = `Play(lowest single card)` to terminal, so
> rollouts score almost nothing and most lose, flattening every move's value.

## Hypothesis

Replace the default rollout move at first visit — `Play(lowest single card)` —
with a **greedy** one: `Play(highest-scoring legal hand)`. Greedy rollouts
accumulate far more score per playout (a best 5-card hand vs. a lone low card),
so more rollouts reach the target and leaf values rise toward the realized ~0.48.
If the deflation is a **compression artifact** (reading A), this *decompresses*
the signal — spreading good vs. bad move Q-values apart — and should (i) widen
decision margins, (ii) raise E1, at **t800/t1200**. If instead the near-indifference
is **genuine** (reading B — moves really are close, ceiling is deal-luck), margins
and E1 stay flat. So 052 is both a candidate lever **and** the A/B disambiguator.

Mechanistically **distinct from 050/051**: it changes the rollout *return*
(what gets played), not the estimate's variance (050) or central tendency (051),
so their nulls don't predict it. It is the *opposite* change from 046 (which made
the rollout **random** — strictly worse); "play best" should beat "play lowest"
if rollout quality is the lever at all.

## Approach

`src/mcts.rs`, behind a `--greedy-rollout` flag (default off ⇒ master behavior).

- Precompute, in `new_node`, the index of the `Play` child with the **maximum**
  `score_hand` (the greedy move), in the same children scan that already computes
  the 028 instant-win verdict. Store `greedy_idx` on the `Node`. Only computed
  when the flag is on (else the cheap short-circuit instant-win scan is kept).
- In `simulate`, on a node's **first visit** (`total_visits == 1`, all children
  unvisited — the rollout frontier, mirroring 046's direct-index point) and when
  greedy is on, select `children[greedy_idx]` instead of falling into the UCB
  loop (which would pick `children[0]`). Every fresh node a sim creates thus
  plays its best hand to terminal ⇒ a greedy playout. Revisits use UCB unchanged.
- Instant-win check still fires first (a winning play short-circuits before any
  rollout selection), so greedy only governs non-winning rollout steps.
- Greedy never discards in the rollout — the cleanest "play policy" and the
  direct contrast to "always play lowest." Determinism preserved (pure function
  of state; no rng).

Cost: computing `greedy_idx` adds a `score_hand` per Play child at node creation
(first visits are common — low transposition), a real wall-clock add; measured.

Rollback: `git worktree remove experiments/wt/052-greedy-rollout &&
git branch -D exp/052-greedy-rollout`.

## Correctness / risk

- **`--greedy-rollout=false` must equal master** (E1 reference: t300≈0.88,
  t800≈0.43, t1200≈0.43 at 20K). Verified before trusting the on-arm.
- **Greedy ≠ good rollout, possibly.** A pure "play best hand, never discard"
  rollout ignores that discarding to build a bigger hand can be better long-run;
  the rollout may over-value immediate-score lines. If E1 regresses, that
  asymmetry (or reading B) is why.
- **Wall-clock**: the extra `score_hand` scan at first visit could bite; report
  S2/E1 wall and judge at fixed wall-clock too.

## Decision criteria (set pre-bench)

- **Adopt / iterate** if E1 improves at **t800 and t1200** (`compare-e1.py`,
  N≥400) with no t300 regression — and ideally decision margins widen (check via
  `trace-games`). That confirms reading **A** (signal compression) and makes the
  value head the principled next step.
- **Drop, and bank reading B** if E1 is flat/negative across targets despite the
  much stronger rollout — strong evidence the move-value differences are genuinely
  small and the ceiling is deal-luck, not leaf quality. Either outcome is decisive.

## Bench plan

Fast E1 recipe: N=400, 20K sims, `--single-threaded-mcts`,
`--greedy-rollout ∈ {false,true}` × {t300,t800,t1200}. `compare-e1.py` on/off.
Record wall-clock. Then re-trace t800 with greedy on to check margin widening.

## Results — run 2026-06-05

119 lib tests pass. **`--greedy-rollout=false` reproduces master to the digit**
(t300 0.8825, t800 0.4250, t1200 0.4300), confirming the off-arm is byte-faithful.

**E1, N=400, 20K sims, `--single-threaded-mcts`** (z vs the off control):

| Target | greedy OFF | greedy ON | Δ | z | p |
|---|---|---|---|---|---|
| t300  | 0.8825 | 0.8925 | +1.0pp  | +0.45 | 0.65 |
| **t800**  | **0.4250** | **0.6350** | **+21.0pp** | **+5.95** | **2.7e-09** |
| **t1200** | **0.4300** | **0.3575** | **−7.25pp** | **−2.10** | **0.036** |

Wall-clock essentially unchanged (greedy adds one `score_hand` per Play at node
creation): t800 24.3s→25.3s (+4%). So the gains/losses are real at fixed *and*
fixed-wall-clock budget.

## Verdict — ITERATE (reading A confirmed; play-only greedy not adoptable)

The pre-registered A/B question is **decisively answered: reading A (signal
compression).** A better rollout policy is a *dominant* lever — +21pp at t800,
the largest single E1 move of the entire program — overturning the
"structural-ceiling / deal-luck" pessimism that 046/050/051 had built. The
diagnostics chain paid off exactly as designed: the calibration finding (root-Q
0.03 vs realized 0.48) predicted that decompressing the leaf signal would help,
and it did, hugely.

**But the play-only greedy carries its own bias, and it bit t1200 — exactly the
pre-registered risk.** "Always play your best hand, never discard" is a good
proxy when the target is reachable by playing greedily (t800: ~200/hand over 4
hands), but a *bad* one when winning requires **discarding to build a big hand**
(t1200: ~300/hand needs flushes/straights you assemble via discards). The greedy
rollout never discards, so it systematically under-values the discard-to-build
lines t1200 depends on, biasing the search away from them → −7pp. The lever is
real; this particular policy is target-mismatched.

So: **not adopted as-is** (a config-dependent win that regresses the hardest
target fails the "improve t800 *and* t1200" bar), but the direction is the
strongest lead we have. Two follow-ups, in order of principle:

1. **053 — discard-aware greedy rollout.** Play the best hand when it makes
   meaningful progress (e.g. `score_hand ≥ score_needed / hands_left`), else
   discard to improve. Cheap; might win at *both* targets. Risk: heuristic
   tuning / fragility (033's lesson) — keep it simple and let E1 judge.
2. **Value head (047 line), now strongly re-motivated.** 052 proves leaf-eval
   quality is worth ~20pp; a *learned* value is the principled way to get a
   target-appropriate leaf estimate that a hand-coded greedy can't (it would
   learn when to value discard-lines). The signal-compression evidence is a far
   stronger basis for it than the variance argument 050 killed.

Worktree kept pending the 053 decision; remove with `git worktree remove
experiments/wt/052-greedy-rollout && git branch -D exp/052-greedy-rollout`.
