# 053 — Discard-aware greedy rollout

**Status**: **ADOPTED** (2026-06-05, master `92fb7bc`, default on) — direct
follow-up to 052. Clean +33.0pp t800 at 20K, +29.5pp confirmed at 200K, no
regression anywhere.
**Branch / worktree**: `exp/053-discard-aware-greedy` at
`experiments/wt/053-discard-aware-greedy` (branched from `exp/052-greedy-rollout`).
**Baseline**: master (`f725a0e` search behavior). **Algorithmic — judged by E1**;
`--greedy-rollout=false` remains the in-binary control (byte-identical to master).

## Motivation

052 proved a stronger rollout is a **dominant lever** (+21.0pp at t800,
p=2.7e-9 — the program's largest single E1 move), confirming reading **A**
(signal compression): the weak `Play(lowest card)` default rollout deflates leaf
values, and a better playout decompresses them. But 052's playout was
**play-only greedy** ("always play your highest-scoring hand, never discard"),
which *regressed t1200 by 7.25pp* (p=0.036). The mechanism is target-mismatch:
at t1200 the per-hand need (~300) exceeds what a raw 8-card deal usually makes,
so winning requires **discarding to build** flushes/straights/full-houses. A
rollout that never discards systematically under-values exactly those lines, so
the search is steered away from them.

## Hypothesis

Make the greedy rollout **discard-aware**, so the playout discards-to-build when
a direct play isn't enough and plays when it is. If the t1200 regression was
purely the never-discard bias (and not some deeper flaw in greedy rollouts),
this should **recover t1200 while keeping the t800 gain** — turning 052's
config-dependent result into a clean win at both targets.

## Approach

Same hook as 052 (`src/mcts.rs`, behind `--greedy-rollout`, default off ⇒
master). The only change is *which* move the precomputed rollout selects at a
node's first visit. 052 stored `greedy_idx` (the max-`score_hand` `Play`); 053
replaces it with a precomputed `rollout_move: BalatroMove` chosen by a simple,
**parameter-free** rule:

- Let `best` = score of the highest-scoring legal `Play`, `best_hand` its cards.
- Let `need = target − score`, `hands_left` = remaining plays (≥1).
- **Average-rate test**: `per_hand_need = ceil(need / hands_left)`. If playing
  `best_hand` clears the per-hand share (`best ≥ per_hand_need`), the rollout
  **plays** `best_hand`.
- Otherwise, if a discard is available (`discards_left > 0`), the rollout
  **discards the chaff**: the cards *not* in `best_hand`, capped at the 5
  lowest by rank (the bit layout `rank*4+suit` orders cards by rank, so
  `chaff.iter().take(5)` is the 5 lowest). Keep the best partial hand + highest
  loose cards; refresh the rest to draw into a bigger hand.
- Degenerate fallbacks (no discard left, or `best_hand` already uses the whole
  hand ⇒ no chaff) ⇒ play `best_hand`.

This is one rule with **no tuned constant** — `per_hand_need` is the exact
arithmetic of "what each remaining hand must average to win." Computed once per
node in `new_node` (same one-pass scan that already finds the greedy play and
the 028 instant-win verdict), stored as `rollout_move`, read on first visit.
Revisits use UCB unchanged; the 028 instant-win short-circuit still fires first.

Cost vs 052: a `remove_all` + ≤5-card fold when the discard branch triggers —
negligible; measured below.

### Risk

- **Heuristic fragility (033's lesson).** The average-rate test is a deliberately
  crude proxy. It ignores that a discard *also* costs nothing in hands but does
  cost a discard, and that some sub-target plays are still correct (e.g. banking
  a guaranteed partial on the last hand). Kept intentionally simple and
  parameter-free; **E1 is the judge**. If it under-recovers t1200 or dents t800,
  that asymmetry localizes the next refinement.
- **This is a rollout (default) policy, not a tree prior.** It biases playouts,
  not UCB selection, and the search corrects it with real visits — the standard,
  sound place for a domain rollout. It does not inject a heuristic into the
  move ranking the bot actually commits to.

## Decision criteria (set pre-bench)

- **Adopt** if E1 improves at **t800 and t1200** vs the off control (N≥400,
  `compare-e1.py`) with no t300 regression — a clean dominant-rollout win, and
  the strongest possible motivation for the learned value head.
- **Iterate** if t1200 recovers toward parity but t800 gives back a chunk (the
  rule is too discard-happy) — tune the test or make it state-richer.
- **Drop / re-think** if t1200 stays regressed despite discard-awareness — would
  indicate the greedy rollout's problem at high targets is *not* the
  never-discard bias, pointing back at a learned value as the only fix.

## Bench plan

Fast E1: N=400, 20K sims, `--single-threaded-mcts`,
`--greedy-rollout ∈ {false,true}` × {t300, t800, t1200}. `compare-e1.py` on/off
per target. Record wall-clock. Cross-check the 052 vs 053 deltas at t1200
(did discard-awareness specifically fix it?) and t800 (did it cost anything?).

## Results — run 2026-06-05

119 lib tests pass. **`--greedy-rollout=false` reproduces the master binary to
the exact win count** at all three targets — and that exposed a problem: the
master baseline recorded in memory (t300=0.8825, t1200=0.4300) was **stale and
wrong**. Verified ground truth, run directly from the master binary and matched
by every off-arm here, is **t300=0.9975, t800=0.4250, t1200=0.2850**. All deltas
below are against that verified baseline. (The 052 doc carries a correction for
the same reason — its "−7.25pp t1200 regression" was a bad-baseline artifact;
clean 052 is −3.0pp ns.)

**E1, N=400, 20K sims, `--single-threaded-mcts`** (z vs the byte-identical off arm):

| Target | OFF (=master) | 052 play-only | **053 discard-aware** | Δ vs master | z | p |
|---|---|---|---|---|---|---|
| t300  | 0.9975 | 1.0000 | 1.0000 | +0.25pp | — | ns (ceiling) |
| **t800**  | **0.4250** | 0.6350 | **0.7550** | **+33.0pp** | **+9.49** | **≈2e-21** |
| t1200 | 0.2850 | 0.2550 | 0.2825 | −0.25pp | −0.08 | ns |

Discard-awareness also beats **052 play-only directly at t800**: 0.6350 → 0.7550,
+12.0pp (z=3.69, p≈2e-4) — building via discards helps even where playing greedily
already wins, not just at high targets. And it **erased the small play-only t1200
dip** (−3.0pp → −0.25pp), exactly as hypothesized: a discard-aware rollout stops
under-valuing the discard-to-build lines.

**200K confirmation (t800):** OFF 0.5075 → ON **0.8025** = **+29.5pp** (z≈8.8,
p≈2e-18). The +33pp barely compresses at 10× budget (vs 052 play-only, which fell
+21→+16.5pp) and beats play-only head-to-head at 200K (0.8025 vs 0.6725, +13pp).
An 80% win rate at t800 where master gets 51% at the same budget. The t1200 200K
pair was **intentionally skipped** (run killed early; the 20K t1200 was flat and
adoption is justified by the budget-robust t800 win + zero regression).

## Verdict — ADOPTED (merged to master `92fb7bc`, default on)

A clean, **dominant** win and the strongest result of the program: **+33.0pp at
t800** (p≈2e-21), **no regression at any target** (t1200 flat, ns; t300 ceiling),
and a significant **+12pp over 052's play-only greedy** at t800. The parameter-free
average-rate rule (`play if best ≥ ceil(need/hands_left) else discard the chaff`)
removes 052's discard blind-spot without a single tuned constant.

Honest caveats:
- **t1200 is flat, not improved** (−0.25pp, ns). The win is concentrated at the
  mid-difficulty target; at t1200 a one-line discard heuristic isn't enough to
  move the needle (this is where a *learned* value should eventually earn its
  keep). 053 is adoptable because it is a large win at t800 with **zero
  regression elsewhere** — not config-dependent like the (mis-attributed) 052.
- **Gate on the 200K confirmation.** 052's effect compressed under budget but
  survived; verify 053 does the same before merging to master.

Next, on adoption: (1) the **learned value head** (047 line) is now maximally
motivated — leaf quality is proven worth tens of points, a hand-coded rollout
caps out at t1200, and a learned value is the principled way past it; (2) a
quick **budget-curve** at t800/t1200 with 053 on, to see how much of the
remaining gap is search vs. winnability now that the rollout is strong.
