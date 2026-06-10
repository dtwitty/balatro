# Experiment roadmap (strength)

**Written 2026-06-09, refreshed 2026-06-10** after the rollout sub-line closed
(059–062). This is the prioritized list of **strength** experiments. Ordering is
by expected win-rate return; every item carries its **learning posture**. See
`STATE.md` for the full synthesis and `POSTMORTEM-learning.md` for the learning
line in depth.

## The lesson that sets the priority

Measured structural finding (`POSTMORTEM-learning.md` §0): **outcome variance is
dominated by the card draw, and among the good moves the value gap is ~0.002
win-prob.** Across two full sub-lines we have now also established:

- **Learning is closed on both axes** — move-ranking (033/056/058) and
  leaf-value (047/055) are structurally capped at production scale.
- **Rollout-policy quality is a low-budget-only lever** (059 neutral, 060 small
  high-sim-only, 061 fails wall-clock, 062 distill *refuted*). It washes out by
  ~20K sims; it is not a 200K-budget lever. *Root-optimal ≠ rollout-optimal.*

So Tier 1 (variance reduction + rollout quality) is **exhausted**. The live
frontier is **non-learning structural** work: a smaller, exacter tree, and more
effective sims to spend on it.

**Learning tags:** 🚫 = no learning (and should stay that way) · 🔧 = non-learning
core, *could* be extended with learning later.

---

## CLOSED — Tier 1 (variance reduction + rollout quality)

Kept for the record; do not re-open without new evidence.

- ~~**R1. Common Random Numbers**~~ 🔧 — built (059), **NEUTRAL**. Coupling
  sibling draws didn't beat independent sampling. The 0.002 Q-gap is not resolved
  by variance reduction at the budgets tested.
- ~~**R2. Better rollout policy beyond greedy**~~ 🔧/🧠 — **CLOSED** across
  060 (smart-discard, +1–3.5pp high-sim only, unmerged), 061 (learned rollout,
  fails wall-clock gate), 062 (teacher-distilled rule, *hurt* −9.7pp @2000 sims).
  Lesson: a rollout needs a good *estimator*, not a good *player*; greedy already
  is one. No rollout-policy change is a production-budget strength lever.

---

## Tier 1′ (now leading) — a smaller, exacter tree

### R3. Progressive widening on the move dimension 🔧  ← **recommended lead → exp 063**
**Hypothesis.** With ~436 moves × draw fan-out, the search fans out 436-wide at
every *interior* node before it can go deep. Cap expanded children at
`m(N) = ⌈k·N^α⌉` of parent visits `N`, so budget concentrates and the tree gets
**deeper** for the same sims.
**Mechanism — corrected.** The win is at **interior** nodes, *not* the root: with
α≈0.5 the root at 200K visits has `√200000 > 436`, so it expands everything
anyway (matches 057 touching all moves at 200K). Low-visit interior nodes are
where the 436×436×… compounding lives, so widening **buys depth** — and depth, unlike
rollout quality, does **not** wash out at the production budget.
**Ordering — random first (the §0-correct default).** Move-ordering signal is
*thin* (`action_score` hits the teacher's top move only 44%), so a confident
heuristic risks the "sharper = worse" failure (systematically excluding a good
move). **Random subsampling never systematically excludes.** So the ladder is:
control (off) → random-√n → class-balanced heuristic (top-k plays by score + k
"reasonable" discards, the latter reusing 060's smart-discard scorer in a role it
*is* suited for: choosing which discards to consider).
**Guards.** Keep the 028 instant-win scan over *all* children (a winning play can
never be hidden); hopeless-pruning still runs on the eligible subset; control arm
is byte-identical to master. 🚫 on any learned ordering.
**Full design + arms + measurement:** `063-progressive-widening.md`.

### R4. ~~Dominance / move-set reduction~~ → action elimination (demoted, likely subsumed) 🚫
**Why demoted.** Syntactic dominance is **empty** here: distinct moves always
differ in retained cards and/or draw count, so neither dominates under the draw
fan-out (a Pair kept now can become Quads after the draw — Trips does *not*
dominate it). The only valid definition is **empirical** — a paired hypothesis
test showing move A's rollout value ≥ B's (action elimination / best-arm racing).
But (a) we already run **hopeless pruning** (Wilson UB < 0.01), an absolute-
threshold version that kills the blunder tail; (b) a *relative* test only adds
value among **good-vs-good** pairs, separated by **0.002 win-prob (§0)** — an
unaffordable sample count, and CRN (the natural variance-reducer for the paired
test) was **neutral (059)**. And **elimination expands the tail then prunes it,
while widening never expands it** — widening dominates on cost. Revisit only if
063 shows the tail is genuinely costly *and* a cheap good-vs-good test appears.

---

## Tier 2 — exploit closed-form structure

### R5. Exact endgame backward induction 🚫
**Hypothesis.** The 027 short-circuit already resolves the *final* hand exactly
(`hands_left == 1 && discards_left == 0`). Push it back one or two plies: with few
hands/discards left and the deck known, the value is computable by exact
expectation over the (bounded) remaining draws instead of rolled out. 055's
"option B" — the one non-variance mechanism never tested.
**Mechanism.** Removes rollout noise *entirely* at the layers where it is exactly
removable. No learning, no training loop.
**Why lower — the collapse.** Tractable exact reach is basically *just* the last
ply we already do (027). Adding one ply is `218 plays × C(deck,k)` draw outcomes
(`C(40,5) ≈ 660K`/play, ~100M+ leaf evals/decision), and even if paid the 2-ply
value reduces to **P(best drawn hand ≥ threshold)** — no closed form, so you
estimate it by sampling draws, i.e. you've reinvented a focused rollout. So exact
2-ply **either blows up or collapses into last-ply value estimation** — which is
variance reduction, and **059 showed that neutral.** Defer unless a narrow,
genuinely-exact sub-case (tiny remaining deck) is worth special-casing.

---

## Tier 3 — throughput (perf that converts to strength)

### R6. Close the multi-thread efficiency gap 🚫
**Hypothesis.** `BASELINE.md` shows only **~3.6× of 14 cores** effective at t800
(user/wall ratio) — the shared `DashMap` tree's shard contention and virtual-loss
write traffic are the suspected bottleneck. Recovering even half the lost
parallelism ≈ 2× effective sims at fixed wall-clock.
**Mechanism.** *More effective sims is the one lever that reliably converts to
strength at the 200K production budget* — rollout/leaf quality washes out, but
sim count does not. Every position benefits; no model, no schedule.
**Why a tier of its own.** It's a perf project (lives partly in `README.md`'s
backlog), but unlike a pure micro-opt it has a *direct, measured* strength path,
so it belongs on the strength roadmap. Higher engineering cost / higher ceiling
than R4.
**Approach.** Profile shard contention (per-shard hit counters), try sharded or
lock-free child-stat updates, batch virtual-loss undo, or partition the tree by
subtree across workers. Each is independently A/B-able on sims/sec then E1.

---

## Explicitly de-prioritized (see `POSTMORTEM-learning.md`, `STATE.md`)

- ❌ Learned root policy prior for strength (033/056/058) — three negatives, one
  structural cause (§0c). Needs a passing §0c learnability test to revive.
- ❌ Learned leaf value as a rollout *replacement* (047/055) — closed.
- ❌ Rollout-policy improvement, learned or hand-tuned (060/061/062) — low-budget
  only; not a production lever.
- ❌ CRN / sibling-draw coupling as formulated (059) — neutral.
- ⚠️ ISMCTS / determinization — no hidden adversarial info; not the lever.

## How to run one

Standard harness in `README.md` (worktree → S1/S2/E1 → compare). Strength items
are judged by **E1 at the 200K production budget** (and at **fixed wall-clock**
when they change per-sim cost). Each item becomes an `NNN-slug.md` from
`000-template.md` when picked up.
