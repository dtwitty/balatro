# Experiment roadmap (strength)

**Written 2026-06-09**, after the learning line closed (`POSTMORTEM-learning.md`).
This is the prioritized list of **strength** experiments (not pure-perf — those
live in `README.md`'s performance backlog). Ordering is by expected win-rate
return, and every item is tagged with its **learning posture**.

## The lesson that sets the priority

The measured structural finding (`POSTMORTEM-learning.md` §0): **outcome variance
is dominated by the card draw, and among the good moves the value gap is ~0.002
win-prob.** Therefore:

- **Levers that attack chance-evaluation quality and variance win.** The only
  adopted strength change in the whole line — greedy rollout (052/053, +21..+33pp
  t800) — is exactly this.
- **Levers that attack move-ranking lose** (033/055/056/058), because picking
  among near-tied good moves buys ~nothing and confident-wrong ranking erodes
  load-bearing breadth.

So the roadmap below leads with **variance reduction, rollout quality, and
tree-size control**, and treats learning as a *supporting* tool aimed at
evaluation — never again as a root move-prior or leaf-value replacement for
strength.

**Learning tags:**
🚫 = no learning (and should stay that way) · 🔧 = non-learning core, *could* be
extended with learning · 🧠 = learning is the core bet, but aimed at the
*evaluation* lever (not move-ranking), so it escapes the §0 headwind.

---

## Tier 1 — attack the measured bottleneck (draw variance)

### R1. Common Random Numbers / paired-draw evaluation 🔧→🧠
**Hypothesis.** Sibling moves at a node are currently each evaluated against
*independently* sampled futures, so the variance of their *difference* is huge —
exactly why resolving a 0.002 Q-gap takes a fortune in sims. Evaluate competing
moves against the **same** sampled draw futures (common random numbers /
antithetic variates) so the variance of the *comparison* collapses and selection
sharpens for the same budget.
**Mechanism.** Attacks draw variance directly — the #1 measured bottleneck. CRN
is textbook for ranking-under-common-noise; nothing in the engine does it today
(per-sim `WyRand` is independent across siblings).
**Why #1.** Highest expected return, non-learning first cut, novel for this
engine, and it targets the thing §0 says actually limits us.
**Design risks.** The transposition tree keys by state and resolves draws via
per-sim RNG; coordinating shared draw tapes across siblings without breaking the
DashMap transposition model is the real work. Prototype on a single node's
children before threading it through `simulate`.
**Learning extension (🧠).** A learned **control variate** (baseline value
subtracted inside the estimator — reusing 055's `value_model`/`cheap_model`
infra, but as a *baseline*, not the estimator) compounds the variance reduction.
This is a learning role the 055 verdict does **not** kill (055 was about
*replacing* the rollout).

### R2. Better rollout policy beyond greedy (053) 🔧 / 🧠
**Hypothesis.** Greedy "play your best hand, discard-aware" (053) was the big win
but is myopic — it never plays for setup (e.g., discarding to fish a flush it can
see forming). A smarter rollout (1-ply lookahead, or a learned cheap policy)
gives a less-biased estimate of value under good play, improving every node's
evaluation.
**Mechanism.** Same lever as the proven 052/053 win (evaluation quality), pushed
further.
**Why high.** Directly extends the only thing that has ever worked. Bounded
upside (greedy is already strong) but low risk.
**Gate.** Fixed **wall-clock**, not fixed sims — the rollout runs to terminal
many times, so any per-ply cost (especially a 🧠 learned policy) must pay for
itself in better evaluation. This is the 055 gate, applied to the rollout
*policy* rather than a value replacement.

---

## Tier 2 — tame the 436×draw tree

### R3. Progressive widening on the move dimension 🔧
**Hypothesis.** With ~436 moves × draw fan-out, low-budget search force-visits
every move once before it can exploit (057: even at 200K sims it still touches
all ~404 legal moves). Cap the number of expanded moves as a function of parent
visits (progressive widening), ordering candidates by the cheap `action_score`
heuristic, so budget concentrates on plausible moves and each gets more draw
samples.
**Mechanism.** Shrinks the effective tree → more draws averaged per surviving
move → lower-variance comparisons (compounds R1). Flagged as the next lever in
the `rollout-tree-split-054` memory.
**Learning posture.** Keep the widening *order* heuristic — §0 says move-ordering
value is thin, so a learned ordering is not worth the inference cost. 🚫 on the
ordering net specifically.

### R4. Dominance / move-set reduction (backlog P12) 🚫
**Hypothesis.** Many of the 436 moves are dominated (a Pair play when the same
cards make Trips; a strict subset of an already-enumerated Flush). Prune them in
`legal_moves`. Fewer moves → more sims per move → better draw averaging, **and**
a pure-perf win (smaller UCB loop).
**Mechanism.** Strength *and* perf in one; concentrates visits without any model.
**Why here.** Cheap, low-risk, compounds R1/R3. Already scoped as P12 in
`README.md`.

---

## Tier 3 — exploit the closed-form structure

### R5. Exact last-ply backward induction 🚫
**Hypothesis.** On the final hand (no draws left, `hands_left == 1`), the optimal
play is closed-form (play the highest-scoring legal hand vs the threshold).
Backward-induct from this exact terminal layer instead of rolling it out. This is
055's "option B" — the one non-variance mechanism we **never tested**.
**Mechanism.** Removes rollout noise entirely at the layer where it is removable,
exactly — a structural asset, no learning, no training loop.
**Why lower.** Affects only the last ply, so bounded reach, but it is exact and
cheap to try.

---

## Explicitly de-prioritized (see `POSTMORTEM-learning.md`)

- ❌ **Learned root policy prior for strength** (033, 056, 058/ExIt) — three
  independent negatives, structural cause in §0c. Do not revive without first
  passing the §0c learnability test (target signal at the decisions that matter).
- ❌ **Learned leaf value as a rollout *replacement* for strength** (047, 055) —
  closed; move ranking is not bottlenecked by leaf-estimate quality.
- ⚠️ **ISMCTS / determinization repair** — solves a problem we do not have
  (no hidden adversarial info; the search already determinizes honestly per-sim).

## How to run one

Standard harness in `README.md` (worktree → S1/S2/E1 → compare). Strength items
are judged by **E1 first** (and at **fixed wall-clock** when they add per-sim
cost). Each item becomes an `NNN-slug.md` from `000-template.md` when picked up.
