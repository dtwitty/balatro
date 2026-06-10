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
- **A smaller, exacter tree is closed too** (063 neutral/negative; R3+R4). Widening
  the tree changes neither strength nor wall-clock at 200K, and the un-prioritized
  move tail is *not* junk (random capping hurts at low sims).

So Tiers 1 and 1′ are **both exhausted**. After five sub-lines, every "be cleverer
about *which* move or *how* to score a leaf" lever has died for the *same* §0
reason: at 200K the bottleneck is **sample count against draw variance**, not
cleverness. **The only constructive lever left is more effective sims (R6 perf)** —
sim count *is* sample count, the one quantity that doesn't wash out.

**But measure before you build.** Even R6 is marginal on the observed curve: t800
20K→200K (10× sims) bought only **+1.7pp** (0.780→0.797), so R6's realistic ~2×
gives ≈ +0.5pp — at the edge of CI noise. Before investing, run the
**ceiling-characterization** (see *Frontier* below): if the sim-budget curve is
flat at 200K and most losses are dead deals, the honest conclusion is that the bot
is at the game's achievable ceiling and the *strength* phase is **done**.

**Learning tags:** 🚫 = no learning (and should stay that way) · 🔧 = non-learning
core, *could* be extended with learning later.

---

## Frontier (now leading) — characterize the ceiling, *then* decide on perf

The next move is **not** another lever — it's measuring whether any lever (perf
included) can still pay. Two cheap experiments, in order:

### F1. Sim-budget sensitivity at t1200 🚫 ← **recommended first; cheap, decisive**
**Question.** Is the win-rate still *climbing* with sims at the production budget,
or saturated? Run t1200 (the only target with real headroom, ~52%) at 20K / 60K /
200K / 600K, single-threaded, N=400. **If the curve is flat by 200K → more sims
(R6) is futile → strength phase is done.** If it's still climbing steeply → R6 has
genuine headroom and is worth building. One overnight run answers "is perf even
worth it." *(t800 already shows a shallow slope: 10× sims = +1.7pp.)*

### F2. Dead-deal oracle 🚫
**Question.** Of the games we lose, how many are *recoverable blunders* vs *dead
deals* (no policy wins them)? Take each loss and re-run with a huge budget (and/or
exact last-1–2-ply endgame). The fraction that flip to wins is the **entire**
remaining headroom across *all* levers combined. Diagnostics already hint "the bot
barely blunders" ⇒ expect this to be small. If ~5%: declare victory. If ~20%:
something structural is still on the table and worth hunting.

**Disposition rule.** If F1 is flat and F2 is small, the bot is at the achievable
ceiling for this game; close the strength program and pivot effort to the north-
star tooling/perf for its own sake, not for win-rate. Only invest in R6 (below) if
F1 shows the sim curve is still climbing at 200K.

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

## CLOSED — Tier 1′ (a smaller, exacter tree)

### ~~R3. Progressive widening on the move dimension~~ 🔧 — **CLOSED NEUTRAL/NEGATIVE (063, 2026-06-10)**
Implemented (off/random/heuristic, `m(N)=⌈k·N^α⌉`) and refuted. At 200K (t800) all
three arms = 0.797–0.800, fully overlapping CIs, **and identical wall-clock**
(690/692/707 s). Both halves of the hypothesis failed:
- **No strength.** Widening didn't "buy depth that converts" — at 200K the tree is
  already deep enough that the marginal interior node doesn't change the root
  decision (§0).
- **No speed.** The perf pretext (fewer eligible children ⇒ fewer UCB evals ⇒
  faster sims) is **refuted**: per-sim cost lives in the **rollout/draw, not the
  UCB child-scan**. Heuristic was even ~2% *slower* (per-node Vec+sort).
- **Low budget HURTS.** At 20K, `random` −12.5pp (disjoint CIs): the tail is **not**
  junk — with few sims, good moves live in the un-prioritized tail.
Not adopted; code stays inert (`WideningConfig::Off` = byte-identical master) on
the branch for the record, **not merged**. Full results: `063-progressive-widening.md`.

### ~~R4. Dominance / action elimination~~ 🚫 — **CLOSED (subsumed; confirmed by 063)**
Was demoted (syntactic dominance is empty under draw fan-out; the only valid form
is an empirical paired test, unaffordable at the 0.002 good-vs-good gap with CRN
neutral). **063 closes it outright:** the 20K `random` harm proves the move tail
contains good moves, so elimination — which *expands* the tail then prunes it —
cannot be a net win where widening (which never expands it) already isn't. One
negative retires both lines.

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

### R6. Close the multi-thread efficiency gap 🚫 — **GATED on F1**
**Gate.** Only worth building if **F1 shows the t1200 sim curve is still climbing
at 200K.** If F1 is flat, 2× sims buys ≈ +0.5pp (t800 slope: 10× = +1.7pp) and R6
is not worth the engineering cost.
**Hypothesis.** `BASELINE.md` shows only **~3.6× of 14 cores** effective at t800
(user/wall ratio) — the shared `DashMap` tree's shard contention and virtual-loss
write traffic are the suspected bottleneck. Recovering even half the lost
parallelism ≈ 2× effective sims at fixed wall-clock.
**Mechanism.** *More effective sims is the one lever that reliably converts to
strength at the 200K production budget* — rollout/leaf quality washes out, but
sim count does not (the slope is shallow but real). Every position benefits; no
model, no schedule.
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
