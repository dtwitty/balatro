# State of the project — strength engineering

**Written 2026-06-10.** The authoritative "where we are / how we got here / what
we learned / what's next" synthesis. Companion docs: `POSTMORTEM-learning.md`
(the learning line in depth), `ROADMAP.md` (the prioritized forward plan),
`BASELINE.md` (canonical numbers), `DIAGNOSTICS.md` (the observability suite).

---

## 1. Where we are now

The production engine is **tree-parallel MCTS** (shared `DashMap` tree, virtual
loss, arena nodes) with a **discard-aware greedy rollout** at the leaves and the
rollout/tree split that bounds memory. Canonical strength at the 200K-sim
production budget (`BASELINE.md`):

| Scenario | Win rate (200K sims, N=100) |
|---|---|
| t300 (one-play) | 90% |
| t800 (standard) | 49% |
| t1200 (hard + extra discard) | 52% |

**The state of the search, in one line:** the bot barely blunders, the easy wins
are banked, and we have *measured* that the two obvious ways to push further —
ranking moves better, and evaluating leaves with a learned value — are
structurally capped at this budget. What remains untested is **non-learning
structural** work on the shape and exactness of the tree itself.

---

## 2. How we got here (the arc)

Four phases, in order:

**Phase A — performance foundation (037–049).** Tree parallelism (037), arena
nodes (040), single-alloc nodes (041), fused UCB/hopeless (042), per-thread
counters (048). This is what makes everything since run in minutes, not hours.
Net: the harness can A/B a hypothesis at 200K sims across hundreds of games in a
coffee break. No direct strength, all leverage.

**Phase B — the one big strength win (052/053/054).** The **greedy rollout** —
"play your best hand, discard-aware, all the way to terminal" — replaced the old
"first legal move" playout and delivered **+33pp at t800** (the single largest
strength jump in the project). 054 then split the rollout from tree expansion,
fixing a >50 GB memory blowup (nodes/sim 4.83 → 1.00) and netting a **1.9×**
speedup at no strength cost. **This is the lever that works, and understanding
*why* set the agenda for everything after.**

**Phase C — the learning line, closed (033, 047, 055, 056, 057, 058).** Across
many cycles we tried to add a *learned component* to pick moves better (a policy
prior) or evaluate leaves better (a value head). All closed negative at
production scale. The full story and the measured structural cause are in
`POSTMORTEM-learning.md`; the short version is in §3 below.

**Phase D — the rollout sub-line, closed (059–062).** Having established that
*evaluation quality* (not move ranking) is the lever, we pushed on the rollout
itself:

| # | Idea | Result |
|---|---|---|
| 059 | Common random numbers / determinization (couple sibling draws) | **Neutral** — variance-reduction-by-coupling didn't move it |
| 060 | Smart discard (keep flush/pair draws instead of dumping 5 chaff) | **Small real win, +1–3.5pp, high-sim only** — unmerged, kept as justification |
| 061 | Learned rollout policy (model picks the playout move) | Helps at fixed sims (+6.3pp t800) but **fails the wall-clock gate** (~10× slower; the 055 tax on the policy) |
| 062 | Distill the teacher into a *fast hardcoded* rollout rule | **Closed negative** — the distilled "play more" rule *hurt* (−9.7pp @2000 sims); see §3 |

Phase D's conclusion: **no rollout-policy change is a strength lever at
production sims.** 060/061/062 all converge to the greedy baseline by ~20K sims.
The greedy rollout was a one-time win because it fixed a *broken* default (random
playout), not because rollout policy is a rich seam.

---

## 3. What we learned

### The structural finding (measured, not assumed)
This game is a **single-player, perfect-information, stochastic MDP**. The only
randomness is future draws, and the search already handles it honestly (fresh
draw trajectory per sim, no cheating determinization, no information sets — so
**ISMCTS / regret methods are not applicable**). From the strongest teacher data
(800K-sim, N=3,043 hard positions):

- **Outcome variance is dominated by the draw, not the move.** Among the *good*
  moves the value gap is **median 0.002 win-prob**; 83.5% of positions have their
  top-2 moves within 0.02. Big value gaps exist only between good moves and
  blunders — and blunders are already cheap to prune (`score_hand`, `would_win`).
- **The ranking target is intrinsically unlearnable past a ceiling.** When two
  moves are within 0.002 win-prob, which one a teacher visits more is decided by
  rollout draw-luck, not by any state feature. NDCG@5 plateaus at **0.65–0.74**
  and *did not move* when we 2.7×'d teacher strength (the 058 label-quality
  probe). The plateau is the information ceiling of the target.

### The five lessons that now guard every experiment
1. **Move-ranking learning is dead here** (033/056/058). Picking among near-tied
   good moves buys ≈0, and confident-wrong ranking erodes load-bearing breadth
   ("sharper = worse" recurred three independent times).
2. **Leaf-value learning doesn't beat rollouts** (047/055), at any accuracy×cost,
   even with tax-negative cheap nets running 4–18× more sims. Ranking isn't
   bottlenecked by leaf-estimate quality.
3. **Rollout-policy quality is a low-budget lever only** (060/061/062). It washes
   out by ~20K sims and is gone at the 200K production budget.
4. **Root-optimal ≠ rollout-optimal (the 062 lesson).** A rollout needs a policy
   that is a good *value estimator* (aggressive greedy fishing), not a good
   *player*. The teacher plays patiently because the *tree on top recovers*; a
   rollout has no tree. **Offline move-agreement metrics (NDCG, q-gaps) do not
   predict game strength** — only the wall-clock A/B does. This is *why* 061
   barely helped and 062 hurt despite looking great offline.
5. **A perfect-oracle lift does not imply a learnable lift** (the 057↔058 trap).
   A live-teacher prior adds +10.8pp at 200K, but a *learnable net* can't reach
   that fidelity. Demand §0c evidence (feature-determined signal at the decisions
   that matter) before any future "learn to pick moves" idea.

### Methodological discipline earned
- Gate anything that adds per-sim cost at **fixed wall-clock**, never fixed sims.
- **Always re-run the off-arm in the same batch** — a memorized baseline was
  wrong once (the old t800=0.88 vs the real 0.4250) and cost real confusion.
- Stream progress + running CIs from long binaries; make them killable-with-value.

---

## 4. What's exhausted vs. what's live

**Exhausted (do not revive without new evidence):**
- ❌ Learned root policy prior for strength (033/056/058).
- ❌ Learned leaf value as a rollout replacement (047/055).
- ❌ Rollout-policy improvement, learned or hand-tuned (060/061/062) — caps out
  as a low-budget-only effect.
- ❌ Variance-reduction by sibling-draw coupling as currently formulated (059).
- ❌ **Smaller/exacter tree — progressive widening (063) + dominance (R4).** 063
  is neutral on strength *and* wall-clock at 200K, and the move tail is not junk
  (random capping hurts at low sims). The child-scan is not the per-sim bottleneck;
  the rollout/draw is. This retires both R3 and R4.
- ⚠️ ISMCTS / determinization — solves a problem we don't have.

**Live — what's actually left:**
- **Throughput (R6):** close the multi-thread efficiency gap (~3.6× of 14 cores
  effective at t800; DashMap shard contention suspected). More sims is the one
  lever that doesn't wash out — **but the slope is shallow** (t800 10× sims =
  +1.7pp), so R6's ~2× ≈ +0.5pp. **Gated on F1.**
- **Ceiling characterization (F1/F2):** measure whether *any* lever (perf
  included) can still pay before building one.

---

## 5. Best next move

After five sub-lines, every "be cleverer about *which* move or *how* to score a
leaf" lever has died for the same §0 reason: at 200K the bottleneck is **sample
count against draw variance**, not cleverness. The only constructive lever left is
**more effective sims (R6 perf)** — but even that is marginal on the measured curve
(10× sims bought +1.7pp at t800; R6's realistic 2× ≈ +0.5pp, at the edge of noise).

**So the next move is to measure the ceiling, not chase a lever.** Two cheap,
decisive experiments (full spec in `ROADMAP.md` → *Frontier*):

1. **F1 — sim-budget sensitivity at t1200** (the only target with headroom, ~52%):
   run 20K/60K/200K/600K. Flat by 200K ⇒ more sims is futile ⇒ R6 not worth it.
   Still climbing ⇒ R6 has real headroom. One overnight run.
2. **F2 — dead-deal oracle:** re-run each *loss* at a huge budget; the fraction
   that flip is the entire remaining headroom across all levers. Diagnostics hint
   the bot "barely blunders," so expect it small.

**Disposition.** If F1 is flat and F2 is small, the honest conclusion is that the
bot is at the game's achievable ceiling: **close the strength program** and redirect
effort to the north-star tooling/perf for its own sake. Only build R6 if F1 shows
the sim curve is still climbing at the production budget.
