# Postmortem — the learning line (033, 047–058)

**Status**: **CLOSED (2026-06-09).** Across ~five years of experiment-numbers
(033, 046, 050, 051, 055, 056, 057, 058) we repeatedly tried to make the
Balatro MCTS bot stronger with a *learned component* that guides **move
selection** — a learned policy prior (033, 056, 058/ExIt) or a learned leaf
value (047, 055). **Every one came up empty at production scale.** This file
records the whole arc and, more importantly, the **structural reason** it was
always going to, so we don't spend a fourth multi-week effort re-discovering it.

The one-sentence lesson:

> **In this game the outcome is dominated by which cards you draw, not by which
> of the good moves you pick — so learning to rank moves better buys ~nothing,
> while improving how the search *evaluates a drawn future* (rollout quality,
> variance reduction) is the lever that actually moves win rate.**

Everything below is evidence for that sentence.

---

## 0. The structural finding (the *why*, measured)

Two facts, one from the code and one from the strongest teacher data we ever
collected (the 058 800K-sim dump, 3,043 hardest-middle positions with
instant-wins/losses filtered out).

### 0a. What kind of problem this is (code, not speculation)

The engine is a **single-player, perfect-information, stochastic MDP** — *not*
a deterministic adversarial game and *not* an imperfect-information game:

- State = `{target_score, score, hands_left, discards_left, hand, deck}`
  (`src/game.rs`). No opponent, no hidden adversarial state, **no information
  sets**.
- The only randomness is **future card draws**. The search handles it
  correctly: each simulation samples a fresh draw trajectory
  (`sim_rng = WyRand::new(rng.rand())` per sim in `src/mcts.rs`, threaded through
  `apply_move`). It never peeks at future draws (no cheating determinization)
  and never commits to one global determinization.
- Reward is **binary terminal**: `terminal_reward()` returns `1.0` if
  `score >= target_score` else `0.0` (`src/game.rs`).
- Effective branching is **~436 legal moves** (218 plays + 218 discards from an
  8-card hand) **× the draw fan-out** — each (state, move) lands in many
  possible successor states depending on what is drawn.

**Consequence for technique selection:** ISMCTS / regret-minimization /
determinization-repair are aimed at *hidden adversarial information*. We have
none. They are not the lever here, and we verified that from the code rather
than guessing.

### 0b. The decisions barely matter (teacher data, N=3,043)

| measurement | value | meaning |
|---|---|---|
| **Q gap, best move vs 2nd-best** | **median 0.002** | the top two moves give ~identical win prob |
| top-2 moves within 0.02 win-prob | **83.5%** of positions | 5 of 6 decisions are nearly a no-op |
| Q spread, best vs **worst** | 0.48 | blunders exist and are large… |
| cheap `action_score` heuristic picks teacher's top move | 44% | …but a trivial rule already avoids most of them |
| `argmax(Q) == argmax(visits)` | 99.7% | the teacher is self-consistent — target is *not* noise |
| positions ~flat (norm. visit entropy > 0.8) | 11% | |
| effective branching | ~436 moves | huge move fan-out |

Read together: **outcome variance is overwhelmingly exogenous (the draw), and
among the *good* moves the value landscape is flat (Δ ≈ 0.002 win-prob).** Large
value differences exist only between good moves and blunders — and blunders are
cheap to prune (`would_win`, `score_hand`). The bot "barely blunders"
(`DIAGNOSTICS.md`) precisely because the easy part is easy.

### 0c. Why this caps *learnability* itself

When two moves are within 0.002 win-prob, **which one the teacher visits more is
decided by draw-luck in the rollouts, not by any state feature.** That slice of
the visit distribution is *intrinsically unlearnable* — there is no feature
signal to fit. So no amount of sharper labels or more positions lifts ranking
quality past the small fraction of positions with a *real, feature-determined*
gap (~16% have gap > 0.02). This is exactly what we observed: NDCG@5 plateaued at
**0.65** and **would not move** when we 2.7×'d the teacher strength
(300K→800K labels held NDCG at 0.66 at fixed position count — the 058
label-quality probe). The plateau is the **information ceiling of the target**,
not a weak net or thin data.

---

## 1. Chronology

| # | What we tried | Mechanism it bet on | Verdict | Lesson it added |
|---|---|---|---|---|
| **033** | PUCT + distilled LightGBM policy prior (75K states, NDCG 0.74) | better **move ranking** | **Dropped** — every PUCT config −5..−10pp vs UCB1 | a "good" prior (NDCG 0.74) still loses; sharper = worse |
| **046** | *worse* (uniform random) rollout | (control) leaf **eval quality** | **Dropped** — −12pp t1200 | eval quality is load-bearing (negative direction) |
| **050** | lower-variance leaf (avg c exact draws) | leaf **variance** | **Dropped** — no gain, monotone worse with c | pure variance reduction at the leaf, done this way, doesn't help |
| **051** | power-mean (max-biased) backup | leaf **bias** | **Dropped** — −14.75pp t1200 | the mean (expectation) is the right chance-node operator |
| **052/053** | **greedy rollout** ("play your best hand", discard-aware) | leaf **eval quality** | **ADOPTED** — **+21pp (052) / +33pp (053) t800**, t1200 flat | ✅ improving how a drawn future is *evaluated* is a dominant lever |
| **055** | learned **value head** as leaf evaluator | replace rollout w/ learned **value** | **Closed negative** — fails Gate-3 at fixed wall-clock for any (AUC×τ), even tax-negative cheap nets | move ranking is not bottlenecked by leaf-estimate quality |
| **056** | PUCT policy prior, teacher-visit oracle | **move selection** (structural + learned) | **Merged, opt-in only** — +9.8pp t1200 BUT split into structural (+5.4pp, low-budget-only, gone by 60K) + learned ceiling (+4.4pp) | the structural selection win evaporates at production budget |
| **057** | ExIt headroom vs budget | learned **move prior** at high sims | **Closed** — learned-prior *ceiling* grows with budget (+4.2@20K→+10.8@200K, p<0.01) | motivated building ExIt: a *perfect* prior pays off most at scale |
| **058** | **ExIt** — train the net, serve it, gate it | learned **move prior**, achievable fidelity | **Closed negative** — real net (NDCG 0.65) ≤0 at every budget/temp; 800K labels don't lift NDCG | the 057 ceiling is **unreachable** by a learnable net (see §0c) |

---

## 2. The 057↔058 reconciliation (the trap to not fall into again)

057 was *correct* and *encouraging*: a **perfect** prior (a live 800K-sim teacher
search used as the root prior) adds **+10.8pp at 200K sims (p<0.01)**, and that
lift **grows** with budget while the no-learning structural win dies. On that
basis we built ExIt. 058 then showed the ceiling is unreachable. Both are true:

- The +10.8pp is a **ceiling**, realized by a *live search*, not a net. It comes
  from (a) avoiding the ~436-wide forced sweep over mostly-junk moves and (b)
  search-allocation on the *few* positions that have a real value gap.
- A **learnable net** tops out around NDCG 0.65–0.74 because the rest of the
  teacher's concentration is on decision-irrelevant 0.002 ties (§0c). At that
  fidelity the realized lift is **≤0**: where the net is right it ranks near-ties
  (≈0 value), and where it is confidently wrong it prunes a good move and **erodes
  the load-bearing breadth** (this is why *sharper = worse*, 033's failure mode,
  recurred in 058 despite a fixed serving path).

**The trap:** a perfect-information *oracle* lift (live teacher search) does not
imply a *learnable* lift. Before the next "learn to pick better moves" idea,
demand evidence that the **target carries feature-determined signal at the
decisions that matter** — §0c is the cheap test, and here it is negative.

---

## 3. What learning *can* still do here (not zero — just not move-ranking)

The structural finding does **not** ban learning; it redirects it. The proven
lever (052/053) is **evaluation quality**, and learning aimed there is *not*
covered by the §0 headwind:

- **Learned rollout policy** — guide the playout (which 052/053 hand-crafted),
  improving the *evaluation of a drawn future*. Same mechanism as the win we
  already have; gated at fixed wall-clock because the rollout runs to terminal
  many times.
- **Learned control variate / baseline** for variance reduction — repurpose a
  value net (055's infra) as a *baseline* subtracted inside the estimator, **not**
  as the estimator. 055's "leaf quality doesn't help" verdict is about
  *replacing* the rollout; a control variate is a different role and attacks the
  *actual* bottleneck (draw variance).
- **Explainability, not strength** — the broad/calibrated value model and
  `cheap_model.rs` infra from 055 stay alive for interpretability.

What learning should **not** do again here: a root **policy prior** for strength
(033/056/058) or a leaf **value replacement** for strength (047/055). Three
independent attempts, one structural cause.

---

## 4. Salvage — reusable infra that outlived the negative results

- `src/policy_features.rs`, `src/policy_model.rs` — pure-Rust featurizer +
  LightGBM tree-walk, **parity < 1e-4** vs lightgbm. Reusable for *any* served
  GBT (rollout policy, control variate).
- `src/bin/record-policy.rs` — seeded self-play → reservoir-sampled positions →
  teacher-labeled legal moves. The data-collection harness is mechanism-agnostic.
- `src/bin/policy-eval.rs`, `policy-headroom.rs`, `prior-fidelity.rs` — paired
  A/B, headroom-vs-budget, and offline-fidelity tooling.
- `experiments/scripts/058_train_policy.py` — featurize + **provably-correct 24×
  suit augmentation** (S4 relabeling; only per-suit histograms permute) + NDCG@5
  eval. The augmentation is correct and reusable.
- The PUCT serving path (`set_prior`/`set_root_prior`/`set_uniform_root`) is
  merged and gated; default UCB1 is byte-identical to master.

## 5. Pointers

- Per-experiment detail: `033-puct-distilled-policy.md`, `055-value-head.md`,
  `056-policy-prior.md`, `057-policy-headroom-vs-budget.md`,
  `058-exit-r1-results.md`, `058-phase0-learnability-gate.md`.
- The lever that *works*: `052-greedy-rollout.md`, `053-discard-aware-greedy.md`,
  `DIAGNOSTICS.md`.
- Forward plan that respects this lesson: `ROADMAP.md`.
