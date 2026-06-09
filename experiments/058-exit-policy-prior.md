# 058 — ExIt: a learned policy prior (DRAFT PLAN)

**Status**: **PLAN / not started.** Builds directly on 057 (learned policy-prior lift
GROWS with budget: +4.2→+6.4→+10.8pp over 20K/60K/200K, 200K p<0.01) and reuses the
056 root-prior plumbing already merged to master. Goal: replace 057's per-decision
800K *teacher search* with a *learned net* that reproduces the strong-search root
visit distribution, serve it as the root PUCT prior, and capture a meaningful
fraction of the +10.8pp ceiling at production-scale sims.

## North star (project direction)

The end goal is a **pure-Rust single binary** that runs unattended and builds
progressively stronger models — an in-process ExIt loop: `self-play(current model)
→ label → train/update in Rust → gate vs best → promote → repeat`, no Python, no
CSV hand-off. Today's recorder (Rust), serving tree-walk (Rust, mirrors
`value_model.rs`), MCTS/scoring/features (Rust) all slot into that. **The one gap is
training:** Phase 2 currently uses Python LightGBM. That is **validation-only /
throwaway** w.r.t. the north star — its job is to answer "does a learned prior beat
UCB1, and at what fidelity?" cheaply, and to set a **capacity ceiling** (best NDCG a
strong GBT extracts from this data) before we invest in a Rust trainer. The
**model-class / Rust-trainer decision (FM-linear via `cheap_model.rs` vs Rust GBT vs
MLP via candle/burn) is DEFERRED until ExIt is validated in general** (user, this
session). Once validated, port training into Rust and wrap the whole loop in one
binary.

## Why this is worth doing now (and why 033 isn't a reason not to)

057 proved the *target* is worth hitting and that the payoff is concentrated at high
sims (where production runs). The only open risk per [[057]] / memory is **target
learnability** — can a net reproduce the teacher's root visit distribution well
enough? 033 ("PUCT + distilled LightGBM") is the cautionary prior, but **every one
of its five documented failure modes is fixed by the architecture 056/057 built and
merged**, not by anything new we must invent:

| 033 failure mode (post-mortem §) | 058 design (already merged in master) |
|---|---|
| Prior applied at **every node** → inference 32×5000/move | **Root only** (`set_root_prior`, mcts.rs:915) → ~436 evals/move, once |
| **top-K=16 filter** cut the C(8,5)=56 winning plays (§1) | **No filter** — prior spans the full legal move set |
| **No FPU** → unvisited pinned to Q=0, sharp prior over-commits (§2, lesson 3) | **FPU=parent-Q** (mcts.rs:716–725), the documented fix |
| c≈1–4 mistuned for [0,1] reward (§4) | **c_puct≈8** — 057's measured optimum |
| **Tiny** model forced by per-node cost → top-1 24% (§1, lesson 1) | Root-only removes the cost ceiling → **use the best model we can** |
| Visit target corrupted by shortcuts at low sims (§3) | Teacher at **≥200K sims** (057 validated this exact root dist as a working prior); shortcut artifacts wash out at high budget |
| Gated at **5K sims** (low budget) | Gate at **high/production budget** — where 057 showed the lift lives |

033's own "what's salvageable / right next experiments" list literally prescribes
this plan: re-distill, root-only, add FPU, try a cheaper model first.

## Reusable infrastructure (what already exists)

- **Serving**: `set_root_prior` / `PriorMode::Teacher` / FPU=parent-Q — merged (056).
  A net is a drop-in replacement for the teacher pass in `policy-headroom.rs` /
  `teacher-oracle.rs`: fill the same `dist` map from net scores instead of a search.
- **Targets**: `top_moves(n)` → `(move, Q, visits)` per root move (both the visit
  target *and* per-move Q, in case visits-as-target needs the 033 §3 hedge).
- **Data scaffolding**: `dump-positions.rs` (055) already reservoir-samples few
  positions/game and splits by `game_id` — the Q2b decorrelation lesson
  (AlphaGo MSE 0.37→0.234, one position/game) is baked in. Adapt it to emit the
  root visit distribution instead of a value label.
- **Features**: `features.rs` (150 state features, sufficient-statistic, cheap
  bit/popcount). 033's 11 **action** features (is_play, action_score, would_win,
  action_k, kept_size_after, …) are the per-candidate half. Policy ranks moves, so —
  unlike the value head — including `action_score` is fine (no circularity).
- **Models**: `cheap_model.rs` (linear/FM, ~10–30× cheaper than GBT) + 033's
  LightGBM text-parser/tree-walk (171 ns tiny … 6.9 µs full). Root-only cost budget:
  436 moves × 7 µs ≈ 3 ms/decision ≪ a multi-second search → model capacity is free.

## Phased plan, with kill-gates (cheap → expensive, the codebase discipline)

### Phase 0 — Learnability gate: *how good must the net be?* (NO training)

The decisive de-risking step **before** building any pipeline. In `policy-headroom`,
degrade the prior source to controlled fidelity and find the break-even at 200K:

1. **Weaker-teacher-as-proxy**: feed a 200K weak search a prior from a teacher at
   {uniform, 40K, 80K, 200K, 800K} sims. Reads as "a net roughly as good as an
   N-sim search." (Reuses the existing `--teacher-sims` knob; uniform = the known
   structural-only floor ≈ 0 at 200K.)
2. **Top-1 corruption knob** (new, small): with prob `p` move the teacher's top-1
   mass off the true argmax, calibrated to hit a target top-1 accuracy. Maps the
   lift directly onto the offline metric 033 lesson 1 says dominates.

**Output**: the minimum (top-1 acc / NDCG@5 / KL-to-teacher) that still beats UCB1 at
200K. **GATE**: build the trainer only if that bar is at/below 033's *already
achieved* fidelity (full GBT: top-1 27%, NDCG@5 0.74). If even an 800K-perfect prior
needs >0.74 NDCG to clear break-even, the realized gain is marginal and we stop here
having spent ~1 hr, not a week. (Cost: ~same as one 057 high-budget point.)

### Phase 1 — Teacher data collection

Resurrect 033's `record-mcts-data` on the `dump-positions` scaffolding: play seeded
games, reservoir-sample few decisions/game, label each with the **root visit
distribution** (and per-move Q) from a **strong** search (≥200K sims; 057's prior
source). Targets ∈ {500, 800, 1200} for coverage. Split by `game_id`. Record the
full distribution (no top-K) so we never re-create 033's filter bias.
**Note** (033 §3): visit target is validated as-is by 057, but if Phase-2 offline
fidelity is poor, the hedge is to (a) regen with the instant-win shortcut disabled,
or (b) switch the target to per-move Q. Keep both columns.

### Phase 2 — Featurize + train

Features = state (subset of `features.rs`) + 033's action block, shared Python/Rust
(033 cross-validated this to 1e-6). Train to predict **log(1+visits)** per
(state, action) — the AlphaZero policy target, confirmed by RESEARCH-value-learning
as the *policy* (not value) head's correct objective and validated online by 057.
Start with **GBT (033's full size or larger** — cost ceiling is gone) and a
**linear/FM baseline** (cheap_model infra) to bound capacity need. **GATE**: hit the
Phase-0 fidelity bar offline before spending any online E1 budget — but treat offline
metrics as necessary-not-sufficient (033 lesson 1).

**Suit symmetry (S₄) — train via 24-permutation augmentation.** Suits are an *exact*
relabeling symmetry of value and policy (scoring depends on rank/hand-type/whether-flush,
never *which* suit — confirmed: `test_score_wheel_straight_flush_all_suits` scores all
four suits identically; no jokers/suit bonuses). `V(σ·s)=V(s)`, `π*(σ·s)=σ·π*(s)` for any
of the 24 suit permutations σ (applied to hand+deck jointly; deck=full−hand keeps them
consistent). We exploit this by **augmenting every recorded example into all 24
σ-permuted copies** at train time:
- Each pointwise (state, action) row → 24 rows, with the state features, action
  features, AND the visit-count target all mapped through σ (σ permutes *which* move is
  which, so move m's visits attach to σ(m)).
- **Features must be suit-*aware*** (per-named-suit histograms, suit ids on cards) for
  this to be meaningful — if features were suit-invariant the 24 copies would collapse to
  one identical row and augmentation would be a no-op. So we keep suit identity in the
  featurization and let the 24× expansion teach the symmetry.
- Effect: the model learns spade-flush ≡ heart-flush from data (≈4× effective coverage
  per pattern); generate the permutations in the offline featurizer (cheap, pure
  relabeling), not in the recorder.
- No canonicalization / dedup — we train on the full augmented set as-is.

(Search-side use of the same symmetry — exact move-class reduction at expansion, and
canonical-keyed eval caching — is a separate, non-learning lever; size it with a cheap
move-equivalence-class measurement before building. Out of scope for this plan.)

### Phase 3 — Serve root-only (drop-in, infra merged)

At each decision: evaluate the net over all legal moves → softmax(temp) → feed
`set_root_prior((c_puct≈8, dist))`. One batched eval/decision; FPU=parent-Q; no
filter. This is the *exact* 057 serving path with the net replacing the teacher
search — near-zero new MCTS code.

### Phase 4 — E1 gate at PRODUCTION budget (decisive)

Paired E1 (net-prior vs UCB1) at **200K AND time-based ~5 s** (production is
time-based — 056 productionization discipline: a 20K-only win is a benchmark
confound, not a real gain). Baseline = verified master ([[verified-master-baseline]]:
t1200=0.285 @ 5K; re-measure the OFF arm in-batch, never trust memorized rates).
**WIN** = significant E1 lift at high/time-based budget. Sweep c_puct/temp around
057's optimum.

### Phase 5 — ExIt iteration (stretch, only if Phase 4 wins)

True ExIt: relabel with the now-stronger searcher (net-prior search as the new
teacher), retrain, repeat. MVP is one-shot distillation; iterate only if round-1
clears Phase 4.

## Decision summary

Phase 0 is the cheap gate that converts the one named risk (learnability) into a
number before any pipeline work. If it passes, Phases 1–4 are mostly *assembly* of
existing parts (merged prior plumbing + 055 data scaffolding + 033 features/models),
not new research. Expected effort is dominated by the train/featurize loop, not MCTS
integration.

## Open knob (the one real fork)

**Model class for the first trained net**: GBT-full (033 infra, proven NDCG 0.74) vs
linear/FM (055 infra, cheapest, most interpretable) vs small MLP (new dep). Default
recommendation: run Phase 0 first, then train **both** GBT-full and linear/FM (cheap)
and pick by the Phase-0 fidelity bar — root-only cost makes the GBT affordable, so
capacity is chosen on accuracy, not speed.
