# 058 — ExIt round 1: end-to-end pipeline + E1 (validated negative at round-1 fidelity)

**Status**: **round-1 CLOSED negative; full fidelity push IN PROGRESS.** The complete
ExIt loop is built and serving-faithful (Rust recorder → Python LightGBM train → Rust
tree-walk serve, parity < 1e-4). The first learned policy prior (NDCG@5 0.65) **does not
beat UCB1 at any budget or temperature** — at production budget it is neutral, at low
budget it *destroys* the structural win a uniform prior would inherit. This is a
**model-fidelity** result (not a plumbing bug — parity proven), and it confirms the
[Phase-0 gate](058-phase0-learnability-gate.md): lift needs high fidelity. Now testing
whether a *learnable* net can reach that fidelity ([north star](058-exit-policy-prior.md)).

## Pipeline (all built this round)

- **Phase 1 record** — `src/bin/record-policy.rs`: seeded self-play (gen search) →
  reservoir-sample positions → strong-teacher search labels every legal move with
  visits+Q. Raw masks emitted (suit permutation deferred to featurizer). Rust-emitted
  scoring features (action_score/would_win/hand_type). **Fixed a real bug**: `best_move`
  returns early on instant-win/definitive-loss shortcuts WITHOUT repopulating
  `last_root_stats`, so a reused MCTS served a stale tree (033 §3 corruption) — now
  *shortcut/single-move positions are filtered out of sampling* (they're handled by the
  same shortcut at serve, so OOD for the prior) + fresh MCTS per position.
- **Phase 2 train** — `experiments/scripts/058_train_policy.py`: featurize (state +
  action, suit-AWARE) + **provably-correct 24× suit augmentation** (only the per-suit
  histograms permute; unit-checked) + LightGBM regression on log(1+visits), by-game
  holdout, NDCG@5/top-1 eval.
- **Phase 3 serve** — `src/policy_features.rs` (mirrors the Python featurizer),
  `src/policy_model.rs` (LightGBM tree-walk, raw ≈ log(1+visits), `root_prior()` =
  softmax → `set_root_prior` weights), `058_export_policy.py`. **Parity test passes**
  (Rust featurizer+tree-walk vs lightgbm, max raw err < 1e-4 over 300 rows).
- **Phase 4 E1** — `src/bin/policy-eval.rs`: paired model-prior vs UCB1, McNemar.

## Round-1 data + model

Teacher dump `data/058/teacher_r1.csv`: 3000 games, **5,939 positions**, 2.55M rows,
broad target 400–1200, gen=50K, **teacher=300K**. Model `policy_r1` (LightGBM, 600
trees × 255 leaves, 24× aug on 1.0M base rows, hand_type numeric for serving):

| metric | model | action_score baseline | 033 ref |
|---|---|---|---|
| NDCG@5 | **0.648** | 0.509 | 0.74 |
| top-1 | **0.438** | 0.436 | 0.27 |

Learning adds real ranking signal over the score heuristic (+0.14 NDCG), and top-1
(0.44) is far better than 033's 0.27. But still below 033's NDCG, and **far** below the
near-perfect fidelity Phase-0 showed is needed.

## E1 — the learned prior never beats UCB1 (t1200, paired)

| weak budget | prior_temp | lift (B−A) | McNemar |
|---|---|---|---|
| 20K | 2 | +0.7pp | χ²≈0 — *vs uniform's +5–6pp ⇒ model −5.6pp* |
| 60K | 2 | **−7.3pp** | χ²=1.89 |
| 200K | 2 | **+0.0pp** (N=200) | b10=26 b01=26, χ²=0 |
| 200K | 1 (softer) | −2.0pp | χ²≈0 |
| 200K | 4 (sharper) | **−9.0pp** | χ²=1.56 |

**Read.** (1) *Sharper = worse* (temp 4→2→1: −9→0→−2pp): the model is confidently wrong
often enough that committing sims to its picks wastes them — 033 failure mode #2,
recurring **despite** the fixed serving path. (2) At 20K the model *underperforms a
uniform prior by ~5.6pp* — it doesn't just fail to add info, it erodes the load-bearing
breadth. (3) Neutral at 200K. No budget/temp wins.

## Why this matters / where it sits

- **Not plumbing.** Parity < 1e-4 ⇒ a genuine model-fidelity result.
- **Consistent with Phase-0** (lift steep near perfect, ≤0 below) and **057** (the
  +10.8pp was a *ceiling* — a live 800K teacher search; a real net captures a fraction,
  here ≤0).
- **Third high-budget learning avenue to come up empty:** value leaf (055 dead),
  no-learning PUCT (056 dead by 60K), learned prior at achievable fidelity (this).

## Decision → full fidelity push (in progress)

User chose to test the crux directly: can a *learnable* net reach the fidelity where
info turns positive? Recording `teacher_r2.csv` — **15K games, teacher=800K** (near-
perfect labels vs round-1's 300K), broad target, ~28–30K positions (~5× round-1, toward
033's 75K). ~16 h at 0.26 games/s; killable-with-value, train on partials. Plan: isolate
**label quality** (train at ~6K positions = round-1 count but 800K labels) vs **position
count** (train as positions grow); retrain (uncap rows, tune) → re-run E1 at 200K. If a
high-fidelity net still nets ≤0, ExIt joins 055 as a validated negative.
