# 013 — lex-mcts (three rules)

**Status**: **inconclusive** — none of the three rules cleanly improve on
baseline under the user's stated priority order (`win > fewer hands >
fewer discards`). LexElim is harmless but inert at default `λ = 0`.
TLO and PF-LEX move secondaries but cost win rate at the easy target.

**Branch / worktree**: `worktree-013-lex-mcts` at
`.claude/worktrees/013-lex-mcts`.

**Baseline**: `d82623e` (post-assist) at `c = 0.5`, scalar UCB1.
The `scalar` cells in the tables below are this baseline.

**Research note**: `experiments/RESEARCH-lex-mcts.md` for the literature
review; this experiment implements three of the algorithms it surveys.

## Hypothesis

The previous round of work concluded that post-hoc lex re-ranking is
hacky (defect 1: UCB1 only explores moves competitive on win rate;
defect 2: simulated future-self uses the wrong policy). Three published
lex-MCTS / lex-bandit algorithms claim to fix this natively. We
implement and test all three at the same operating point as the rest
of the experiment harness (`c = 0.5`, sims = 5000) and measure whether
they actually move the user's stated secondaries (`hands_used_on_win`,
`discards_used_on_win`) without significantly hurting the primary
(win rate).

Predict: at least one rule shows a real reduction in
`hands_used_on_win` or `discards_used_on_win` at zero or near-zero
win-rate cost. Falsified if every rule either (a) shows no significant
secondary movement, or (b) trades win rate for secondaries in ways the
user's priority order disallows.

## Approach

Common foundation: change `NodeStats` to store a vector reward
`[win, hands_left, discards_left]` (last two normalized to `[0, 1]` by
root counts). Backprop accumulates per-component sums. `simulate`
returns `[f64; 3]`. The legacy scalar selection rule is preserved
behind `LexRule::Scalar` and verified bit-for-bit identical (114
existing tests pass unchanged; `--lex-rule scalar` baseline below).

Three new selection rules:

- **TLO-UCT** (Esterle, Gressenbuch, Knoll, IROS workshop 2020;
  arXiv:2009.14186). Per-component UCB1 with thresholded-lex comparison
  (eqn. 8): children are "tied at priority `i`" if both UCB values
  exceed `τ_i` or are equal; otherwise the larger UCB wins. Default
  `τ = [0.95, 0.5, 0.5]`.
- **PF-LEX** (Hüyük & Tekin, IEEE TSP 2021; arXiv:1907.11605). At each
  priority `i`, restrict the active set to children whose Wilson upper
  bound on objective `i` is at least the leader's Wilson lower bound.
  Final pick is UCB1 on the primary among survivors. Default
  `z = 1.96` (95% CI).
- **LexElim-In** (Xue, Wan, Lu, Zhang, AAAI 2026; arXiv:2511.05802).
  Per-priority elimination with `Λ_i(λ) = 2 + Σ_{j=1..i} 4·λ^j` times
  the widest Hoeffding half-width as slack. The paper's "pull `a_t`"
  step (widest-CI arm) is replaced by UCB1 within the active set —
  the literal rule produces catastrophic round-robin at MCTS internal
  nodes (29% E1 at `t = 500` in the first smoke test), since each
  "pull" is a full rollout. Default `λ = 0` (strict per-priority
  slack of `2c`), `δ = 0.05`.

Run the standard `play-many` E1 sweep at `targets ∈ {500, 1000, 1200}`,
`sims = 5000`, `c = 0.5`, on `scalar` and each of the three rules.
`play-many` is extended to report `hands_on_win` and `discards_on_win`
alongside the win rate so the secondary axes are visible.

Total: 12 cells × ~25 s ≈ 5 min at N=400, and 12 cells × ~75 s ≈ 15 min
at N=1200 confirmation.

## Results

### N=400 sweep (sims=5000)

| Rule    | Target | Win%   | Δpp vs scalar | hands_on_win | Δh    | discards_on_win | Δd    |
|---------|-------:|-------:|--------------:|-------------:|------:|---------------:|------:|
| scalar  |    500 | 97.75  | —             | 3.095        | —     | 1.496          | —     |
| scalar  |   1000 | 18.75  | —             | 2.840        | —     | 2.520          | —     |
| scalar  |   1200 |  8.25  | —             | 2.970        | —     | 2.727          | —     |
| tlo     |    500 | 95.75  | -2.00         | **2.825**    | -0.27 | 1.807          | +0.31 |
| tlo     |   1000 | 17.75  | -1.00         | 2.817        | -0.02 | 2.704          | +0.18 |
| tlo     |   1200 | 11.50  | **+3.25**     | **2.739**    | -0.23 | 2.630          | -0.10 |
| pflex   |    500 | 95.50  | -2.25         | 3.217        | +0.12 | **1.194**      | -0.30 |
| pflex   |   1000 | 16.25  | -2.50         | 2.769        | -0.07 | 2.431          | -0.09 |
| pflex   |   1200 |  7.75  | -0.50         | 2.774        | -0.20 | **2.290**      | -0.44 |
| lexelim |    500 | 97.00  | -0.75         | 3.054        | -0.04 | 1.443          | -0.05 |
| lexelim |   1000 | 18.50  | -0.25         | 2.865        | +0.03 | 2.689          | +0.17 |
| lexelim |   1200 | 10.75  | +2.50         | 2.930        | -0.04 | 2.488          | -0.24 |

### N=1200 confirmation (sims=5000)

| Rule    | Target | Win%   | Δpp vs scalar | p (z-test) | hands_on_win | Δh        | discards_on_win | Δd        |
|---------|-------:|-------:|--------------:|-----------:|-------------:|----------:|----------------:|----------:|
| scalar  |    500 | 97.67  | —             | —          | 3.128        | —         | 1.503           | —         |
| scalar  |   1000 | 16.83  | —             | —          | 2.950        | —         | 2.574           | —         |
| scalar  |   1200 |  9.25  | —             | —          | 3.000        | —         | 2.622           | —         |
| tlo     |    500 | 96.42  | **-1.25**     | **0.070**  | **2.845**    | **-0.283**| 1.863           | +0.360    |
| tlo     |   1000 | 16.83  |  0.00         | 1.00       | 2.936        | -0.014    | 2.649           | +0.075    |
| tlo     |   1200 | 11.50  | **+2.25**     | **0.071**  | 2.928        | -0.072    | 2.580           | -0.042    |
| pflex   |    500 | 95.00  | **-2.67**     | **<0.001** ✗ | 3.247      | +0.119    | **1.170**       | **-0.333**|
| pflex   |   1000 | 15.25  | -1.58         | 0.27       | 2.902        | -0.048    | 2.486           | -0.088    |
| pflex   |   1200 |  7.17  | -2.08         | **0.063**  | **2.756**    | -0.244    | **2.384**       | **-0.238**|
| lexelim |    500 | 97.00  | -0.67         | 0.31       | 3.108        | -0.020    | 1.498           | -0.005    |
| lexelim |   1000 | 17.50  | +0.67         | 0.66       | 2.919        | -0.031    | 2.671           | +0.097    |
| lexelim |   1200 | 10.00  | +0.75         | 0.49       | 2.950        | -0.050    | 2.517           | -0.105    |

### Per-rule verdict

- **TLO-UCT**. The most aggressive secondary mover: a real `-0.28 hands`
  reduction at `t=500` (highly significant given the n=1157 wins as
  sample, p ≪ 0.001). Pairs with a borderline `-1.25pp` win-rate hit
  at `t=500` (p = 0.07) and a borderline `+2.25pp` improvement at
  `t=1200` (p = 0.07) — both fail to cross conventional significance
  at N=1200. *Verdict:* **drop at default params.** The
  hands-savings is real but the user's priority order forbids any
  primary loss, even a borderline one. Possible follow-up:
  τ-tightening sweep (`τ_win` = 0.99) to see if a less aggressive
  tie-relaxation preserves wins.
- **PF-LEX**. Clearly trades win rate for discards. The `-2.67pp` win-rate
  hit at `t=500` is statistically significant (p < 0.001). Discards
  drop by 0.30–0.33 across targets — real, but the trade direction is
  exactly the wrong one for the stated priority order. *Verdict:*
  **drop.**
- **LexElim-In**. Win rate unchanged across targets (`+0.67`, `+0.75`,
  `-0.67pp`; all p > 0.30). Secondaries also essentially unchanged
  (`Δh` and `Δd` all under 0.11 in magnitude). The strict slack
  (`λ = 0`) is too tight — the active set after filtering rarely
  differs from the win-rate UCB1 pick, so the lex preferences aren't
  actually being expressed. *Verdict:* **inconclusive at default
  params.** Worth a `λ ∈ {0.5, 1.0, 2.0}` sweep to see if relaxing
  the secondary slack produces non-trivial movement.

### Summary

| Rule    | Saves resources?  | Costs win rate?              | Net under user priorities |
|---------|-------------------|------------------------------|----------------------------|
| TLO     | Yes (hands, ~9%)  | Yes (-1.25pp t=500, p=0.07)  | Wrong-direction trade      |
| PF-LEX  | Yes (discards)    | Yes (-2.67pp t=500, p<0.001) | Clear violation            |
| LexElim | Marginal          | No (all p > 0.30)            | Safe but inert             |

## Verdict

**Inconclusive across all three rules.** None cleanly satisfies the
priority order at default params:

1. TLO and PF-LEX both express the lex preference effectively — they
   demonstrably move secondaries — but at default τ / z values they
   reach into the win-rate budget far enough to violate priority 1.
2. LexElim is the safest of the three (no win-rate damage) but at
   `λ = 0` it's also indistinguishable from scalar on the secondaries.

The infrastructure (vector reward, four selection rules, extended
`play-many` reporting) is sound. The disappointment is at the
hyperparameter-default level: each rule's natural tunables (τ for TLO,
z for PF-LEX, λ for LexElim) need a calibration sweep that this
experiment didn't run.

### What was learned

- **The Hoeffding bound is wildly conservative at MCTS visit counts.**
  For typical `n ≈ 50–200` per child, `c(a) ≈ 1.5–2.5`, larger than
  any reward bound. LexElim's elimination filter therefore retains
  essentially all candidates, which is why the rule reduces to
  win-rate UCB1 in practice at `λ = 0`. A meaningful LexElim
  experiment needs `λ ≫ 0` so the per-priority slack actually
  differs across levels.
- **The literal "pull widest-CI arm" rule from Xue et al. is wrong
  for MCTS.** First smoke test got 29% E1 at `t=500` (vs 97% scalar).
  In bandits each "pull" is cheap and `a_t` provides best-arm
  identification info; in MCTS each pull is a full rollout, so
  round-robin at every internal node wastes the sims budget. The
  replacement (UCB1 within active set) is a pragmatic adaptation —
  not theoretically justified by Xue's regret bounds — but consistent
  with how MCTS uses UCB1 as its exploration mechanism.
- **The lex preference does move secondaries** when expressed via TLO
  or PF-LEX, just at the wrong default magnitudes. This refutes the
  pessimistic conclusion that "post-hoc display is the only thing
  that can work" — the in-tree mechanism does have signal, it's just
  uncalibrated. The next experiment in this line should sweep τ for
  TLO and λ for LexElim.
- **`HopelessConfig` interactions are clean.** All three lex rules
  see only non-hopeless candidates; the primary-objective Wilson
  prune kicks in before lex tie-breaking. No special-casing needed.

### Follow-up experiments worth running

- **τ-sweep for TLO.** `τ_win ∈ {0.95, 0.97, 0.99}` × secondary τ to
  find the threshold where hands-savings persists with no win-rate
  regression.
- **λ-sweep for LexElim.** `λ ∈ {0.0, 0.5, 1.0, 2.0}` to find the
  slack escalation that actually produces secondary movement
  without breaking the primary.
- **Vector-reward profiling.** S2 spot-check to measure the
  per-call cost overhead of the vector backprop. None of the runs
  above were perf-suspect (E1 wall-clock was within `N×t_per_game`
  noise) but a clean number for `bench-step` would let us baseline
  whether to gate the aux tracking behind a runtime flag.

The default master continues to use `LexRule::Scalar` (bit-for-bit
identical to pre-013 behavior). The infrastructure stays in the
worktree only — none of these is ready to adopt to master.

## Raw results

- N=400 sweep: `experiments/results/013-e1-n400.txt`
- N=1200 confirmation: `experiments/results/013-e1-n1200.txt`
