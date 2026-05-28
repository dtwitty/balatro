# Lexicographic preferences in MCTS — literature review

The Balatro assistant's preference order is lexicographic:

1. Maximize win probability
2. Within ε of the best win probability, minimize hands used
3. Within ε of that, minimize discards used

This document captures the literature search done before committing to an
implementation, the failed-shaping reasoning, and the published direction
worth adopting. Sources are listed at the bottom; in-text references use
`[Author Year]`.

## Two candidates considered up front

**Post-hoc lex re-rank.** Keep MCTS reward 0/1. Track auxiliary
`mean_hands_used_on_win`, `mean_discards_used_on_win` per move during
backprop. At display time, sort root candidates lexicographically with
free-hyperparameter tolerance bands `ε_win`, `ε_hands`, `ε_discards`.
*Hacky in two specific ways:* (a) UCB1 at non-root nodes still optimizes
pure win rate, so the simulated future-self policy is not lex — the
recorded means assume win-rate-greedy play, biasing them; (b) candidate
moves with slightly lower win rate but much better resource use never
get enough visits to surface, even when the lex order would pick them.

**Scalarized reward shaping.** Replace `terminal_reward()` with
`R = 1[win] · (1 + ε_h · hands_left + ε_d · discards_left)`. Pitch:
infinitesimal weights ⇒ lex-optimal policy; MCTS now natively
lex-optimizes at every node. This was the proposal initially favored
in conversation as "less hacky."

The literature endorses *neither* in its naive form.

## What the literature actually says about scalar-reward lex

The reward-shaping pitch hinges on a claim that there exists an
infinitesimal ε that recovers the lex-optimal policy through scalarized
reward. **That claim is folklore, not theorem.**

- `[Roijers 2013]` (the JAIR survey) frames multi-objective MDPs in
  terms of utility functions (linear, monotonically increasing,
  lexicographic) but does *not* prove a general infinitesimal-weights
  result for lex preferences. The survey's main results concern
  scalarized expected return (SER) vs expected scalarized return (ESR);
  lex preferences are catalogued but not solved by scalarization.
- `[Hayes 2022]`, the practical-guide follow-up, treats lex-MDPs as a
  distinct sub-class (§7.1, citing `[Wray 2015]`) handled by
  value-iteration methods with per-objective slack — not by
  scalarization.
- `[Tercan 2024]` is direct counter-evidence. From its abstract: prior
  lex-via-scalarization / Thresholded-Lex-Q approaches "were all noted
  to be heuristics without theoretical guarantees as the Bellman
  equation is not applicable to them." The lex-max over Q-vectors is
  not a contraction, so the recursive decomposition Bellman backups
  rely on breaks. MCTS backups (a Monte Carlo approximation to that
  same Bellman operator) inherit the same problem.

Three concrete failure modes for `R = 1[win] · (1 + ε_h · h + ε_d · d)`:

1. **Not potential-based shaping.** `[Ng 1999]` proved that shaping
   transforms `R → R + F(s,a,s')` preserve the optimal policy set
   *if and only if* `F = γΦ(s') − Φ(s)` for some potential `Φ`. The
   proposal here doesn't decompose that way: it bakes secondary
   objectives into the terminal reward directly. Policy invariance is
   not guaranteed in general.
2. **ε is unpickable online.** "Small enough" depends on the minimum
   primary-value gap between policies that differ on win/loss across
   the state space. MCTS doesn't know this gap. Pick ε too large and
   you flip primary preferences; too small and the secondary signal is
   below MCTS estimator noise (`c·√(ln N / n)`).
3. **Silently rescales UCB exploration.** The exploration bonus
   `c·√(ln N / n)` is calibrated to the reward scale. Bumping max
   return from 1 to `(1 + ε_h · h_max + ε_d · d_max)` changes the
   effective `c` without anyone noticing.

The 012 dropped-experiment (γ-discount) is a related cautionary tale
for our codebase: any uniform reward modification at fixed sims tends
to regress E1 win rate at easy targets. Whether scalar-shaping for lex
would tip the same way is unknown, but the lit gives no reason to
expect it to win.

## The published direction

Three independent papers — `[Wray 2015]`, `[Skalse 2022]`, `[Tercan
2024]` — converge on the same mechanism, called **slack-lex** or
**thresholded-lex-Q**:

> At action selection, iteratively (from highest- to lowest-priority
> objective i) restrict the candidate set to
>
>     A_i = { a ∈ A_{i-1} : Q_i(s, a) ≥ max_{a' ∈ A_{i-1}} Q_i(s, a') − τ_i }
>
> Among the survivors, pick by the lowest-priority objective with τ
> tolerance.

`[Wray 2015]` introduces the per-objective slack δ_i for tabular
lex-MDPs. `[Skalse 2022]` extends to value-based and policy-gradient
RL with convergence guarantees to lex-optimal policies. `[Tercan 2024]`
sharpens the Bellman critique of prior work and proposes
Lexicographic Projection Optimization (LPO) for policy gradient. None
of these are MCTS papers — **a genuine "lex-MCTS" or "lex-UCB"
algorithm does not appear in DBLP**. That's a real gap, not a search
miss.

The slack-lex translation to MCTS is straightforward at the root:
among root children whose **Wilson upper bound for win rate is within
the Wilson lower bound of the best child**, pick the one minimizing
`mean_hands_used_on_win`, tie-break by `mean_discards_used_on_win`.
The clever bit:

- **τ = Wilson CI overlap, not a free hyperparameter.** The slack
  auto-tightens as sims accumulate — more sims → tighter Wilson
  bounds → smaller slack → less lex tie-breaking, more precise
  win-rate optimization. Equivalent in the limit to Wray/Skalse's
  slack policy with δ → 0 as estimator variance → 0.
- **Wilson bounds are already in the codebase.** `HopelessConfig`
  uses them for branch pruning. No new statistics needed beyond the
  aux tracking (`win_count`, `sum_hands_used_on_win`,
  `sum_discards_used_on_win`) we prototyped and reverted.
- **Single CLI knob.** `--lex-confidence 0.95` (matching the
  hopeless-pruning convention) replaces `--eps-win`, `--eps-hands`,
  `--eps-discards`.

This is recognizably an MCTS instantiation of the published slack-Q
policy and not a novel algorithm — which is the right level of
ambition.

## Multi-objective MCTS landscape (alternative directions)

For completeness, the per-node multi-objective MCTS literature in
case slack-at-root proves insufficient:

- **`[Wang 2012]`, `[Wang 2013]`** — MOMCTS / hypervolume-MCTS.
  Single tree, vector-valued returns, Pareto-archive reward. Founded
  the area.
- **`[Painter 2020]`** — Convex Hull MCTS (CHMCTS). Per-node convex
  coverage set + Contextual-Zooming action selection over weight
  vectors. Strongest theoretical MO-MCTS to date. Recovers the Pareto
  front; no native lex mode.
- **`[Hayes 2021]`** — Distributional MCTS. Maintains a posterior over
  utility-of-return distributions per node. Designed for risk-aware
  and nonlinear-utility RL.
- **`[Lee 2018]`** — CC-POMCP. Extends POMCP with LP-induced dual
  variables to enforce a single cost constraint. Cost-constrained,
  not lex.
- **`[Kurecka 2025]`** — Threshold UCT. Per-node Pareto curves of
  cost-utility trade-offs during MCTS. Single-cost constraint, not
  native lex, but the closest precedent for "lex inside the tree."
  Big engineering lift.

If the slack-at-root approach proves insufficient at the assistant
level (i.e., E1 doesn't improve on user-preferred dimensions because
non-root behavior is still wrong), Threshold UCT is where to look
next.

## Recommendation summary

For Balatro at ~5M sims/call with binary primary + small continuous
secondaries:

1. **Drop the scalar-shaping `R = 1[win] · (1 + ε · h + ε · d)`
   proposal.** No theoretical guarantee, ε is unpickable online, and
   it silently rescales UCB exploration.
2. **Adopt slack-lex at the root**, framed honestly as a sample-based
   MCTS approximation to the `[Wray 2015]` / `[Skalse 2022]` slack-Q
   policy. Slack = Wilson CI overlap (no free ε).
3. **Track the auxiliary statistics** in MCTS during backprop —
   `win_count`, `sum_hands_used_on_win`, `sum_discards_used_on_win` —
   regardless of approach. These are required for any lex variant.
4. **Defer non-root lex** to a later experiment (Threshold-UCT-shaped)
   if root-only slack-lex proves insufficient.

The Family-2 prototype we reverted was close to (2) in shape; what
changed is the slack mechanism (Wilson radius, not free ε) and the
framing (published precedent, not heuristic).

## Caveats flagged by the researcher

- Roijers's 2016 thesis PDF couldn't be retrieved for chapter-level
  verification. The JAIR 2013 paper is well-confirmed; the thesis-level
  claims are inferred from indexer metadata.
- A "lexicographic bandits" paper (Tekin/Turgay UAI 2017) sometimes
  cited in passing could not be verified via DBLP. Treat as
  unconfirmed.
- No published benchmark covers "binary primary + small continuous
  secondary at 5M sims" specifically. Any choice we make at this
  exact operating point is engineering extrapolation, not
  literature-backed.

## References

- `[Hayes 2021]` Hayes, Reymond, Roijers, Howley, Mannion. *Distributional
  Monte Carlo Tree Search for Risk-Aware and Multi-Objective
  Reinforcement Learning*. AAMAS 2021. arXiv:2102.00966.
- `[Hayes 2022]` Hayes, Rădulescu, Bargiacchi, … Roijers. *A Practical
  Guide to Multi-Objective Reinforcement Learning and Planning*.
  Autonomous Agents and Multi-Agent Systems, vol. 36 art. 26, 2022.
  arXiv:2103.09568.
- `[Kurecka 2025]` Kurecka, Nevyhostený, Novotný, Uncovský.
  *Threshold UCT: Cost-Constrained Monte-Carlo Tree Search with Pareto
  Curves*. AAAI 2025. arXiv:2412.13962.
- `[Lee 2018]` Lee, Kim, Poupart, Kim. *Monte-Carlo Tree Search for
  Constrained POMDPs*. NeurIPS 2018.
- `[Ng 1999]` Ng, Harada, Russell. *Policy invariance under reward
  transformations: Theory and application to reward shaping*. ICML 1999.
- `[Painter 2020]` Painter, Lacerda, Hawes. *Convex Hull Monte-Carlo
  Tree-Search*. ICAPS 2020. arXiv:2003.04445.
- `[Roijers 2013]` Roijers, Vamplew, Whiteson, Dazeley. *A Survey of
  Multi-Objective Sequential Decision-Making*. JAIR vol. 48, 2013.
- `[Skalse 2022]` Skalse, Hammond, Griffin, Abate. *Lexicographic
  Multi-Objective Reinforcement Learning*. IJCAI 2022, pp. 3430–3436.
  arXiv:2212.13769.
- `[Tercan 2024]` Tercan, Prabhu. *Thresholded Lexicographic Ordered
  Multiobjective Reinforcement Learning*. ECAI 2024. arXiv:2408.13493.
- `[Wang 2012]` Wang, Sebag. *Multi-objective Monte-Carlo Tree Search*.
  ACML 2012.
- `[Wang 2013]` Wang, Sebag. *Hypervolume indicator and dominance reward
  based multi-objective Monte-Carlo tree search*. Machine Learning
  vol. 92, 2013.
- `[Wray 2015]` Wray, Zilberstein, Mouaddib. *Multi-Objective MDPs with
  Conditional Lexicographic Reward Preferences*. AAAI 2015.
