# Research — learned leaf evaluation & chance-node handling for our MCTS

**Date:** 2026-06-05. **Provenance:** external literature pass via the
`deep-research` harness (6 search angles, 24 sources fetched — mostly primary,
95 claims extracted, **25 adversarially verified by 3-vote, 0 killed**). This
doc records what the *evidence* says, cross-referenced against our actual search
(`src/mcts.rs`) and game (`src/game.rs`), and flags where folklore differs from
established fact. It supersedes the from-memory reasoning that preceded it.

## Our profile (the lens every finding is judged against)

Single-player finite-horizon **stochastic MDP**; horizon ≤ 8 plies (t300=4,
t800=7, t1200=8). Sparse 0/1 terminal reward. Every `apply_move` **draws fresh
cards** → each `(state, action)` is a **chance node**. Branching ~436. Rollouts
always reach terminal cheaply; the **last ply is exact** (`mcts.rs:340-350`).
**Low transposition early-game** (~26% hits, millions of single-visit nodes).
Tree-parallel UCB1 + virtual loss; per-(state,action) atomic win/visit counts;
Wilson-upper-bound hopeless pruning.

## Corrections to our prior (from-memory) assumptions

| Prior belief | What primary sources actually say |
|---|---|
| "Best value target = bootstrapped **root-Q** (the AlphaZero target); 033 said 'train on Q not visits'." | AlphaGo **and** AlphaZero regress the value head onto the **raw terminal outcome `z`** via `(z−v)²` — *not* a bootstrapped node value (AlphaZero 1712.01815; AlphaGo Nature). The "Q not visits" advice was about the **policy** target and was wrongly carried to the value head. **→ The MC-outcome label is the best-supported value target.** |
| "TD-Gammon: value-only self-play reached world-class play — proof it works." | Principle is real (TD(λ); post-1992 λ=0; afterstate/expectimax; no policy head). But the near-champion version added **hand-crafted Neurogammon features + 2-ply expectimax search**, and in a real 1998 100-game match it **lost to the world champion by 8 points**. "Within a few hundredths" is a subjective 40-game read. **→ Cite the principle, not "beat the champion value-only."** |
| "Expert Iteration cleanly sanctions value-only; the net is just the critic." | ExIt's canonical apprentice is a **policy** net; value-in-MCTS was a **v1→v2 addition**. Value-only is an **explicitly sanctioned but secondary** variant. ExIt's proven gains come largely from **policy-guided search reducing effective branching** — exactly what value-only forgoes, worst at our ~436 branching. **→ The general literature favors a policy head; our 033 is local counter-evidence (see below).** |
| (Under-covered) "Our transposition table handles chance nodes fine." | Keying the map on the full drawn `next_state` (`mcts.rs:362`) **is** "sample one chance outcome per descent" — *common practice but general performance unknown* (Lanctot), and **average backup is known to *underestimate* the post-action expectation** (Coulom 2006). **→ This is a first-class design axis, not a settled detail.** |

## Findings, by question (with evidence strength)

**Q1/Q2 — Value-only leaf evaluation is established (HIGH).** AlphaGo Zero/
AlphaZero remove rollouts entirely and evaluate leaves with the value net only.
AlphaGo *blended* value + rollout: `V(s_L) = (1−λ)·v_θ(s_L) + λ·z_L` with
**λ = 0.5** — a verified knob to keep as a miscalibration hedge. Target = raw
0/1 outcome (MSE). Our exact last-ply value offers a **lower-variance third
option**: bootstrap on the exact final-ply value instead of a MC label.
*Sources: arxiv.org/abs/1712.01815; AlphaGo Nature PDF.*

**Q3 — Value-only ExIt is recognized but secondary (HIGH, with caveat).** The
policy head is the canonical default; its value is **branching reduction**. We
forgo that. *Local counter-evidence:* **033 added a policy head (PUCT, distilled
LightGBM) and it regressed at every parameter cell**, because (a) our 028
instant-win + hopeless pruning already do most of the branching reduction a
policy would, and (b) the visit-count distillation target was corrupted by those
same shortcuts. So value-only is right *for this codebase* — a position taken
**against** the general literature, on the strength of a concrete prior result.
*Source: arxiv.org/abs/1705.08439; our `033-puct-distilled-policy.md`.*

**Q4 — Replacing rollouts with a learned value at the leaf is established
(MEDIUM).** MHSP replaces simulations with a heuristic eval; ρ-UCT approximates
finite-horizon expectimax over interleaved decision/chance nodes. No source
gives a quantitative **truncation-depth rule** — it's the standard bias-variance
tradeoff (rollout = unbiased/high-variance; bootstrap = biased/low-variance), and
our **exact terminal value is the favorable special case that removes cutoff
bias**. Sweep the cutoff `K` empirically. *Source: Browne et al. 2012 survey.*

**Q5 — Chance-node handling is the richest, most on-profile material (HIGH).**
- Our map-keyed-on-drawn-state = **single-outcome-per-descent sampling**:
  "common practice … general performance unknown," and **average backup
  underestimates** the optimal value (max overestimates). Power-mean /
  Stochastic-Power-UCT (2024) interpolates average↔max to counter this — recent,
  less settled.
- **Sparse sampling (Lanctot IJCAI-13):** average `c` sampled outcomes per chance
  node; sample complexity **independent of |S|**, exponential in horizon `d`.
  **Our ≤8-ply horizon is exactly what makes this tractable** — the curse lives in
  `d`, which is tiny here. This is the formal reason a single-visit deep node is a
  weak `c=1` estimate and why averaging more chance outcomes helps.
- **Closest published analogue is NOT backgammon — it's Sparse UCT on Klondike
  Solitaire (Bjarnason et al.):** a single-player stochastic *card* game with
  several children per move, one per stochastic outcome. Read this first.
- **Double Progressive Widening (Couetoux 2011):** separate widening for actions
  vs. stochastic successors — the established large-successor-space technique.
*Sources: mlanctot.info IJCAI-13 PDF; Browne survey; hal-00542673 (DPW);
lamsade Cazenave; openreview jdCChytUcc (power-mean).*

**Q6 — "Learn outward from an exact base case" is sound ADP (MEDIUM).** It is
**fitted value iteration / approximate backward induction**; short horizon +
exact base case make it especially well-posed. Honest caveat: **no dedicated FVI
primary source landed in the verified pool** — assembled from adjacent claims;
treat the name/soundness as standard knowledge (Ernst 2005 FQI; Munos &
Szepesvári 2008 FVI are in the source list, not separately verified).

**Q7 — Continuous-reward confidence bound: confirmed (HIGH).** UCB1/UCT are
**proven for rewards with support in [0,1]** (Hoeffding, `Cp = 1/√2`); Bernoulli
{0,1} is a special case. Fractional values in [0,1] stay **in-regime with no new
exploration constant**, and swapping the Wilson (Bernoulli) hopeless bound for a
**Hoeffding** bound is the correct, standard move. Empirical-Bernstein
(variance-adaptive, tighter at low leaf variance) is sound *by extension*, not
directly cited — an optimization, not a requirement. *Source: Browne survey
(Kocsis & Szepesvári result).*

**Q2b — Decorrelate training data (HIGH).** Training a value net on many
positions from the same game overfits (shared regression target): AlphaGo's test
MSE fell **0.37 → 0.234** once they sampled **one position per game across 30M
distinct games**. → Our self-play pipeline must sample **few positions per game**.
*Source: AlphaGo Nature PDF.*

## Unverified by the evidence (do not treat as cited)

- **Q8 (representation + model class).** No primary source addressed
  sufficient-statistic vs. heuristic encodings, or linear-vs-GBT-vs-MLP cost/
  accuracy in a hot MCTS loop. The "sufficient statistics aren't heuristics,
  start linear" framing is *our* engineering reasoning, not externally validated.
- **Truncation-depth crossover** for cheap-rollout short-horizon settings — no
  source pins a threshold; sweep it.
- **Empirical-Bernstein vs Hoeffding** practical gain — untested for our profile.
- **Power-mean backup** win for a value-only single-player short-horizon chance
  search — bias direction established, practical gain untested (2024).

## Evidence-first recommendation (see `050-*` for the experiment)

The highest-confidence, most-on-profile, lowest-risk, **zero-ML** lever the
evidence surfaced is **reducing chance-outcome variance at freshly-expanded
nodes** (sparse sampling; Klondike Sparse UCT). It directly tests the hypothesis
under *both* 046's failure and the value-head premise — "single-sample,
high-variance leaf estimates in a low-transposition tree are the binding
constraint" — **before** committing to the value head's training pipeline and
fractional-reward plumbing. If it moves E1, the value head (a smarter, cheaper
variance reducer) is worth building; if it doesn't, the value head almost
certainly won't either, and we've saved the expensive half. This is the same
staging discipline as 047a-gates-047b.

## Sources (verified pool)

Primary: AlphaZero `arxiv.org/abs/1712.01815`; AlphaGo Nature PDF; TD-Gammon
`bkgm.com/articles/tesauro/tdl.html`; ExIt `arxiv.org/abs/1705.08439`; Browne
MCTS survey `repository.essex.ac.uk/4117`; Lanctot IJCAI-13
`mlanctot.info/files/papers/ijcai13-mcms.pdf`; DPW `hal.science/hal-00542673`;
Cazenave `lamsade.dauphine.fr/~cazenave/papers/mctrsg.pdf`; power-mean
`openreview.net/forum?id=jdCChytUcc`; FQI `jmlr.org/papers/v6/ernst05a.html`;
FVI `jmlr.org/papers/v9/munos08a.html`; empirical-Bernstein
`jmlr.org/papers/volume10/maurer09a/maurer09a.pdf`; MCTS.jl DPW docs.
