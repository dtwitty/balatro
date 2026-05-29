# Postmortem — lexicographic objective direction

This is the closing note on the multi-month exploration of expressing
a lexicographic preference `(win > fewer hands > fewer discards)` over
the MCTS objective. Direction is dropped. The artefacts that came out
of the work — literature review, experiment writeups, dead-end
infrastructure — are documented below so a future contributor can pick
up where they want without re-running our negative results.

## What we explored

The arc spanned four attempts, in chronological order:

1. **Post-hoc display lex re-rank** (assist binary, March/2026,
   reverted in commit history but reachable from `git log
   --all`). Added per-move `mean_hands_used_on_win` and
   `mean_discards_used_on_win` to MCTS stats; lex-ranked root
   candidates with three free `ε_*` tolerance bands. Worked
   functionally — the columns populated, the lex order picked the
   "right" move when one existed — but conceded that UCB1 inside the
   tree was still optimizing pure win rate, so the recorded means
   were biased and statistically-tied lex-preferred candidates
   sometimes wouldn't surface as top-N at all. Reverted as a "hack" by
   user request.

2. **Scalar reward shaping** (proposed, never built). The plan was
   `R = 1[win] · (1 + ε_h · hands_left + ε_d · discards_left)`,
   pitched in conversation as "less hacky" because MCTS would
   natively lex-optimize. A literature review caught that the
   pitch's central claim ("infinitesimal weights → lex-optimal
   policy") was folklore, not theorem: `[Tercan 2024]` (ECAI) is
   direct counter-evidence that scalarized lex breaks Bellman
   decomposition. The proposal was dropped before implementation;
   the full critique lives in `RESEARCH-lex-mcts.md` §3.

3. **Three published lex-MCTS / lex-bandit rules** (experiment 013).
   Implemented TLO-UCT (Esterle 2020), PF-LEX chaining (Hüyük &
   Tekin 2019), and LexElim-In (Xue et al. AAAI 2026) behind a
   single `--lex-rule` switch on top of a vector-reward backprop.
   N=400 sweep + N=1200 confirmation across `targets ∈ {500, 1000,
   1200}`. Verdict: TLO and PF-LEX move the secondaries but trade
   primary win rate in the wrong direction; LexElim is bit-identical
   to a near-scalar baseline. Details in `013-lex-mcts.md`.

4. **Follow-up tuning sweeps**. τ_win sweep for TLO at `{0.95, 0.97,
   0.99}`; λ sweep for LexElim at `{0.0, 0.5, 1.0, 2.0}`; brief
   start on a sim-budget sweep at `sims=50K`. The τ sweep showed
   the primary/secondary trade magnitude is roughly *constant*
   across τ — tightening doesn't break the linkage. The λ sweep
   showed `λ` has *zero* effect at MCTS visit counts. The 50K-sims
   exploration was started and stopped on user direction; the data
   we did collect (scalar at sims=100K) shows the search converges
   significantly better at higher budget, which is a separate
   finding worth noting but doesn't rescue the lex direction.

## What didn't work, and why

### TLO-UCT — wrong-direction trade

TLO does express the lex preference: at N=1200 it saves a real
0.25–0.28 hands per win at `t=500` (highly significant). The cost
is a borderline 0.84–1.25pp win-rate hit at `t=500` (`p ≈ 0.07–0.21`
individually, but consistent sign across three τ values is itself
evidence of a small real effect).

The user's stated priority order forbids *any* primary regression to
purchase secondaries. So TLO fails the priority test even though it
demonstrably "works."

Tightening `τ_win` was meant to make the lex tie-break activate less
often, but it doesn't help: at well-explored winning subtrees `UCB(win)`
saturates near 1.0 quickly (the UCB upper bound is bounded above by
`1 + c·√(ln N / n)` and shrinks rapidly), so children clear
`τ_win = 0.99` just as readily as `τ_win = 0.95`. The trade isn't
sensitive to τ.

### LexElim-In — inert at our visit counts

LexElim's per-priority slack is `Λ_i(λ) · c(a_t)`, where `c(a_t)` is
the Hoeffding half-width of the widest-CI candidate. At typical MCTS
internal-node visit counts (`n ≈ 50–200` per child), `c(a) ≈ 1.5–2.5`,
which *exceeds the reward bound `[0, 1]`*. The base slack `2·c` already
guarantees no candidate is eliminated at any priority; `λ`'s slack
escalation never triggers. Bit-identical results across `λ ∈ {0.0, 0.5,
1.0, 2.0}` confirmed it experimentally.

The literal "pull widest-CI arm" rule from the paper was even worse —
the first smoke test got 29% E1 at `t=500` (vs 97% scalar) because in
bandits each "pull" is cheap but in MCTS each "pull" is a full rollout,
so round-robin at every internal node tanks the sims budget. We
replaced it with UCB1-on-primary within the active set, which is the
"safe" adaptation but loses Xue's bandit regret guarantees.

### PF-LEX chaining — clear violation

PF-LEX showed the strongest secondary movement (0.30+ fewer discards
per win at `t=500`) but at a clean `−2.67pp` win-rate cost at `t=500`,
`p < 0.001`. Statistically significant violation of the priority order.
Dropped early.

## Structural diagnosis

The common failure mode across all three rules is the same problem
viewed three ways:

- **TLO** activates lex tie-breaks too often because `UCB(win) > 0.99`
  is easy to clear.
- **LexElim** never activates lex eliminations because `c(a)` exceeds
  reward range.
- **PF-LEX** activates CI-overlap filters but UCB1-on-primary within
  the survivor set still trades win rate.

In all three, the per-component confidence bounds suitable for bandit
BAI (best-arm identification) are too wide for our MCTS visit counts.
Either everything looks "tied" on primary (so secondaries vote, and
the lex preference distorts the choice), or the secondaries are too
noisy to express anything (LexElim).

The sim-budget question — "what if internal nodes had way more visits"
— points at this directly. At `sims = 100K` (20× our default) the
bounds tighten linearly with `n`. But the user direction was to stop
before we ran the in-tree sweep, and the lit gives no published MCTS
algorithm whose theory holds at our default operating point.

## What did work

**Infrastructure.** The vector-reward backprop, per-rule selection
dispatch, normalization to root counts, and extended `play-many`
reporting (`hands_on_win`, `discards_on_win` columns) all landed
cleanly and are reusable for any future direction that needs per-rollout
secondary stats. They live in the worktree at `.claude/worktrees/013-lex-mcts`
on branch `worktree-013-lex-mcts`. None of it was adopted to master —
master continues to use scalar UCB1 bit-for-bit.

**`HopelessConfig` interaction.** All three lex rules see only
non-hopeless candidates; the existing Wilson-bound prune kicks in
before lex tie-breaking. No special-casing needed.

**Per-sim cost.** The vector backprop added negligible per-call
overhead. We didn't S2-profile but the E1 wall-clock was within
noise of the scalar baseline at every cell. If a future experiment
wants the aux tracking for any reason, the runtime cost won't be
the blocker.

## What we recommend instead

Two options that *do* fit the user's priority order; neither requires
in-tree lex selection:

1. **Stop pursuing secondary objectives.** Treat win rate as the only
   objective. Scalar UCB1 is sound, well-understood, and matches the
   user's "win is paramount" framing. Any human preference for
   shorter wins can be expressed at the *display* layer of the assist
   binary by showing `avg hands used per winning move` as a column —
   the same vector-reward infrastructure from the dead-end worktree
   can power it without touching selection.

2. **Wilson-CI slack-lex at the root only.** Described in
   `RESEARCH-lex-mcts.md` §"The published direction" — a sample-based
   MCTS approximation to the Wray 2015 / Skalse 2022 slack-Q policy.
   Maintains the auxiliary stats (we have the code for this), applies
   the lex preference at *commit* time (the root output), and uses
   Wilson CI overlap as the auto-tightening slack. Doesn't distort
   internal MCTS exploration. The user previously called the post-hoc
   approach a "hack" but the slack-CI framing has direct literature
   backing and a published precedent for what slack-Q with auto-tuning
   actually looks like — worth a second look at the floor we already
   built once.

We don't recommend further effort on TLO / PF-LEX / LexElim or any
in-tree lex rule until either (a) the sim budget rises enough that
the structural argument changes, or (b) someone publishes a lex-MCTS
algorithm with explicit MCTS-style guarantees (none exists in DBLP
as of the literature review).

## What we'd do differently next time

- **Run a quick sims-vs-visits-per-node profile before chasing
  bandit-flavoured algorithms.** The "Hoeffding c(a) ≈ 2 at n=100"
  result was discoverable by inspection. Three weeks of work
  rediscovered it experimentally.
- **Distinguish "expresses the lex preference" from "satisfies the
  user's priority order."** TLO does the former cleanly. The user's
  framing forbids the latter when primary regression is involved.
  We should have stated this incompatibility test up front instead
  of treating "moves secondaries" as success.
- **Take the user's "I called this a hack" feedback at face value
  earlier.** The post-hoc display approach was reverted in
  conversation but the literature review (run *after* the revert)
  found it was actually the published-precedent direction once
  you frame the slack correctly. We could have built less and
  read more.

## Artefacts left behind

In master:
- `experiments/RESEARCH-lex-mcts.md` — literature review.
- `experiments/013-lex-mcts.md` — three-rule experiment writeup
  with τ/λ follow-up sweeps appended.
- `experiments/POSTMORTEM-lex.md` — this document.
- `experiments/results/013-e1-n400.txt`,
  `013-e1-n1200.txt`,
  `013b-tlo-tau.txt`,
  `013b-tlo-tau-n1200.txt`,
  `013b-lexelim-lambda.txt`,
  `013c-sims-100k.txt` — raw E1 outputs.

In the worktree `.claude/worktrees/013-lex-mcts` (branch
`worktree-013-lex-mcts`, never merged):
- Vector-reward backprop on `NodeStats` (`sum_aux: [f64; 2]`).
- `RolloutResult` / `terminal_vec` helpers.
- `LexRule` enum + four selection rules (`Scalar`, `Tlo`, `PfLex`,
  `LexElim`) with shared candidate-collection scaffolding.
- `LexParams` struct + CLI flags on `play-many` (`--lex-rule`,
  `--lex-tau-*`, `--lex-z`, `--lex-delta`, `--lex-lambda`).
- Extended `play-many` output with `hands_on_win` and
  `discards_on_win` columns.

The worktree code compiles cleanly and all 114 existing tests pass at
`--lex-rule scalar` (bit-for-bit identical to master). It's there if
a future experiment wants to graft something onto it; otherwise
`git worktree remove .claude/worktrees/013-lex-mcts && git branch -D
worktree-013-lex-mcts` is the cleanup.
