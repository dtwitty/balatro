# 057 — Where can a learner help at HIGH sim counts? (policy-prior headroom vs budget)

**Status**: **CLOSED — decisive (2026-06-08).** The learned policy-prior component
(ExIt headroom) **grows with sim budget** (+4.2pp@20K → +6.4pp@60K → **+10.8pp@200K,
p<0.01**), while the structural PUCT selection win **dies by 60K** (confirming 056).
At production-scale sims the learner pays off *most*, not least. **ExIt is the
high-value lever; it is the one learning avenue that strengthens with compute.**
Value leaf (055) and no-learning PUCT (056) both stay dead at high sims.

## Motivation

056 left one question explicitly open. It split the teacher-prior lift into:

- a **structural** selection win (PUCT + FPU=parent-Q vs UCB1's forced root sweep), and
- a **learned/teacher-information** win (the part only a learned net could supply),

and showed via `uniform_budget` that the **structural** part decays to neutral by
60K (production runs millions of sims/decision, far past that). But the **learned**
part was measured **only at weak=20K**. Production is high-budget, so before
investing in an ExIt training loop we need to know: *does the learned component
also decay, or does it survive — and is it actually the place a learner does the
most good at high sim counts?* This experiment answers that directly.

All runs: t1200, half power (7 threads), single-thread MCTS + parallel games
(per-seed deterministic), greedy rollout on (production default).

## Probe 1 — visit concentration vs budget (mechanistic, cheap)

`search-stats`, N=100 games/decision, every decision. Does the search *naturally*
concentrate as sims grow (no headroom left for a prior), or stay broad (headroom
persists)?

| sims | legal | visited ≥1 | top-1 share | top-5 share | eff. branching (perplexity) |
|---|---|---|---|---|---|
| 20K | ~401 | **100%** | 7.0% | 11.6% | **332.8** |
| 60K | ~404 | **100%** | 18.3% | 25.3% | **256.7** |
| 200K | ~404 | **100%** | 32.0% | 42.0% | **172.6** |

The search concentrates *somewhat* (perplexity 333→173, ~48%), but even at 200K it
**still visits every one of ~404 legal moves** and effective branching is ~173.
Substantial breadth headroom — the thing a *good* prior exploits — **persists at
200K**. This *predicts* the learned lift should survive. Probe 2 confirms it.

## Probe 2 — the decomposition: structural vs learned, vs budget (decisive)

`policy-headroom` (new). Per paired seed, three full-game arms on the SAME deal:

- **A** — plain weak search (UCB1, `weak_sims`).
- **B_flat** — weak search + **uniform** prior over teacher-visited moves
  (`prior_temp=0`, carries no move-preference info) ⇒ isolates the *structural* rule.
- **B_sharp** — weak search + the **real, sharpened** teacher visit distribution
  (`c_puct=8, prior_temp=2`) ⇒ structural **+** information.

Teacher search runs at **4×weak** at every budget (relative strength held constant
— the generous bound: the prior always comes from a meaningfully stronger search).
Exact within-run decomposition (no cross-run seed drift):

- `structural = B_flat − A`
- **`learned = B_sharp − B_flat`** ← the ExIt headroom; THE number
- `total = B_sharp − A`

| weak / teacher | N | A | B_flat | B_sharp | structural | **learned** | McNemar (learned) |
|---|---|---|---|---|---|---|---|
| 20K / 80K | 48 | 0.313 | 0.375 | 0.417 | +6.3pp | **+4.2pp** | χ²=0.06 |
| 60K / 240K | 140 | 0.393 | 0.357 | 0.421 | −3.6pp | **+6.4pp** | χ²=1.64 |
| **200K / 800K** | **120** | 0.425 | 0.408 | 0.517 | **−1.7pp** | **+10.8pp** | **χ²=7.58 (p<0.01)** |

(20K row reproduces 056's N=500 headline — structural +5.4pp, learned +4.4pp —
in this harness, validating the binary.)

**Two components diverge cleanly and in opposite directions as budget grows:**

1. **Structural selection win — DEAD by 60K.** +6.3pp@20K → −3.6pp@60K → −1.7pp@200K
   (both high-budget points ns, ≈0). Independent-harness confirmation of 056: UCB1's
   forced ~436-move root sweep is fully amortized once the budget is large. **A
   no-learning PUCT/FPU prior buys nothing at production.**
2. **Learned / teacher-information win — GROWS with budget.** +4.2pp@20K → +6.4pp@60K
   → **+10.8pp@200K (p<0.01).** Monotone increasing. The move *preferences* a learned
   net would supply become *more* valuable as the search has more sims to exploit the
   focused set. This is exactly the breadth-headroom-persists prediction of Probe 1.

## Synthesis — where a learner does the most good at high sims

| learning avenue | high-sim verdict | evidence |
|---|---|---|
| Value leaf (replace rollouts) | **dead** | 055 — fails Gate-3 at any (AUC×τ); ranking not leaf-bound |
| No-learning PUCT/FPU selection | **dead by 60K** | 056 `uniform_budget`; 057 structural row (−1.7pp@200K) |
| **Learned policy prior (ExIt)** | **ALIVE, grows with compute** | **057 learned row: +10.8pp@200K, p<0.01** |

The learned policy prior is **the** lever, and uniquely it **pays off most exactly
where production runs** (high sims) — the inverse of the structural win's profile.
The 200K learned lift (+10.8pp) is a *ceiling* (the prior is an 800K teacher search/
decision); a real ExIt net captures some fraction, and 033's earlier policy-*target*
attempt struggled, so **target learnability remains the open risk** — but the payoff
target is now demonstrated to be large and budget-robust, which 056 could not show.

## Caveats / scope

- **Ceiling, not realized gain.** B_sharp's prior is a live 4×-stronger search per
  decision (cost 5× weak). The +10.8pp is what a *perfect* net reproducing the 800K
  root visit distribution would add to a 200K search. A learned approximation gets a
  fraction.
- **4× relative-strength bound.** We held teacher=4×weak. A real net is trained once
  from an *arbitrarily* strong offline teacher, so absolute prior quality could exceed
  4× — but it is a fixed net, not a per-decision search, so realized gain depends on
  net accuracy. The 4× sweep isolates "does the info transfer at high absolute budget"
  (yes) from "how good must the net be" (033's open question).
- **Still extrapolating past 200K.** Production is ~M sims (~5s). 200K is the highest
  point measured; the learned trend is monotone *up* through it, so the extrapolation
  is favorable, but unverified at true production budget (cost-prohibitive for the
  teacher-oracle: 4× of M sims/decision × full games).

## Verdict

**The learned policy prior is where a learner does the most good at high sim counts
— and it is the only learning component whose payoff grows with compute** (+4.2 →
+6.4 → +10.8pp over 20K→60K→200K, 200K significant at p<0.01). The structural PUCT
win is confirmed dead by 60K; the value leaf stays dead (055). **Proceed to ExIt**:
learn a net on strong-search root visit distributions, serve as the PUCT prior
(c_puct≈8, sharp temp, FPU=parent-Q). The remaining risk is entirely **target
learnability** (033) — not whether the target is worth hitting (057 settles that: it
is, and most so at production scale).

## Tooling (this branch)

- `src/bin/policy-headroom.rs` (new): 4-arm (A / B_flat / B_sharp / optional C)
  paired decomposition in ONE run; streams structural & learned McNemar; killable.
  Shares the 056 teacher-oracle prior plumbing (`set_root_prior`, `top_moves`,
  TEACHER_SALT pairing).
- `src/bin/search-stats.rs` (056): reused for the budget sweep.
- `experiments/scripts/057_headroom.sh`: sequential driver (search-stats sweep →
  60K → 200K decomposition); logs under `data/057/`.
