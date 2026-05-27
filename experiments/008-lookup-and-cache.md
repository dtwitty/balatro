# 008 — lookup-and-cache

**Status**: dropped
**Branch / worktree**: `exp/008-lookup-and-cache` at `experiments/wt/008-lookup-and-cache`
**Baseline**: `30ff2c9` — see `experiments/results/baseline-30ff2c9-*` for
S1/S2/E1 numbers and `experiments/PROFILE.md` for the hotspot snapshot.

## Hypothesis

Combine 006 (per-hand `lookup_all` returning `(hand_type, score)`) and
007 (per-`TreeNode` cached move list). The cache holds `(BalatroMove,
HandLookup)` pairs, so on revisits we skip both:

- the LUT/Gosper recomputation in `legal_moves` (007 effect, ~53% of
  baseline self), and
- the `score_hand(hand)` call per Play move in `simulate`'s instant-win
  check (006 effect, ~8% of baseline self).

Together this targets ~60% of total baseline self-time on revisits.
Predict −40% to −55% wall-clock on S2 step-mid / step-hard / S1
game-mid, smaller on step-easy. E1 flat (algorithm unchanged).

## Motivation

006 and 007 attack the same hotspot from different angles (per-call
cost vs call count). Combined they should compose multiplicatively
on revisits: every revisit pays neither the LUT call nor the
instant-win `score_hand` call. The profile snapshot in `PROFILE.md`
identifies these two as the dominant per-visit work; everything else is
≤5% self.

This experiment also exists to **detect interaction bugs** between
006 and 007 — e.g., if 006 changes the iterator type but 007 collects
into a `Vec<BalatroMove>` rather than `Vec<(BalatroMove, HandLookup)>`,
either both wins or neither shows up.

## Approach

- Apply 006: `hand_lut::lookup_all`, `legal_moves` yields
  `(BalatroMove, HandLookup)`, `simulate` consumes the threaded
  `lookup.score`.
- Apply 007 on top: `TreeNode.moves: Option<Vec<(BalatroMove,
  HandLookup)>>`. First visit collects from `state.legal_moves()`;
  subsequent visits iterate the cached vec.

Memory cost: same as 007 but each entry is ~24 B instead of ~16 B.
Per-worker ~12 MB at ~10k nodes. Acceptable.

Rollback plan: `git worktree remove experiments/wt/008-lookup-and-cache
&& git branch -D exp/008-lookup-and-cache`.

## Results

Baseline JSONs in tables below are `baseline-b63dc5d-*`.

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1071 | 0.1386 | **+29.34%** | 3.25e-31 |
| step-mid  | 0.4373 | 0.6269 | **+43.37%** | 2.9e-16 |
| step-hard | 1.0896 | 1.4595 | **+33.95%** | 4.29e-21 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.4028 | 0.4710 | **+16.94%** | 1.46e-11 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 381/400 (95.25%) | 381/400 (95.25%) | +0.00pp | 1.00 |
| 1000 | 59/400 (14.75%)  | 59/400 (14.75%)  | +0.00pp | 1.00 |
| 1200 | 43/400 (10.75%)  | 43/400 (10.75%)  | +0.00pp | 1.00 |

### Profile, step-mid self-time

| Frame | baseline | candidate | Δ |
|---|---:|---:|---:|
| `legal_moves` | 52.6% | 41.5% | −11.1pp (cache hits) |
| `simulate` (body) | 34.4% | 21.8% | −12.6pp (cache hits) |
| `score_hand` | 8.1% | **0%** | −8.1pp (006 effect) |
| `FlatMap::next` | 0% | **16.3%** | **+16.3pp** |
| `Vec::from_iter` | 0% | 2.1% | +2.1pp |
| `_platform_memmove` | 0% | 3.1% | +3.1pp |
| allocator total | 0.7% | 5.5% | +4.8pp |

### Decomposition (does combined > best-of-pair?)

All three are *regressions* (Δ% positive). Combined regresses more
than either alone — i.e., the two costs compose additively, the
savings do not.

| Scenario | 006 alone Δ% | 007 alone Δ% | 008 combined Δ% | 008 > max(006,007)? |
|---|---:|---:|---:|---|
| step-easy | +7.20% | +24.32% | +29.34% | yes (worse) |
| step-mid  | +8.97% | +25.31% | +43.37% | yes (much worse) |
| step-hard | +7.51% | +15.39% | +33.95% | yes (worse) |
| game-mid  | +7.47% | +0.51% | +16.94% | yes (worse) |

## Verdict

**Dropped.** The combined experiment composes the failure modes of
006 and 007 cleanly:

- 006 contributes the wider `HandLookup`-bearing iterator items (now
  paid through the `collect` materialization too, since the cache
  Vec is `Vec<(BalatroMove, HandLookup)>` at 24 B/item).
- 007 contributes the `FlatMap::next` + allocator hit on cache
  population.

008's profile shows `score_hand` correctly eliminated (006 effect) and
the in-loop `legal_moves` / `simulate` work correctly reduced (007
effect). But the new `FlatMap::next` cost grew from 13.7% (007 alone)
to 16.3% here — because every collected item is now 24 B not 16 B, so
the memmove + Vec growth pays more bytes per element.

### Why game-mid is +17% here vs +0.5% in 007 alone

In 007 alone, the cache-population cost (FlatMap, allocator) was
absorbed by the wider per-call savings. The wider Item type
introduced by 006 makes the population cost grow faster than the
savings, so even game-mid (where cache amortization is weakest)
regresses meaningfully.

### Lessons

- The interaction between 006 and 007 is **multiplicative on the bad
  side**: 006's payload bloat amplifies 007's collection cost
  proportionally to size, while their per-call savings stay roughly
  additive.
- The right combined form is the **producer-into-buffer** redesign
  proposed in the 007 verdict (experiment 009): `legal_moves_into(&mut
  Vec<...>)`, populated directly into the `TreeNode`'s owned buffer.
  In that form, the wider `(BalatroMove, HandLookup)` payload only
  costs O(1) extra memcpy per emission — not the per-adapter-step cost
  we're seeing here.
- Combining a "promote shared state" change (006) with a "memoize the
  output" change (007) makes sense **only** if the memoization
  strategy doesn't pay per-byte costs. Iterator-based collection
  does. A pre-sized push-API doesn't.
