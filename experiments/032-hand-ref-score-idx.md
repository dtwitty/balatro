# 032 — `HandRef` with precomputed score index (Q2a, aggressive)

**Status**: dropped — large regression, design wastes the 028 size gate
**Branch / worktree**: none.
**Baseline**: `4f9a000` master (post-030; 031 was dropped as no-op).

## Hypothesis

`score_hand` is 11.9–19.5% of self time across scenarios (recursive
profile post-030). Its body is `lookup_score(cards)` →
`raw_score_N(cards.0)` for N=count_ones(cards). Each `raw_score_N`
contains a *serial mask-peel chain* of the same shape that `to_cardset`
had pre-030:

```rust
let c1 = (mask.trailing_zeros() & 63) as usize;
let m  = mask & (mask - 1);            // SERIAL DEP
let c2 = (m.trailing_zeros() & 63) as usize;
let m  = m & (m - 1);                  // SERIAL DEP
...
```

Critical path: k × (trailing_zeros + sub) ≈ 10–20 cycles. The BINOMIAL_LUT
loads are parallel-ready but bottlenecked by the chain feeding them.

The aggressive fix exploits a coupling that the post-030 profile
revealed: **`HandsIterator` already knows the bit positions** of every
card in the original hand (the `bit_masks` array). The played hand's
positions are a subset, indexed by the set bits of `combination`. If the
iterator yields the precomputed `SCORES_k` index along with the cards,
the consumer can score the hand with a *single LUT load* — no
trailing_zeros, no mask peel.

### Code change

`src/low_level.rs`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandRef {
    pub cards: CardSet,
    pub k: u8,
    /// Precomputed index into `SCORES_k`. Score = `SCORES_k[score_idx]`.
    pub score_idx: u32,
}

pub struct HandsIterator {
    bit_masks: [u64; 8],
    positions: [u8; 8],   // NEW: bit positions of original mask, sorted
    n: u8,
    k: u8,
    combination: u64,
    done: bool,
}

impl Iterator for HandsIterator {
    type Item = HandRef;
    fn next(&mut self) -> Option<HandRef> {
        if self.done { return None; }
        // Build cards and score_idx in one pass.
        let mut cards_mask = 0u64;
        let mut score_idx = 0u32;
        let mut comb = self.combination;
        let mut order = 1usize;
        while comb != 0 {
            let i = comb.trailing_zeros() as usize;
            cards_mask |= self.bit_masks[i];
            score_idx += BINOMIAL_LUT[self.positions[i] as usize][order] as u32;
            order += 1;
            comb &= comb - 1;
        }
        let result = HandRef { cards: CardSet(cards_mask), k: self.k, score_idx };
        // ... Gosper advance unchanged ...
        Some(result)
    }
}
```

`src/hand_lut.rs`:

```rust
pub fn lookup_score_by_idx(k: u8, score_idx: u32) -> u16 {
    let idx = score_idx as usize;
    match k {
        1 => SCORES_1[idx],
        2 => SCORES_2[idx],
        3 => SCORES_3[idx],
        4 => SCORES_4[idx],
        5 => SCORES_5[idx],
        _ => unreachable!(),
    }
}
```

Requires making `BINOMIAL_LUT` pub so `low_level.rs` can use it.

`src/game.rs::LegalMovesIter` yields a new enum that carries the HandRef
through the Play arm:

```rust
pub enum LegalMoveItem {
    Play(HandRef),
    Discard(CardSet),
}
impl LegalMoveItem {
    #[inline]
    pub fn to_balatro_move(&self) -> BalatroMove {
        match self {
            LegalMoveItem::Play(h) => BalatroMove::Play(h.cards),
            LegalMoveItem::Discard(c) => BalatroMove::Discard(*c),
        }
    }
}
```

`BalatroMove` (the tree-map key) stays unchanged — Play still holds just
CardSet so the HashMap probe is unaffected.

### Consumer changes

- `Worker::simulate` terminal_decide: `hand.score()` instead of
  `score_hand(hand)`.
- `select_fast_path`: same — `hand.k` instead of `hand.cards.0.count_ones()`,
  `hand.score()` instead of `score_hand(hand.cards)`.
- `select_slow_path`: iterate `legal_moves()` as `LegalMoveItem`. For Play
  arms, use `href.k` and `href.score()`. Convert to `BalatroMove` via
  `to_balatro_move()` for HashMap probe.
- `try_enumerate_best_move` / `try_enumerate_definitive_loss`: trivial.
- Tests using `set.hands().collect::<Vec<CardSet>>()`: map to `h.cards`.

### Why this should help

Old per-hand cost (k=5 case):
- `to_cardset`: ~5 cycles (post-030's optimized version)
- `score_hand(hand)`: 5 × (trailing_zeros + and) + 5 × BINOMIAL_LUT load
  + SCORES_5 load = ~15–20 cycles
- Total: ~20–25 cycles

New per-hand cost (k=5 case):
- `next()` body: 5 × (trailing_zeros + bit_masks load + positions load
  + BINOMIAL_LUT load + 2 adds + 1 or + 1 shr + 1 and-sub) = ~7–10 cycles
- `score()`: 1 × SCORES_5 load = ~3–4 cycles
- Total: ~10–14 cycles

The `bit_masks` and `positions` loads share L1 cache (they're co-located
in the iterator struct), and the BINOMIAL_LUT load is the same memory we
hit before — already L1-resident.

Expected: **−5% to −10%** wall-clock. E1 byte-identical (logic
unchanged; same ordering; same scores).

### Costs

- HandsIterator grows by 8 bytes (positions array). New size: ~88 bytes
  stack. Still fine — single iterator instance per simulate.
- Construction does an extra `lowest.trailing_zeros()` per set bit. ~1
  cycle per bit, amortized over ~100–250 yields per HandsIterator.
- `score_idx` is computed even when the consumer doesn't need it (e.g.
  Discards in LegalMovesIter that won't be queried for score). Wasted
  work, but only the BINOMIAL_LUT loads — 5 cycles max.

### What does not change

- Iteration order (HandsIterator state machine unchanged).
- `BalatroMove` enum (tree map key, hash, eq).
- E1 (mathematically equivalent scoring).
- Public `CardSet::hands()` signature — return type changes from
  `HandsIterator<Item=CardSet>` to `HandsIterator<Item=HandRef>`. Test
  code adapts via `.map(|h| h.cards)`.

### Pre-bench predictions

- **S2 step-easy**: −7% to −12%. `score_hand` is largest here (19.5%)
  because fast-path fraction is highest.
- **S2 step-mid**: −5% to −9%. Less `score_hand` share but more
  slow-path iter work.
- **S2 step-hard**: −5% to −9%.
- **S1 game-mid**: −7% to −12% (high score_hand share too).
- **E1**: byte-identical.

### Decision criteria (set pre-bench)

- **Adopt** if wall-clock drops by ≥3% at step-mid AND E1 doesn't
  regress by more than 1pp (it should be byte-identical).
- **Drop** if wall-clock doesn't move (< ±2%) or E1 changes
  (correctness bug).

## Results

### Bench tags

- `exp030` / `exp030-r2` / `exp030-r3` — post-030 baselines.
- `exp032` — this change.

### E1 (win rate, sims=5000, N=400)

| Target | exp030 wins/N | exp032 wins/N | Δpp |
|---|---|---|---|
| 500  | 352/400 | 352/400 | +0.00 |
| 1000 | 115/400 | 115/400 | +0.00 |
| 1200 |  78/400 |  78/400 | +0.00 |

Byte-identical. Move ordering preserved; same scores per hand.
Correctness OK.

### Wall-clock — large regressions across the board

| Scenario | exp030 baseline | exp032 | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.0489 ± 0.0819 (n=30, noisy) | 0.0655 ± 0.0723 (n=52, noisy) | **+33.8%** | 0.36 (noise) |
| step-mid  | 0.1354 ± 0.0127 (n=30) | 0.1874 ± 0.0081 (n=30) | **+38.4%** | 2.9e-24 |
| step-hard | 0.3373 ± 0.0189 (n=30) | 0.4560 ± 0.0204 (n=30) | **+35.2%** | 4.7e-31 |
| game-mid  | 0.1449 ± 0.0054 (n=30) | 0.1830 ± 0.0351 (n=30) | **+26.3%** | 1.9e-06 |

step-mid and step-hard are exceptionally clean (σ on the candidate is
even tighter than the baseline) and reject the no-change hypothesis at
p < 1e-23.

## Verdict

**Dropped.** Decision criterion "Drop if wall-clock doesn't move (< ±2%)
or E1 changes" was met decisively in the wrong direction: every
scenario regressed 26–38%.

### Post-mortem: why the prediction was wrong

The hypothesis assumed the per-hand score lookup was the bottleneck.
That was correct in absolute share (~12% step-mid). The fatal error was
ignoring how *often* `score_hand` gets called: 028's size gate skips
most calls.

For step-mid (target=1000, score_needed=1000):
- `MAX_PLAY_SCORE_PER_SIZE = [0, 16, 64, 189, 728, 1208]`
- `min_winning_size = 5` (only k=5 plays can possibly reach 1000)
- Per HandsIterator (8-card hand, 218 yields): post-030 calls
  `score_hand` only on the **56 k=5 hands**. The other 162 are skipped
  by the count_ones test in 028.

Q2a's design moved the position-walk INTO the iterator's `next()`. That
makes `next()` itself accumulate `score_idx` (BINOMIAL_LUT loads + adds)
on **every yield**, including the 162 that 028 would have skipped. We
do 218 BINOMIAL_LUT chains where post-030 did 56. A 4× multiplier on
the inner-loop iterator cost.

In step-hard the effect is worse: min_winning_size=5 there too, but the
sim budget is 50,000 vs step-mid's 20,000, so the inner-loop multiplier
hits more visits. Hence the +35% vs +38%.

### Why the score_hand savings couldn't recover the cost

The post-030 `raw_score_5` is already tight:
- 5× (trailing_zeros + and-sub) serial mask peel ≈ 10 cycles
- 5× independent BINOMIAL_LUT loads ≈ 4 cycles (pipelined)
- 4× add + 1 SCORES load ≈ 8 cycles
- Total: ~22 cycles per call, ~10 of which are the attackable chain

For 56 calls per simulate, the chain costs 560 cycles. Even eliminating
it entirely (impossible) would save ~0.4% wall-clock. The new
per-yield cost (~5–10 cycles × 218 yields) buys a 1090–2180 cycle
penalty per simulate. Net: ~+0.7–1.5% per simulate, *before* counting
the HandRef payload size cost in registers — and the observed regression
is much larger (+38%), implying register/codegen effects dominate.

### Specifically: HandRef payload pressure

HandRef is 16 bytes (CardSet 8 + k 1 + pad 3 + score_idx 4) vs CardSet's
8 bytes. LegalMoveItem (enum with Play(HandRef)/Discard(CardSet)) is
~24 bytes vs the old `BalatroMove`'s ~16. Every hot-loop iteration
moves more bytes through registers and the stack. ABI for returning
HandRef may use two registers instead of one. Compounded over ~200
yields per simulate, this likely explains the bulk of the regression.

### Lesson

**`score_hand`'s profile share is not all attackable.** The post-028
size gate already eliminates the easy wins by skipping most calls. The
remaining calls land on already-tight code. Moving work into the iterator
to avoid the per-call dispatch costs more than the dispatch itself when
the iterator yields ≫ scored items.

This invalidates the underlying premise of all Q2 / score_hand-targeted
proposals while 028 is in place. Q2b would have hit the same wall —
even if score_idx were computed lazily, the per-yield HandRef payload
cost remains.

### Implications for the proposal stack

- **Q3** (`to_cardset_1..5` specialization): unaffected — still
  small expected win.
- **Q4** (single-pass UCB + hopeless): unaffected and still tiny.
- **Q5** (slab-indexed tree nodes): unaffected.
- **Any "make score_hand cheaper" proposal**: probably dead while 028
  is in place. The size gate already won most of what was winnable.

The next high-leverage target should look at the `HandsIterator::next`
shell or `select_slow_path` shell — not score_hand.

### Rollback

`git checkout -- src/`. Reverted to clean post-030. Tests pass (120/120).

