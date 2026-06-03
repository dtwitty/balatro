# 044 — Swap the global allocator (mimalloc / jemalloc)

**Status**: **dropped** — single-threaded S2 −5.3% / −5.0% / −0.6%
(t300/t800/t1200), fails the ≥4%-at-both bar (t1200 flat); E1 byte-identical
(116/400). Superseded by 040 (arena removes the malloc/free traffic outright).
**Branch / worktree**: `exp/044-allocator-swap` at `experiments/wt/044-allocator-swap` (commit `d1d0d90`)
**Baseline**: post-043 master (`9e0b48c`+). Measured against
`PROFILE-post-041-043.md`. **Pure-perf, byte-identical** — predict E1
unchanged. The cheapest experiment in the queue: a one-line
`#[global_allocator]`, fully reversible.

## Hypothesis

Per `PROFILE-post-041-043.md`, the node create-and-destroy lifecycle is still
~50% of ST self-time at t800/t1200, and the `malloc`/`free` work runs on **14
threads** in production. macOS's default `libsystem_malloc` is weak under
exactly this load — many small, short-lived allocations across many threads —
because of its internal locking. A drop-in `mimalloc` or `tikv-jemallocator`
global allocator should speed up **both** the construction `malloc` **and**
the teardown `free()` (`drop_slow`), and cut allocator-lock contention in the
MT case. Predict **S2 −5% to −15% at t800/t1200**, a rise in effective
parallelism, **E1 byte-identical**.

## Motivation

The relevant frames (`PROFILE-post-041-043.md`, ST):

| Frame | t300 | t800 | t1200 |
|---|---:|---:|---:|
| node teardown (`drop_slow` = `free()`) | 3.9% | 18.6% | 10.6% |
| direct `libsystem_malloc` | 5.3% | 7.5% | 8.0% |
| construction (incl. internal malloc) | 22.3% | 27.7% | 30.9% |

`drop_slow` is dominated by `free()` calls; the construction frame contains
the matching `malloc`. A faster allocator attacks the `malloc`/`free` portion
of all three rows at once — and, unlike the arena (040), with **zero unsafe
code and zero structural change**. The two are complementary: this measures
how much of the allocation cost is the *allocator's* fault vs the *number of
allocations*' fault (which 040 attacks). Running it first quantifies that
split — if a faster allocator captures most of the win, 040's complexity may
not be needed.

## Approach

Add the dependency and a single attribute in the binary crates (and/or
`lib.rs`):

```rust
// mimalloc (recommended first try — excellent multithreaded small-alloc perf)
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
```

```toml
# Cargo.toml
mimalloc = "0.1"          # or: tikv-jemallocator = "0.6"
```

Try **mimalloc** first; if it underperforms, try **jemalloc**
(`tikv-jemallocator`). Both are byte-identical to the program's behaviour —
they change only how `malloc`/`free` are serviced. The `#[global_allocator]`
must be set in each built binary (`balatro`, `bench-step`, `play-many`);
putting it behind a shared `lib.rs` item that the binaries reference keeps it
in one place.

Note interaction with **040**: a global allocator also speeds the `DashMap`'s
own internal allocations and any residual `malloc` the arena doesn't cover,
so it remains worth keeping even if 040 lands. They stack.

Rollback: `git worktree remove experiments/wt/044-allocator-swap &&
git branch -D exp/044-allocator-swap`.

## Correctness / what does not change

- A `#[global_allocator]` changes only how allocation requests are serviced —
  no program logic, layout, or result changes. **E1 single-threaded
  byte-identical** (must match 116/400); MT aggregate within noise.
- Adds a dependency (mimalloc bundles a small C library; jemalloc likewise).
  Slight binary-size / build-time cost; negligible cold-start. No LUT change.

## Pre-bench predictions

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| S2 (mimalloc) | −2% to −8% | −5% to −15% | −5% to −15% |
| Effective parallelism (user/wall) | up | up | up |
| E1 | byte-identical | byte-identical | byte-identical |

## Decision criteria (set pre-bench)

- **Adopt** the better of mimalloc/jemalloc if S2 improves ≥4% at t800 **and**
  t1200 with E1 byte-identical. (Low bar — it is nearly free.)
- **Drop** if flat (≤2%) everywhere — would mean the allocation cost is
  allocation *count* / fill compute, not allocator quality, and 040 (arena) is
  the only lever that helps.
- Keep alongside 040 regardless if it helps the DashMap-internal allocations.

## Bench plan

1. S2 (hyperfine n=30) t300/t800/t1200 vs fresh post-043 baseline, for
   mimalloc and (if needed) jemalloc, plus user/wall ratio.
2. E1 single-threaded byte-identical smoke (must match 116/400).
3. Optional MT re-profile to confirm the `malloc`/`free` frames shrank.

## Results

Implemented mimalloc only (`exp/044-allocator-swap`, commit `d1d0d90`): a
`#[global_allocator]` in `lib.rs`, picked up by all three binaries. jemalloc
was **not** run — mimalloc already shows the swap is marginal at the per-call
level, and 040 (below) supersedes it. Built clean; E1 smoke 116/400.

**Machine caveat (same as 040):** the workstation would not go idle (load
~5), so MT timing is unreliable — here the mimalloc MT runs were *noisier and
slower* than baseline (σ up to 463 ms; mimalloc MT t800 = 1.03 s vs baseline
0.84 s), which is load garbage, not a real regression. The **single-threaded
S2 is the trustworthy read** (hyperfine n=15, warmup 2):

### S2 single-threaded (load-robust)

| Scenario | baseline | 044 mimalloc | Δ% |
|---|---:|---:|---:|
| t300  | 624.5 ± 35.2 ms | 591.7 ± 11.9 ms | −5.3% |
| t800  | 2.412 ± 0.130 s | 2.291 ± 0.111 s | −5.0% |
| t1200 | 2.361 ± 0.076 s | 2.346 ± 0.184 s | −0.6% |

A small, real-but-marginal improvement at t300/t800 and essentially flat at
t1200 — it does **not** clear the pre-registered "**≥4% at t800 and t1200**"
bar (t1200 ≈ 0). E1 byte-identical (116/400).

## Verdict

**Dropped.** Two reasons:

1. **Marginal in isolation.** Clean single-threaded S2 is −5% / −5% / −0.6%
   (t300/t800/t1200) — fails the ≥4%-at-both-t800-and-t1200 bar (t1200 is
   flat). The malloc/free cost that mimalloc speeds up is a smaller slice than
   the *count* of allocations and the *fill compute*, which an allocator can't
   touch — the 042/041 lesson again.
2. **Superseded by 040 (arena).** The arena removes essentially all node
   `malloc`/`free` traffic outright (bump-allocate, free the whole `Herd` in
   O(1)). Once it lands, a faster global allocator has almost nothing left to
   accelerate — the residual allocations are the presized (1<<19) `DashMap`
   shards, which barely move. Stacking mimalloc on top of 040 would buy ~0.

The hypothesis ("a faster allocator captures much of the allocation cost")
is answered: it captures only ~5%, while 040 captures the lifecycle wholesale
(−17% ST, −69% MT System time). The allocation cost was the *number* of
allocations and their *teardown*, not the *allocator's* speed — so the arena,
not the allocator, was the right lever. Kept as a recorded negative result.
