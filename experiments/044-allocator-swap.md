# 044 — Swap the global allocator (mimalloc / jemalloc)

**Status**: proposed — not yet run
**Branch / worktree**: `exp/044-allocator-swap` at `experiments/wt/044-allocator-swap`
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

_(to be filled after running)_

| Scenario | baseline | mimalloc | jemalloc | Δ% best |
|---|---|---|---|---|
| t300  | | | | |
| t800  | | | | |
| t1200 | | | | |

## Verdict

_(to be filled after running)_
