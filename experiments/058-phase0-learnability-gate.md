# 058 Phase 0 — ExIt learnability gate (how good must the net be?)

**Status**: **RUNNING / draft.** The cheap go/no-go before building the ExIt
pipeline (see [058 plan](058-exit-policy-prior.md)). 057 proved a *perfect* prior
(a live 800K teacher search/decision) adds **+10.8pp @ 200K sims (p<0.01)**. The one
open risk — the thing that killed [033](033-puct-distilled-policy.md) — is **target
learnability**: a real net is an *approximation*, so how good must it be before the
lift is worth having? Phase 0 measures that **without training anything**, by using
a weaker *search* as a stand-in for a weaker *net*.

## Method — two composable curves over a shared "prior-source budget" grid

A search at budget `b` is a proxy for "a net whose ranking is as good as a b-sim
search." Why a weaker search and not the draft's random top-1 corruption: a
low-budget search degrades the way a learned net does — it smears mass toward
plausible-but-wrong moves with *structured* error — and it can be scored on the exact
NDCG@5 metric 033 reported. Random argmax corruption would model an error mode no net
has.

1. **Fidelity calibration** (`prior-fidelity`, x-axis). For each `b`, how close is a
   b-sim search's root visit distribution to a strong **800K reference**, in offline
   ranking metrics (top-1, NDCG@5, KL)? Places each proxy — and 033's real net — on a
   fidelity axis. N=240 positions (120 games × 2 reservoir-sampled decisions, gen=50K).
2. **Lift sweep** (`policy-headroom`, y-axis). For each `b`, feed that search's
   (sharpened) visit dist as the root PUCT prior (c_puct=8, temp=2, FPU=parent-Q) to a
   **weak=200K** search and measure full-game win-rate vs plain UCB1. N=100/point.
   Anchors from 057: uniform prior (no info) → structural floor; 800K prior → +10.8pp.

Compose → **lift vs net-fidelity**; read the realized lift at 033's achieved fidelity.

All runs: t1200, half power (7 threads), single-thread MCTS + parallel paired games,
greedy rollout on. Logs under `data/058/`.

## Result 1 — fidelity calibration (N=240, vs 800K reference)

| proxy budget | top-1 | top-5 overlap | **NDCG@5** | KL(cand‖ref) |
|---|---|---|---|---|
| 5K | 0.129 | 0.208 | 0.286 | 1.083 |
| 10K | 0.196 | 0.275 | 0.368 | 0.968 |
| 20K | 0.300 | 0.346 | 0.480 | 0.824 |
| 40K | 0.379 | 0.436 | 0.575 | 0.671 |
| 80K | 0.467 | 0.505 | 0.651 | 0.488 |
| 200K | 0.575 | 0.592 | **0.743** | 0.252 |

NDCG@5 is cleanly monotone in budget. **033's net (NDCG@5 0.74) ≈ a 200K-sim search's
ranking quality** — it was *not* a weak model. (Nuance: 033's *top-1* was only 0.27 ≈
a ~20K search; its top-5 *set* was 200K-quality but its exact argmax was poor — a net
can be inconsistent across the two metrics.)

## Result 2 — lift sweep (N=100/point; A and B_flat shared across rows)

| proxy budget | ≈NDCG@5 | A (UCB1) | B_sharp (prior) | **total lift** | learned χ² |
|---|---|---|---|---|---|
| 10K | 0.37 | 0.440 | 0.490 | +5.0pp | 2.12 |
| 40K | 0.575 | 0.440 | 0.500 | +6.0pp | 2.72 |
| 80K | 0.651 | 0.440 | 0.430 | −1.0pp | 0.00 |
| 200K | 0.743 | 0.440 | 0.460 | +2.0pp | 0.50 |
| *(uniform, 057)* | ~0 | — | — | *−1.7pp (structural floor)* | — |
| **800K (057)** | **~1.0** | **0.425** | **0.517** | **+10.8pp** | **7.58 (p<0.01)** |

(weak=200K ⇒ the *structural* component is ≈0 every row: B_flat ≈ A, so the printed
"learned" χ² [B_sharp vs B_flat] is effectively the total-lift significance test.)

**Shape of the curve.** A and B_flat are byte-identical across rows (paired seeds), so
only the sharpened-prior quality varies. Every sub-perfect prior (NDCG 0.37–0.74) lands
in a **flat, noisy band** B_sharp ≈ 0.43–0.50 (≈ +3pp over A=0.44, none individually
significant at N=100), while **only the near-perfect 800K prior breaks clearly above**
(0.517, +10.8pp, p<0.01). The lift is **steep near perfect fidelity, flat-and-small
below it.**

**Power limit.** Detecting a ~+3pp win-rate effect via McNemar needs N≈800–2000 (large
per-game variance), so the mid-fidelity points cannot be brute-forced to significance.
(The N=300 tightening run was cut short when we proceeded to build ExIt; the qualitative
shape — steep near perfect, flat-small below — is the takeaway.)

## Gate verdict — CONFIRMED by the round-1 E1 (see 058 round-1 results)

The gate said: a useful lift needs **high fidelity** (the curve is steep near perfect
and ≤ a few pp at NDCG ≤ 0.74). Round-1 ExIt then **confirmed this end-to-end**: a real
learned net at **NDCG 0.65** gave **+0.0pp at 200K** (E1, N=200) and *underperformed a
uniform prior by ~5.6pp at 20K* — exactly the "flat/≤0 below high fidelity" prediction.
So the gate's caution was right, and the open question it deferred ("can a *learnable*
net reach the fidelity where info turns positive?") is now the whole game. Hence the
**full fidelity push** (800K-teacher labels + many more positions) underway.

## Tooling (this branch)

- `src/bin/prior-fidelity.rs` (new): per-position top-1 / top-5 / NDCG@5 / KL of each
  candidate budget's visit dist vs an 800K reference; reservoir-samples positions from
  seeded games; streaming, killable.
- `src/bin/policy-headroom.rs` (057): reused unchanged for the lift sweep.
- `experiments/scripts/058_phase0_lift.sh`: lift sweep driver. Calibration launched
  ad hoc (`--budgets 5000,…,200000`). Logs under `data/058/`.
