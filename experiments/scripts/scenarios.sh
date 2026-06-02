# Benchmark scenarios for balatro MCTS at the 200K-sim production budget.
#
# All three scenarios share the same sim budget (200 000). The user-facing
# variation is the game configuration (target, hands, discards) — this is
# what changes the search shape and difficulty in practice.
#
# Two layers:
#
#   S2 (per-call): time a single MCTS best_move() call on a deterministic
#       state. Run via the bench-step binary, wrapped by hyperfine. These
#       isolate the per-call cost from the rest of the game loop.
#
#   E1 (win rate): run play-many with the same game configuration. Both
#       MCTS calls (S2) and play-many (E1) use MULTI-THREADED MCTS — that
#       matches production assist-like usage and makes the S2 wall-clock
#       directly relate to per-move time in real play.
#
# S1 (full-game wall-clock) was dropped: at 200K sims the full game is
# just N × S2, which adds no signal over the per-call measurement.

# Common: 200K sims per MCTS call.
BUDGET_SIMS=200000

# --- S2 step-bench scenarios (bench-step binary) -----------------------------

# t300 — target=300, hands=1, discards=3. Tiny game (≤ 1 play, ≤ 3 discards),
# but the per-call search still expands a substantial transposition tree at
# 200K sims. Stresses the discard-bound search where the play branch is
# effectively decided.
SCENARIO_t300="--target-score 300 --hands-left 1 --discards-left 3 --num-simulations $BUDGET_SIMS --seed 1"

# t800 — target=800, hands=4, discards=3. Mid-difficulty production-like
# game. Standard hand budget; a representative state that exercises both
# Play and Discard branches.
SCENARIO_t800="--target-score 800 --hands-left 4 --discards-left 3 --num-simulations $BUDGET_SIMS --seed 2"

# t1200 — target=1200, hands=4, discards=4. Hard target with the extra
# discard. Largest search space; the regime where parallel info-sharing
# strategies show the biggest strength gap.
SCENARIO_t1200="--target-score 1200 --hands-left 4 --discards-left 4 --num-simulations $BUDGET_SIMS --seed 3"

# --- E1 win-rate configurations (play-many binary) ---------------------------
#
# Each entry is a parallel set of flags matching the S2 scenarios. Used by
# bench.sh's `e1` action.

E1_CONFIGS=(
  "t300:--target-score 300 --initial-hands 1 --initial-discards 3"
  "t800:--target-score 800 --initial-hands 4 --initial-discards 3"
  "t1200:--target-score 1200 --initial-hands 4 --initial-discards 4"
)

BUDGET_E1_SIMS=$BUDGET_SIMS
BUDGET_E1_SEEDS=100

# --- Defaults consumed by bench.sh -------------------------------------------

DEFAULT_SCENARIOS=(t300 t800 t1200)
