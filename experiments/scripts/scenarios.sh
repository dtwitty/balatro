# Benchmark scenarios for balatro MCTS.
#
# Two layers:
#
#   S2 (per-call): time a single MCTS best_move() call on a deterministic
#       state. Run via the bench-step binary, wrapped by hyperfine. These
#       isolate the per-call cost from the rest of the game loop.
#
#   S1 (end-to-end): time a full game via the main balatro binary, wrapped
#       by hyperfine. The single S1 scenario is `game-mid`.
#
#   E1 (win rate): run play-many at three target scores. Reported as
#       wins/N with a 95% Wilson CI. The fixed sim budget (BUDGET_E1) was
#       chosen by a pilot sweep so the AI's win rate is informative at
#       every target (not 0%, not 100%) and the whole sweep fits well
#       inside 5 minutes on a modern laptop.

# --- S2 step-bench scenarios (bench-step binary) -----------------------------

# target=500 / sims=5000 — fastest path; isolates per-step cost when the
# search is shallow and the game is winnable quickly.
SCENARIO_step_easy="--target-score 500 --num-simulations 5000 --seed 1"

# target=1000 / sims=20000 — mid-depth search, exercising the tree more.
SCENARIO_step_mid="--target-score 1000 --num-simulations 20000 --seed 2"

# target=1200 / sims=50000 — deepest search; sensitive to per-sim overhead
# and to anything that affects the transposition cache.
SCENARIO_step_hard="--target-score 1200 --num-simulations 50000 --seed 3"

# --- S1 game scenario (main balatro binary) ----------------------------------

# Single full game at target=800. Captures whole-game costs (rebuild MCTS
# per turn, deal/discard logic, printing).
SCENARIO_game_mid="--target-score 800 --num-simulations 5000 --seed 4 --single-threaded"

# --- E1 win-rate scenario (play-many binary) ---------------------------------
#
# Three targets at the same sim budget and seed count. BUDGET_E1 was
# picked from a pilot sweep at N=100:
#   sims=5000 → target=500: 95%, target=1000: 14%, target=1200: 12%.
# Target=500 has headroom (regression signal); the harder targets have
# headroom in the other direction (improvement signal). At N=400 the
# Wilson 95% CI half-width is ~5 pp at p=0.5, narrower at the extremes.

BUDGET_E1_SIMS=5000
BUDGET_E1_SEEDS=400
E1_TARGETS=(500 1000 1200)

# --- E1 high-budget tier (e1-high) -----------------------------------------
#
# Higher sim budget for algorithm experiments that need the AI to be near its
# converged behavior (e.g., does an exploration strategy still help when each
# root move gets 200+ visits instead of ~25?). Costs ~6 min on its own —
# only run when an experiment is explicitly suspected to be sim-budget-bound.
BUDGET_E1_SIMS_HIGH=50000
BUDGET_E1_SEEDS_HIGH=200

# --- Defaults consumed by bench.sh -------------------------------------------

# Which S2 / S1 scenarios bench.sh runs when no list is given.
DEFAULT_SCENARIOS=(step-easy step-mid step-hard game-mid)
