# Benchmark scenarios for balatro MCTS.
#
# Each `SCENARIO_<name>` variable holds the CLI args appended to the balatro
# binary. They all use --seed to make wall-clock time depend only on the
# work done, not on the realized game tree, and --single-threaded to remove
# rayon scheduling noise from microbenchmarks. Experiments that change
# parallelism should add their own scenarios.

# Small, fast — useful as a smoke test and for fast iteration on hot-path
# changes. Runs ~6 turns of MCTS in <1 second on a modern laptop.
SCENARIO_small="--target-score 300 --num-simulations 5000 --seed 1 --single-threaded"

# Mid-size — primary gate. ~6 turns, larger sim count, exercises the tree
# and transposition cache more.
SCENARIO_mid="--target-score 800 --num-simulations 50000 --seed 2 --single-threaded"

# Stress — heavy per-turn search; surfaces gains that only matter at scale.
SCENARIO_heavy="--target-score 1500 --num-simulations 200000 --seed 3 --single-threaded"

DEFAULT_SCENARIOS=(small mid heavy)
