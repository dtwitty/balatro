//! CEM Collector binary: plays games with seed pools and writes trajectories.
//!
//! This runs in a separate process from training to avoid memory leaks.
//! Key features:
//! - Fixed seed pools to normalize luck across trajectories
//! - Cached card embeddings for efficient rollouts
//! - Detailed action statistics logging

use balatro::config::ModelConfig;
use balatro::deepsets::DeepSetsModel;
use balatro::game::{BalatroMove, BalatroState, Outcome};
use balatro::hand_lut::{lookup_hand_type, HandType};
use balatro::low_level::CardSet;
use balatro::trajectory::{CEMStep, CEMTrajectory};
use burn::module::Module;
use burn::prelude::Backend;
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};
use burn::tensor::Tensor;
use clap::Parser;
use rand::RngCore;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use wyrand::WyRand;

type MyBackend = burn::backend::LibTorch;

#[derive(Parser, Debug)]
#[command(name = "cem_collector")]
#[command(about = "Collect game trajectories using CEM with seed pools")]
struct Args {
    /// Path to model file (without extension)
    #[arg(long)]
    model_path: PathBuf,

    /// Path to output trajectories file
    #[arg(long)]
    output_path: PathBuf,

    /// Number of distinct seeds to use
    #[arg(long, default_value_t = 32)]
    num_seeds: usize,

    /// Number of games per seed
    #[arg(long, default_value_t = 16)]
    games_per_seed: usize,

    /// Target score for games
    #[arg(long, default_value_t = 300)]
    target_score: u16,

    /// Model embedding dimension
    #[arg(long, default_value_t = 128)]
    embed_dim: usize,

    /// Model hidden size
    #[arg(long, default_value_t = 256)]
    hidden_size: usize,

    /// Initial hand size
    #[arg(long, default_value_t = 8)]
    initial_hand_size: u8,

    /// Initial hands
    #[arg(long, default_value_t = 4)]
    initial_hands: u8,

    /// Initial discards
    #[arg(long, default_value_t = 3)]
    initial_discards: u8,

    /// Softmax temperature for action sampling
    #[arg(long, default_value_t = 0.5)]
    temperature: f64,

    /// Base random seed (seeds will be base_seed + i)
    #[arg(long)]
    base_seed: u64,

    /// Device: cpu or mps
    #[arg(long, default_value = "mps")]
    device: String,

    /// Log per-seed breakdown
    #[arg(long, default_value_t = false)]
    log_seed_breakdown: bool,
}

/// Statistics collected during trajectory collection
#[derive(Default)]
struct CollectionStats {
    total_games: usize,
    wins: usize,
    total_score: u64,
    scores: Vec<u16>,
    total_steps: usize,
    total_plays: usize,
    total_discards: usize,
    hand_type_counts: HashMap<HandType, usize>,
    per_seed_wins: HashMap<u64, usize>,
    per_seed_games: HashMap<u64, usize>,
}

impl CollectionStats {
    fn record_trajectory(&mut self, traj: &CEMTrajectory) {
        self.total_games += 1;
        if traj.is_win() {
            self.wins += 1;
            *self.per_seed_wins.entry(traj.seed).or_insert(0) += 1;
        }
        *self.per_seed_games.entry(traj.seed).or_insert(0) += 1;
        
        self.total_score += traj.final_score as u64;
        self.scores.push(traj.final_score);
        self.total_steps += traj.len();

        for step in &traj.steps {
            match step.chosen_action() {
                BalatroMove::Play(cards) => {
                    self.total_plays += 1;
                    let hand_type = lookup_hand_type(cards);
                    *self.hand_type_counts.entry(hand_type).or_insert(0) += 1;
                }
                BalatroMove::Discard(_) => {
                    self.total_discards += 1;
                }
            }
        }
    }

    fn log_summary(&self) {
        let avg_score = self.total_score as f64 / self.total_games as f64;
        let min_score = self.scores.iter().copied().min().unwrap_or(0);
        let max_score = self.scores.iter().copied().max().unwrap_or(0);
        let score_std = {
            let variance: f64 = self.scores.iter()
                .map(|&s| (s as f64 - avg_score).powi(2))
                .sum::<f64>() / self.total_games as f64;
            variance.sqrt()
        };
        let avg_steps = self.total_steps as f64 / self.total_games as f64;
        let total_actions = self.total_plays + self.total_discards;
        let play_ratio = if total_actions > 0 {
            self.total_plays as f64 / total_actions as f64 * 100.0
        } else {
            0.0
        };

        eprintln!(
            "Results: {}/{} wins ({:.1}%), avg score: {:.1} (min={}, max={}, std={:.1})",
            self.wins,
            self.total_games,
            self.wins as f64 / self.total_games as f64 * 100.0,
            avg_score,
            min_score,
            max_score,
            score_std
        );
        eprintln!(
            "Actions: {:.1} steps/game, {:.1}% plays / {:.1}% discards",
            avg_steps,
            play_ratio,
            100.0 - play_ratio
        );

        // Print hand type distribution (sorted by frequency)
        let mut hand_types: Vec<_> = self.hand_type_counts.iter().collect();
        hand_types.sort_by(|a, b| b.1.cmp(a.1));
        let hand_type_str: String = hand_types
            .iter()
            .map(|(ht, count)| format!("{:?}={}", ht, count))
            .collect::<Vec<_>>()
            .join(", ");
        eprintln!("Hands played: {}", hand_type_str);
    }

    fn log_seed_breakdown(&self) {
        eprintln!("Per-seed breakdown:");
        let mut seeds: Vec<_> = self.per_seed_games.keys().collect();
        seeds.sort();
        for seed in seeds {
            let games = self.per_seed_games.get(seed).unwrap_or(&0);
            let wins = self.per_seed_wins.get(seed).unwrap_or(&0);
            let win_rate = if *games > 0 {
                *wins as f64 / *games as f64 * 100.0
            } else {
                0.0
            };
            eprintln!("  seed {}: {}/{} wins ({:.1}%)", seed, wins, games, win_rate);
        }
    }
}

/// An active game being collected
struct ActiveGame {
    state: BalatroState,
    trajectory: CEMTrajectory,
    rng: WyRand,
}

/// Collect multiple trajectories in parallel using batched inference.
/// 
/// This runs all games in lockstep, batching inference across all active games
/// at each step for much better GPU utilization.
fn collect_trajectories_batched<B: Backend>(
    initial_states: Vec<(BalatroState, u64, WyRand)>,
    model: &DeepSetsModel<B>,
    card_embeddings: &Tensor<B, 2>,
    device: &B::Device,
    temperature: f64,
) -> Vec<CEMTrajectory> {
    let total_games = initial_states.len();
    if total_games == 0 {
        return vec![];
    }
    
    // Initialize all active games
    let mut active_games: Vec<ActiveGame> = initial_states
        .into_iter()
        .map(|(state, seed, rng)| ActiveGame {
            trajectory: CEMTrajectory::new(state.target_score, seed),
            state,
            rng,
        })
        .collect();
    
    let mut finished_trajectories: Vec<CEMTrajectory> = Vec::with_capacity(total_games);
    
    // Run games in lockstep until all are finished
    while !active_games.is_empty() {
        // Separate finished and ongoing games
        let mut still_active = Vec::new();
        let mut need_inference = Vec::new();
        
        for mut game in active_games {
            if game.state.outcome() != Outcome::Undecided {
                // Game is finished
                game.trajectory.finalize(
                    game.state.score,
                    game.state.hands_left,
                    game.state.discards_left,
                );
                finished_trajectories.push(game.trajectory);
            } else {
                let legal_moves: Vec<BalatroMove> = game.state.legal_moves().collect();
                if legal_moves.is_empty() {
                    // No legal moves - finalize
                    game.trajectory.finalize(
                        game.state.score,
                        game.state.hands_left,
                        game.state.discards_left,
                    );
                    finished_trajectories.push(game.trajectory);
                } else {
                    need_inference.push((game, legal_moves));
                }
            }
        }
        
        if need_inference.is_empty() {
            break;
        }
        
        // Batch inference for all games that need it
        let states: Vec<&BalatroState> = need_inference.iter().map(|(g, _)| &g.state).collect();
        let actions_per_state: Vec<Vec<BalatroMove>> = need_inference.iter().map(|(_, a)| a.clone()).collect();
        
        let all_probs = model.batch_action_probabilities(
            card_embeddings,
            &states,
            &actions_per_state,
            temperature,
            device,
        );
        
        // Process each game with its probabilities
        for ((mut game, legal_moves), probs) in need_inference.into_iter().zip(all_probs) {
            // Sample action
            let action_idx = sample_from_distribution(&probs, &mut game.rng);
            
            // Record step
            game.trajectory.add_step(CEMStep {
                state: game.state.clone(),
                action_index: action_idx,
            });
            
            // Apply action
            let chosen_action = legal_moves[action_idx];
            game.state = game.state.apply_move(chosen_action, &mut game.rng);
            
            still_active.push(game);
        }
        
        active_games = still_active;
    }
    
    finished_trajectories
}

/// Sample an action index from a probability distribution
fn sample_from_distribution(probs: &[f32], rng: &mut WyRand) -> usize {
    let mut cumsum = 0.0;
    let r = (rng.next_u64() as f64) / (u64::MAX as f64);

    for (i, &p) in probs.iter().enumerate() {
        cumsum += p as f64;
        if r < cumsum {
            return i;
        }
    }

    probs.len() - 1
}

/// Create initial state for a game
fn create_initial_state(
    target_score: u16,
    initial_hand_size: u8,
    initial_hands: u8,
    initial_discards: u8,
    rng: &mut WyRand,
) -> BalatroState {
    let deck = CardSet::new_deck();
    let (hand, deck) = deck.draw_multiple(initial_hand_size as usize, rng).unwrap();

    BalatroState {
        target_score,
        score: 0,
        discards_left: initial_discards,
        hands_left: initial_hands,
        hand,
        deck,
    }
}

fn main() {
    let args = Args::parse();

    let device = match args.device.as_str() {
        "mps" => burn::backend::libtorch::LibTorchDevice::Mps,
        _ => burn::backend::libtorch::LibTorchDevice::Cpu,
    };

    let model_config = ModelConfig {
        embed_dim: args.embed_dim,
        hidden_size: args.hidden_size,
        ..Default::default()
    };

    // Load model
    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
    let model: DeepSetsModel<MyBackend> = model_config
        .init_deepsets(&device)
        .load_file(args.model_path.clone(), &recorder, &device)
        .expect("Failed to load model");

    let total_games = args.num_seeds * args.games_per_seed;
    eprintln!(
        "Loaded model from {:?}, collecting {} games ({} seeds × {} games/seed) at target {}",
        args.model_path, total_games, args.num_seeds, args.games_per_seed, args.target_score
    );

    // Cache card embeddings once for all games
    let card_embeddings = model.compute_all_card_embeddings(&device);
    eprintln!("Cached card embeddings");

    // Prepare all initial states upfront
    let mut initial_states: Vec<(BalatroState, u64, WyRand)> = Vec::with_capacity(total_games);
    let mut game_counter = 0u64;
    
    for seed_idx in 0..args.num_seeds {
        let game_seed = args.base_seed + seed_idx as u64;
        
        for _game_idx in 0..args.games_per_seed {
            // Each game within a seed uses the same deck shuffle seed
            let mut game_rng = WyRand::new(game_seed);
            
            let initial_state = create_initial_state(
                args.target_score,
                args.initial_hand_size,
                args.initial_hands,
                args.initial_discards,
                &mut game_rng,
            );

            // Use a different RNG for action sampling
            let action_rng = WyRand::new(args.base_seed.wrapping_add(game_counter * 1000));
            
            initial_states.push((initial_state, game_seed, action_rng));
            game_counter += 1;
        }
    }

    // Collect all trajectories using batched inference
    let trajectories = collect_trajectories_batched(
        initial_states,
        &model,
        &card_embeddings,
        &device,
        args.temperature,
    );
    
    // Compute statistics
    let mut stats = CollectionStats::default();
    for trajectory in &trajectories {
        stats.record_trajectory(trajectory);
    }
    eprintln!(" done");

    // Log statistics
    stats.log_summary();
    if args.log_seed_breakdown {
        stats.log_seed_breakdown();
    }

    // Serialize and write trajectories
    let encoded = bincode::serialize(&trajectories).expect("Failed to serialize trajectories");
    let mut file = File::create(&args.output_path).expect("Failed to create output file");
    file.write_all(&encoded).expect("Failed to write trajectories");

    eprintln!(
        "Wrote {} trajectories ({} bytes) to {:?}",
        trajectories.len(),
        encoded.len(),
        args.output_path
    );
}
