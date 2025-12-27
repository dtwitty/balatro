//! Balatro PPO Training
//!
//! This program trains a neural network to play Balatro using PPO
//! (Proximal Policy Optimization) with curriculum learning.
//!
//! # Training Pipeline
//!
//! Each iteration follows these steps:
//! 1. **Collection**: Play games using current policy → GameTrajectory
//! 2. **Hindsight**: Generate hindsight experience from failures
//! 3. **Augmentation**: Apply suit permutations for data diversity
//! 4. **Encoding**: Convert game data to tensor format → EncodedTrajectory
//! 5. **Training**: Update policy using PPO

use crate::game::BalatroState;
use crate::low_level::CardSet;
use crate::trajectory::GameTrajectory;
use burn::module::AutodiffModule;
use burn::optim::AdamConfig;
use burn::prelude::*;
use clap::Parser;
use rand::RngCore;
use sysinfo::{Pid, System};
use wyrand::WyRand;

fn get_memory_mb() -> f64 {
    let mut sys = System::new();
    let pid = Pid::from_u32(std::process::id());
    sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    if let Some(process) = sys.process(pid) {
        process.memory() as f64 / 1024.0 / 1024.0
    } else {
        0.0
    }
}

mod augmentation;
mod card;
mod collection;
mod curriculum;
mod embedding;
mod encoding;
mod game;
pub mod hand_lut;
mod low_level;
mod played_hand;
mod rl;
mod trajectory;
mod training;

#[derive(Parser, Debug, Clone)]
#[command(name = "balatro")]
#[command(about = "PPO Training for Balatro", long_about = None)]
struct Args {
    #[arg(long, default_value_t = 300, help = "Target score to win")]
    target_score: u16,

    #[arg(long, default_value_t = 8, help = "Initial number of cards in hand")]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4, help = "Initial number of hands allowed")]
    initial_hands: u8,

    #[arg(long, default_value_t = 3, help = "Initial number of discards allowed")]
    initial_discards: u8,

    #[arg(long, default_value_t = 300, help = "Starting target score for curriculum")]
    curriculum_start: u16,
    
    #[arg(long, default_value_t = 1500, help = "Final target score for curriculum")]
    curriculum_end: u16,
    
    #[arg(long, default_value_t = 100, help = "Score increment for curriculum")]
    curriculum_step: u16,
    
    #[arg(long, default_value_t = 0.75, help = "Win rate threshold to advance curriculum (0.0-1.0)")]
    curriculum_threshold: f64,
    
    #[arg(long, default_value_t = 5, help = "Number of iterations to evaluate before advancing curriculum")]
    curriculum_eval_iters: usize,
    
    #[arg(long, default_value_t = 50, help = "Number of standard games in final exam")]
    exam_games: usize,
    
    #[arg(long, default_value_t = 0.80, help = "Win rate required to pass final exam (0.0-1.0)")]
    exam_threshold: f64,

    #[arg(long, default_value_t = 1000, help = "Number of training iterations")]
    iterations: usize,

    #[arg(long, default_value_t = 128, help = "Number of games to collect per training iteration")]
    games_per_iteration: usize,

    // Model & Training Hyperparameters
    #[arg(long, default_value_t = 256, help = "Model hidden layer size")]
    hidden_size: usize,
    
    #[arg(long, default_value_t = 1e-3, help = "Learning rate for optimizer")]
    learning_rate: f64,
    
    #[arg(long, default_value_t = 4, help = "Number of training epochs per iteration")]
    epochs: usize,

    #[arg(long, default_value_t = 64, help = "Training batch size")]
    batch_size: usize,
    
    #[arg(long, default_value_t = true, help = "Enable suit augmentation (6x data, slower)")]
    augmentation: bool,

    // Exploration parameters
    #[arg(long, default_value_t = 1.0, help = "Softmax temperature for action sampling (higher = more exploration)")]
    temperature: f64,
}

type MyBackend = burn::backend::Autodiff<burn::backend::NdArray>;

fn main() {
    let args = Args::parse();

    let seed = rand::rng().next_u64();
    println!("Using seed: {}", seed);
    
    // Print configuration
    println!("\n=== Configuration ===");
    println!("Model: hidden_size={}", args.hidden_size);
    println!("Training: lr={}, epochs={}, batch_size={}", args.learning_rate, args.epochs, args.batch_size);
    println!("Exploration: temperature={:.2}", args.temperature);
    println!("Data: games_per_iteration={} (augmentation={}, with hindsight)", args.games_per_iteration, if args.augmentation { "6x" } else { "off" });
    println!("Curriculum: {} -> {} (step: {}, threshold: {:.1}%)", 
        args.curriculum_start, args.curriculum_end, args.curriculum_step, args.curriculum_threshold * 100.0);
    println!("====================\n");

    let model_config = rl::ModelConfig { 
        hidden_size: args.hidden_size,
    };
    
    // Use NdArray backend (pure Rust)
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;
    println!("Using NdArray backend (CPU)");
    
    let mut model = model_config.init::<MyBackend>(&device);
    
    let ppo_config = rl::PPOConfig {
        learning_rate: args.learning_rate,
        epochs: args.epochs,
        batch_size: args.batch_size,
        ..rl::PPOConfig::default()
    };
    let optim_config = AdamConfig::new()
        .with_weight_decay(Some(burn::optim::decay::WeightDecayConfig::new(ppo_config.weight_decay as f32)));
    
    println!("Starting PPO training with curriculum learning...");
    
    // Initialize curriculum manager
    let mut curriculum = curriculum::CurriculumManager::new(
        args.curriculum_start,
        args.curriculum_end,
        args.curriculum_step,
        args.curriculum_threshold,
        args.curriculum_eval_iters,
        args.exam_games,
        args.exam_threshold,
    );
    
    for iteration in 0..args.iterations {
        use std::time::Instant;
        let iter_start = Instant::now();
        let mut rng = WyRand::new(seed + iteration as u64);

        // Fresh optimizer each iteration to avoid memory accumulation
        let mut optim = optim_config.clone().init();

        println!("\n========== ITERATION {} ==========", iteration);
        print_curriculum_status(&curriculum, &args);

        // =====================================================================
        // STEP 1: COLLECT GAME TRAJECTORIES
        // =====================================================================
        let collection_start = Instant::now();
        let (trajectories, stats, scenario_stats) = collect_games(
            &args,
            &mut curriculum,
            &model,
            &device,
            &mut rng,
        );
        let collection_time = collection_start.elapsed();

        // Print and update curriculum
        print_collection_stats(&stats, &scenario_stats, &curriculum, &args);
        update_curriculum(&mut curriculum, &stats);

        // =====================================================================
        // STEP 2: GENERATE HINDSIGHT EXPERIENCE
        // =====================================================================
        let hindsight = augmentation::generate_hindsight_trajectories(&trajectories);
        let hindsight_count = hindsight.len();

        // Combine original + hindsight
        let mut all_trajectories = trajectories;
        all_trajectories.extend(hindsight);

        // =====================================================================
        // STEP 3: AUGMENT WITH SUIT PERMUTATIONS
        // =====================================================================
        let augmented = if args.augmentation {
            augmentation::augment_trajectories(&all_trajectories)
        } else {
            all_trajectories
        };

        // =====================================================================
        // STEP 4: ENCODE FOR NEURAL NETWORK
        // =====================================================================
        let encoding_start = Instant::now();
        let inference_encoder = model.card_encoder.valid();
        let encoded = augmentation::encode_trajectories(&augmented, &inference_encoder, &device);
        let encoding_time = encoding_start.elapsed();

        let total_steps: usize = encoded.iter().map(|t| t.steps.len()).sum();

        // =====================================================================
        // STEP 5: TRAIN WITH PPO
        // =====================================================================
        let training_start = Instant::now();
        let (trained_model, train_info) = training::train_ppo(
            model,
            &encoded,
            &ppo_config,
            &model_config,
            &mut optim,
            &device,
        );
        let training_time = training_start.elapsed();

        // Detach model to prevent memory accumulation
        let model_record = trained_model.into_record();
        model = model_config.init::<MyBackend>(&device).load_record(model_record);

        // =====================================================================
        // SUMMARY
        // =====================================================================
        let total_time = iter_start.elapsed();
        println!("\n--- Iteration {} Summary ---", iteration);
        println!(
            "  Data: {} games + {} hindsight → {} augmented ({} steps)",
            stats.num_games, hindsight_count, encoded.len(), total_steps
        );
        println!(
            "  Timing: Collect={:.2}s | Encode={:.2}s | Train={:.2}s | Total={:.2}s",
            collection_time.as_secs_f32(),
            encoding_time.as_secs_f32(),
            training_time.as_secs_f32(),
            total_time.as_secs_f32()
        );
        println!(
            "  Training: Policy={:.4} | Value={:.4} | KL={:.6} | Entropy={:.3} | Clip={:.1}%",
            train_info.policy_loss,
            train_info.value_loss,
            train_info.kl_divergence,
            train_info.entropy,
            train_info.clip_fraction * 100.0
        );
    }

    println!("\nTraining complete!");
}

// ============================================================================
// Collection Statistics
// ============================================================================

/// Statistics from a collection run
struct CollectionStats {
    num_games: usize,
    wins: usize,
    total_score: u64,
    total_steps: usize,
}

impl CollectionStats {
    fn win_rate(&self) -> f64 {
        self.wins as f64 / self.num_games as f64
    }

    fn avg_score(&self) -> f64 {
        self.total_score as f64 / self.num_games as f64
    }

    fn avg_steps(&self) -> f64 {
        self.total_steps as f64 / self.num_games as f64
    }
}

// ============================================================================
// Game Collection
// ============================================================================

/// Collect game trajectories using the current policy.
fn collect_games<B: burn::tensor::backend::AutodiffBackend>(
    args: &Args,
    curriculum: &mut curriculum::CurriculumManager,
    model: &rl::Model<B>,
    device: &B::Device,
    rng: &mut WyRand,
) -> (
    Vec<GameTrajectory>,
    CollectionStats,
    std::collections::HashMap<String, curriculum::ScenarioStats>,
) {
    use std::collections::HashMap;

    let is_exam = curriculum.is_in_exam();
    let current_target = curriculum.current_target;

    // Sample scenarios for each game
    let scenarios: Vec<_> = (0..args.games_per_iteration)
        .map(|_| {
            if is_exam {
                curriculum.exam_scenario()
            } else {
                curriculum.sample_scenario(rng)
            }
        })
        .collect();

    println!("  Collecting {} games...", scenarios.len());

    // Use inference model (no autodiff) to avoid memory accumulation
    let inference_model = model.valid();

    let mut trajectories = Vec::with_capacity(args.games_per_iteration);
    let mut stats = CollectionStats {
        num_games: 0,
        wins: 0,
        total_score: 0,
        total_steps: 0,
    };
    let mut scenario_stats: HashMap<String, curriculum::ScenarioStats> = HashMap::new();

    for (i, scenario) in scenarios.into_iter().enumerate() {
        let initial_state = create_initial_state(&args, current_target, scenario, rng);

        let trajectory = collection::collect_trajectory(
            initial_state,
            &inference_model,
            device,
            rng,
            args.temperature,
        );

        let won = trajectory.is_win();
        let final_score = trajectory.final_score;

        // Update stats
        stats.num_games += 1;
        stats.wins += won as usize;
        stats.total_score += final_score as u64;
        stats.total_steps += trajectory.len();

        // Track per-scenario stats
        let s_stats = scenario_stats
            .entry(scenario.name.to_string())
            .or_default();
        s_stats.total_games += 1;
        s_stats.wins += won as usize;
        s_stats.total_score += final_score as u64;

        // Record exam result if applicable
        if is_exam {
            curriculum.record_exam_result(won);
        }

        trajectories.push(trajectory);

        // Progress indicator
        if (i + 1) % (args.games_per_iteration / 4).max(1) == 0 {
            print!(".");
            std::io::Write::flush(&mut std::io::stdout()).unwrap();
        }
    }
    println!(" done");

    (trajectories, stats, scenario_stats)
}

// ============================================================================
// Output Helpers
// ============================================================================

fn print_curriculum_status(curriculum: &curriculum::CurriculumManager, args: &Args) {
    println!("  [MEM] {:.1} MB", get_memory_mb());

    if curriculum.is_in_exam() {
        let (wins, total, rate) = curriculum.exam_progress();
        println!(
            "  🎓 EXAM MODE - Target: {} | Progress: {}/{} ({:.1}%) | Need: {:.1}%",
            curriculum.current_target,
            wins,
            total,
            rate * 100.0,
            args.exam_threshold * 100.0
        );
    } else {
        println!(
            "  Target: {} (Curriculum: {} → {})",
            curriculum.current_target, curriculum.start_target, curriculum.end_target
        );
    }
}

fn print_collection_stats(
    stats: &CollectionStats,
    scenario_stats: &std::collections::HashMap<String, curriculum::ScenarioStats>,
    curriculum: &curriculum::CurriculumManager,
    _args: &Args,
) {
    println!(
        "  Results: {}/{} wins ({:.1}%) | Avg: {:.1}/{} | Steps: {:.1}",
        stats.wins,
        stats.num_games,
        stats.win_rate() * 100.0,
        stats.avg_score(),
        curriculum.current_target,
        stats.avg_steps()
    );

    // Per-scenario breakdown (sorted)
    let mut sorted: Vec<_> = scenario_stats.iter().collect();
    sorted.sort_by_key(|(name, _)| *name);

    for (name, s) in sorted {
        println!(
            "    {}: {}/{} ({:.0}%)",
            name,
            s.wins,
            s.total_games,
            s.win_rate() * 100.0
        );
    }
}

fn update_curriculum(curriculum: &mut curriculum::CurriculumManager, stats: &CollectionStats) {
    if curriculum.is_in_exam() {
        curriculum.check_exam_complete();
    } else {
        curriculum.update(stats.win_rate());
    }
}

// ============================================================================
// Game Setup
// ============================================================================

fn create_initial_state(
    args: &Args,
    target_score: u16,
    scenario: curriculum::Scenario,
    rng: &mut WyRand,
) -> BalatroState {
    let deck = CardSet::new_deck();
    let (hand, deck) = deck
        .draw_multiple(args.initial_hand_size as usize, rng)
        .unwrap();

    BalatroState {
        target_score,
        score: 0,
        discards_left: scenario.discards,
        hands_left: scenario.hands,
        hand,
        deck,
    }
}
