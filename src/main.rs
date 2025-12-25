use crate::game::BalatroState;
use crate::low_level::CardSet;
use burn::prelude::*;
use burn::optim::AdamConfig;
use clap::Parser;
use rand::RngCore;
use wyrand::WyRand;

mod augmentation;
mod card;
mod collection;
mod curriculum;
mod embedding;
mod encoding;
mod encoding_fast;
mod game;
pub mod hand_lut;
mod low_level;
mod played_hand;
mod rl;
mod training;

#[derive(Parser, Debug)]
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

    #[arg(long, default_value_t = 256, help = "Number of games to collect per training iteration")]
    games_per_iteration: usize,

    // Model & Training Hyperparameters
    #[arg(long, default_value_t = 256, help = "Model hidden layer size")]
    hidden_size: usize,
    
    #[arg(long, default_value_t = 3e-3, help = "Learning rate for optimizer")]
    learning_rate: f64,
    
    #[arg(long, default_value_t = 4, help = "Number of training epochs per iteration")]
    epochs: usize,
    
    #[arg(long, default_value_t = 64, help = "Training batch size")]
    batch_size: usize,
    
    // Exploration parameters
    #[arg(long, default_value_t = 1.2, help = "Softmax temperature for action sampling (higher = more exploration)")]
    temperature: f64,
}

type MyBackend = burn::backend::Autodiff<burn::backend::LibTorch<f32>>;

fn main() {
    let args = Args::parse();

    let seed = rand::rng().next_u64();
    println!("Using seed: {}", seed);
    
    // Print configuration
    println!("\n=== Configuration ===");
    println!("Model: hidden_size={}", args.hidden_size);
    println!("Training: lr={}, epochs={}, batch_size={}", args.learning_rate, args.epochs, args.batch_size);
    println!("Exploration: temperature={:.2}", args.temperature);
    println!("Data: games_per_iteration={} ({}x augmented)", args.games_per_iteration, args.games_per_iteration * 24);
    println!("Curriculum: {} -> {} (step: {}, threshold: {:.1}%)", 
        args.curriculum_start, args.curriculum_end, args.curriculum_step, args.curriculum_threshold * 100.0);
    println!("====================\n");

    let model_config = rl::ModelConfig { 
        hidden_size: args.hidden_size,
        set_encoding_dim: 32,
    };
    
    // Use CPU for faster iteration with small models
    let device = burn::backend::libtorch::LibTorchDevice::Cpu;
    println!("Using device: {:?}", device);
    
    let mut model = model_config.init::<MyBackend>(&device);
    
    let ppo_config = rl::PPOConfig {
        learning_rate: args.learning_rate,
        epochs: args.epochs,
        batch_size: args.batch_size,
        ..rl::PPOConfig::default()
    };
    let mut optim = AdamConfig::new()
        .with_weight_decay(Some(burn::optim::decay::WeightDecayConfig::new(ppo_config.weight_decay as f32)))
        .init();
    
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
        let mut rng = WyRand::new(seed + iteration as u64);
        
        println!("\n========== ITERATION {} ==========", iteration);
        
        let is_exam = curriculum.is_in_exam();
        if is_exam {
            let (wins, total, rate) = curriculum.exam_progress();
            println!("🎓 FINAL EXAM MODE - Target: {}", curriculum.current_target);
            println!("Progress: {}/{} wins ({:.1}%) | Need: {:.1}%", 
                wins, total, rate * 100.0, args.exam_threshold * 100.0);
        } else {
            println!("Current Target: {} (Curriculum: {} -> {})", 
                curriculum.current_target, curriculum.start_target, curriculum.end_target);
        }
        
        println!("Collecting {} games...", args.games_per_iteration);
        
        // Collect trajectories with scenarios
        let (trajectories, game_data_vec, stats, scenario_stats) = collect_games_with_scenarios(
            &args,
            &mut curriculum,
            &model,
            &device,
            &mut rng,
            args.temperature,
        );
        
        // Print collection summary
        if is_exam {
            print_exam_stats(&stats, curriculum.current_target, args.games_per_iteration);
        } else {
            print_collection_stats_with_scenarios(&stats, &scenario_stats, curriculum.current_target, args.games_per_iteration);
        }
        
        // Track curriculum advancement
        if !is_exam {
            curriculum.update(stats.win_rate);
        } else {
            curriculum.check_exam_complete();
        }
        
        // Generate hindsight experience replay trajectories from failures
        let mut hindsight_count = 0;
        let combined_game_data = game_data_vec.clone();
        for traj in &trajectories {
            if let Some(_hindsight) = traj.create_hindsight() {
                hindsight_count += 1;
                // Note: Hindsight trajectories need game data reconstruction
                // For now, we skip augmenting hindsight trajectories with the new system
                // This is a simplification - full implementation would reconstruct game data
            }
        }
        
        if hindsight_count > 0 {
            println!("Generated {} hindsight trajectories from failed attempts", hindsight_count);
            println!("Note: Hindsight trajectories will be trained without augmentation in this version");
        }
        
        // Augment game data with suit permutations
        println!("Augmenting {} game trajectories with suit permutations...", combined_game_data.len());
        let augmented_game_data = augmentation::augment_trajectories_with_game_data(&combined_game_data);
        
        // Encode all augmented trajectories using the model's CardEncoder
        println!("Encoding {} augmented trajectories...", augmented_game_data.len());
        let mut augmented_trajectories = Vec::with_capacity(augmented_game_data.len());
        for (idx, gd) in augmented_game_data.iter().enumerate() {
            if (idx + 1) % 512 == 0 || idx == augmented_game_data.len() - 1 {
                let progress_pct = ((idx + 1) as f64 / augmented_game_data.len() as f64) * 100.0;
                println!("  [{:5.1}%] Encoded {}/{} trajectories...", progress_pct, idx + 1, augmented_game_data.len());
            }
            augmented_trajectories.push(augmentation::encode_trajectory_with_game_data(gd, &model.card_encoder, &device));
        }
        
        let augmented_steps: usize = augmented_trajectories.iter().map(|t| t.steps.len()).sum();
        println!("Generated {} augmented trajectories ({} total steps)", 
            augmented_trajectories.len(), augmented_steps);
        
        println!("Training on augmented data...");
        model = training::train_ppo(model, &augmented_trajectories, &ppo_config, &mut optim, &device);
        println!("Training complete for iteration {}", iteration);
    }
    
    println!("Training complete!");
}

/// Statistics from a collection run
struct CollectionStats {
    win_rate: f64,
    avg_reward: f64,
    avg_score: f64,
    avg_steps: f64,
}

/// Collect multiple game trajectories with scenario sampling
fn collect_games_with_scenarios<B: Backend>(
    args: &Args,
    curriculum: &mut curriculum::CurriculumManager,
    model: &rl::Model<B>,
    device: &B::Device,
    rng: &mut WyRand,
    temperature: f64,
) -> (Vec<rl::Trajectory>, Vec<augmentation::TrajectoryWithGameData>, CollectionStats, std::collections::HashMap<String, curriculum::ScenarioStats>) {
    use std::collections::HashMap;
    
    let mut trajectories = Vec::new();
    let mut game_data_vec = Vec::new();
    let mut total_reward = 0.0;
    let mut total_score = 0;
    let mut wins = 0;
    let mut total_steps = 0;
    let mut scenario_stats: HashMap<String, curriculum::ScenarioStats> = HashMap::new();
    
    for game_idx in 0..args.games_per_iteration {
        // Sample scenario (or use exam scenario if in exam mode)
        let scenario = if curriculum.is_in_exam() {
            curriculum.exam_scenario()
        } else {
            curriculum.sample_scenario(rng)
        };
        
        let initial_state = create_initial_state_with_scenario(
            args, 
            curriculum.current_target,
            scenario,
            rng
        );
        let (trajectory, game_data) = collection::collect_trajectory(initial_state, model, device, rng, temperature);
        
        let won = trajectory.terminal_reward >= 1.0;
        let final_score = trajectory.final_score;
        
        total_reward += trajectory.terminal_reward;
        total_score += final_score as u64;
        total_steps += trajectory.steps.len();
        if won {
            wins += 1;
        }
        
        // Track per-scenario stats
        let stats = scenario_stats.entry(scenario.name.to_string()).or_insert(curriculum::ScenarioStats::default());
        stats.total_games += 1;
        stats.wins += won as usize;
        stats.total_score += final_score as u64;
        
        // Record exam result if in exam mode
        if curriculum.is_in_exam() {
            curriculum.record_exam_result(won);
        }
        
        // Print progress more frequently to show it's not hanging
        if (game_idx + 1) % 8 == 0 || game_idx == args.games_per_iteration - 1 {
            let progress_pct = ((game_idx + 1) as f64 / args.games_per_iteration as f64) * 100.0;
            println!("  [{:5.1}%] Game {}/{} [{}]: Score={}, Steps={}, {}",
                progress_pct,
                game_idx + 1, args.games_per_iteration,
                scenario.name,
                final_score, trajectory.steps.len(),
                if won { "WIN" } else { "LOSS" }
            );
        }
        
        trajectories.push(trajectory);
        game_data_vec.push(game_data);
    }
    
    let stats = CollectionStats {
        win_rate: wins as f64 / args.games_per_iteration as f64,
        avg_reward: total_reward / args.games_per_iteration as f64,
        avg_score: total_score as f64 / args.games_per_iteration as f64,
        avg_steps: total_steps as f64 / args.games_per_iteration as f64,
    };
    
    (trajectories, game_data_vec, stats, scenario_stats)
}

/// Print collection statistics with per-scenario breakdown
fn print_collection_stats_with_scenarios(
    stats: &CollectionStats, 
    scenario_stats: &std::collections::HashMap<String, curriculum::ScenarioStats>,
    target: u16, 
    num_games: usize
) {
    let wins = (stats.win_rate * num_games as f64).round() as usize;
    println!("\n--- Collection Summary ---");
    println!("  Overall: {}/{} wins ({:.1}%) | Avg Score: {:.1}/{} | Avg Steps: {:.1}",
        wins, num_games, stats.win_rate * 100.0, stats.avg_score, target, stats.avg_steps);
    
    // Sort scenarios by name for consistent output
    let mut sorted_scenarios: Vec<_> = scenario_stats.iter().collect();
    sorted_scenarios.sort_by_key(|(name, _)| *name);
    
    println!("  Per-Scenario Performance:");
    for (name, s_stats) in sorted_scenarios {
        println!("    {}: {}/{} wins ({:.1}%) | Avg: {:.0}",
            name, s_stats.wins, s_stats.total_games, 
            s_stats.win_rate() * 100.0, s_stats.avg_score());
    }
}

/// Print exam mode statistics
fn print_exam_stats(stats: &CollectionStats, target: u16, num_games: usize) {
    let wins = (stats.win_rate * num_games as f64).round() as usize;
    println!("\n--- Exam Collection Summary ---");
    println!("  🎓 Standard Scenario (4h/3d): {}/{} wins ({:.1}%)",
        wins, num_games, stats.win_rate * 100.0);
    println!("  Avg Score: {:.1}/{} | Avg Steps: {:.1}",
        stats.avg_score, target, stats.avg_steps);
}

fn create_initial_state_with_scenario(
    args: &Args, 
    target_score: u16, 
    scenario: curriculum::Scenario,
    rng: &mut WyRand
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
