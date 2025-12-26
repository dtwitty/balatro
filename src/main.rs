use crate::game::BalatroState;
use crate::low_level::CardSet;
use burn::prelude::*;
use burn::optim::AdamConfig;
use burn::module::AutodiffModule;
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

type MyBackend = burn::backend::Autodiff<burn::backend::LibTorch>;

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
    
    // Use Metal (Apple GPU) device for LibTorch backend
    let device = burn::backend::libtorch::LibTorchDevice::Mps;
    println!("Using LibTorch backend with Metal (MPS) GPU");
    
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
        use std::time::Instant;
        let iter_start = Instant::now();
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
        
        // === STAGE 1: COLLECTION ===
        let collection_start = Instant::now();
        
        // Collect trajectories with scenarios
        let (_trajectories, game_data_vec, stats, scenario_stats) = collect_games_with_scenarios(
            &args,
            &mut curriculum,
            &model,
            &device,
            &mut rng,
            args.temperature,
        );
        
        let collection_time = collection_start.elapsed();
        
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
        
        // === STAGE 2: HINDSIGHT & ENCODING ===
        let processing_start = Instant::now();
        
        // Generate hindsight experience replay trajectories from failures
        let mut combined_game_data = game_data_vec.clone();
        let mut hindsight_count = 0;
        
        for game_data in &game_data_vec {
            if let Some(hindsight) = game_data.create_hindsight() {
                combined_game_data.push(hindsight);
                hindsight_count += 1;
            }
        }
        
        // Conditionally apply augmentation
        let augmented_game_data = if args.augmentation {
            augmentation::augment_trajectories_with_game_data(&combined_game_data)
        } else {
            combined_game_data
        };
        
        // Encode all trajectories
        let augmented_trajectories = augmentation::encode_trajectories_batch(&augmented_game_data, &model.card_encoder, &device);
        
        let augmented_steps: usize = augmented_trajectories.iter().map(|t| t.steps.len()).sum();
        let processing_time = processing_start.elapsed();
        
        // === STAGE 3: TRAINING ===
        let training_start = Instant::now();
        let (trained_model, train_info) = training::train_ppo(model, &augmented_trajectories, &ppo_config, &mut optim, &device);
        
        // Detach model to clear autodiff graph and prevent memory accumulation
        // Convert to record (weights only) and reload into fresh model
        let model_record = trained_model.into_record();
        model = model_config.init::<MyBackend>(&device).load_record(model_record);
        
        let training_time = training_start.elapsed();
        
        let total_time = iter_start.elapsed();
        
        // === SUMMARY ===
        println!("\n--- Iteration {} Summary ---", iteration);
        println!("  Data: {} trajectories + {} hindsight = {} total ({} steps)", 
            game_data_vec.len(), hindsight_count, augmented_trajectories.len(), augmented_steps);
        println!("  Timing: Collection={:.2}s | Encoding={:.2}s | Training={:.2}s | Total={:.2}s",
            collection_time.as_secs_f32(), processing_time.as_secs_f32(), 
            training_time.as_secs_f32(), total_time.as_secs_f32());
        println!("  Training: Policy Loss={:.4}, Value Loss={:.4}, KL={:.6}, Entropy={:.3}, Clip={:.1}%",
            train_info.policy_loss, train_info.value_loss, train_info.kl_divergence,
            train_info.entropy, train_info.clip_fraction * 100.0);
    }
    
    println!("Training complete!");
}

/// Statistics from a collection run
struct CollectionStats {
    win_rate: f64,
    _avg_reward: f32,
    avg_score: f64,
    avg_steps: f64,
}

/// Collect multiple game trajectories with scenario sampling (parallelized)
fn collect_games_with_scenarios<B: burn::tensor::backend::AutodiffBackend>(
    args: &Args,
    curriculum: &mut curriculum::CurriculumManager,
    model: &rl::Model<B>,
    device: &B::Device,
    rng: &mut WyRand,
    temperature: f64,
) -> (Vec<rl::Trajectory>, Vec<augmentation::TrajectoryWithGameData>, CollectionStats, std::collections::HashMap<String, curriculum::ScenarioStats>) {
    use std::collections::HashMap;
    
    let is_exam = curriculum.is_in_exam();
    let current_target = curriculum.current_target;
    
    // Pre-sample all scenarios (can't do this in parallel due to RNG)
    let scenarios: Vec<_> = (0..args.games_per_iteration)
        .map(|_| {
            if is_exam {
                curriculum.exam_scenario()
            } else {
                curriculum.sample_scenario(rng)
            }
        })
        .collect();
    
    // Parallel game collection using thread pool
    // With GPU backend, use all available cores for collection
    let max_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let num_threads = max_threads.min(scenarios.len());
    let chunk_size = (scenarios.len() + num_threads - 1) / num_threads;
    
    println!("  Starting parallel collection: {} threads, ~{} games per thread", num_threads, chunk_size);
    
    // Convert to inference model (inner backend, no autodiff) to avoid memory accumulation
    let inference_model = model.valid();
    
    let results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = scenarios
            .chunks(chunk_size)
            .enumerate()
            .map(|(thread_id, scenario_chunk)| {
                let scenario_chunk = scenario_chunk.to_vec();
                let num_games = scenario_chunk.len();
                
                // Clone inference model for this thread
                let thread_model = inference_model.clone();
                let thread_device = device.clone();
                let args_clone = args.clone();
                
                s.spawn(move || {
                    let thread_start = std::time::Instant::now();
                    let mut thread_results = Vec::new();
                    let mut thread_rng = WyRand::new(rand::rng().next_u64());
                    
                    for scenario in scenario_chunk {
                        let initial_state = create_initial_state_with_scenario(
                            &args_clone,
                            current_target,
                            scenario.clone(),
                            &mut thread_rng
                        );
                        
                        let (trajectory, game_data) = collection::collect_trajectory(
                            initial_state,
                            &thread_model,
                            &thread_device,
                            &mut thread_rng,
                            temperature
                        );
                        
                        let won = trajectory.terminal_reward >= 1.0;
                        let final_score = trajectory.final_score;
                        
                        thread_results.push((trajectory, game_data, won, final_score, scenario.name.to_string()));
                    }
                    
                    let thread_time = thread_start.elapsed();
                    println!("    [Thread {}] Completed {} games in {:.2}s ({:.2}s/game)", 
                        thread_id, num_games, thread_time.as_secs_f32(), 
                        thread_time.as_secs_f32() / num_games as f32);
                    
                    thread_results
                })
            })
            .collect();
        
        handles.into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    
    // Aggregate results
    let mut trajectories = Vec::new();
    let mut game_data_vec = Vec::new();
    let mut total_reward = 0.0;
    let mut total_score = 0;
    let mut wins = 0;
    let mut total_steps = 0;
    let mut scenario_stats: HashMap<String, curriculum::ScenarioStats> = HashMap::new();
    
    for (trajectory, game_data, won, final_score, scenario_name) in results {
        total_reward += trajectory.terminal_reward;
        total_score += final_score as u64;
        total_steps += trajectory.steps.len();
        if won {
            wins += 1;
        }
        
        // Track per-scenario stats
        let stats = scenario_stats.entry(scenario_name).or_insert(curriculum::ScenarioStats::default());
        stats.total_games += 1;
        stats.wins += won as usize;
        stats.total_score += final_score as u64;
        
        // Record exam result if in exam mode
        if is_exam {
            curriculum.record_exam_result(won);
        }
        
        trajectories.push(trajectory);
        game_data_vec.push(game_data);
    }
    
    // Print summary after parallel collection
    println!("  [100.0%] Collected {} games in parallel", args.games_per_iteration);
    
    let stats = CollectionStats {
        win_rate: wins as f64 / args.games_per_iteration as f64,
        _avg_reward: total_reward / args.games_per_iteration as f32,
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
