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

    #[arg(long, default_value_t = 100, help = "Starting target score for curriculum")]
    curriculum_start: u16,
    
    #[arg(long, default_value_t = 1500, help = "Final target score for curriculum")]
    curriculum_end: u16,
    
    #[arg(long, default_value_t = 100, help = "Score increment for curriculum")]
    curriculum_step: u16,
    
    #[arg(long, default_value_t = 0.75, help = "Win rate threshold to advance curriculum (0.0-1.0)")]
    curriculum_threshold: f64,
    
    #[arg(long, default_value_t = 5, help = "Number of iterations to evaluate before advancing curriculum")]
    curriculum_eval_iters: usize,

    #[arg(long, default_value_t = 1000, help = "Number of training iterations")]
    iterations: usize,

    #[arg(long, default_value_t = 128, help = "Number of games to collect per training iteration")]
    games_per_iteration: usize,

    // Model & Training Hyperparameters
    #[arg(long, default_value_t = 128, help = "Model hidden layer size")]
    hidden_size: usize,
    
    #[arg(long, default_value_t = 1e-3, help = "Learning rate for optimizer")]
    learning_rate: f64,
    
    #[arg(long, default_value_t = 2, help = "Number of training epochs per iteration")]
    epochs: usize,
    
    #[arg(long, default_value_t = 32, help = "Training batch size")]
    batch_size: usize,
    
    // Exploration parameters
    #[arg(long, default_value_t = 1.5, help = "Softmax temperature for action sampling (higher = more exploration)")]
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

    let model_config = rl::ModelConfig { hidden_size: args.hidden_size };
    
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
    );
    
    for iteration in 0..args.iterations {
        let mut rng = WyRand::new(seed + iteration as u64);
        
        println!("\n========== ITERATION {} ==========", iteration);
        println!("Current Target: {} (Curriculum: {} -> {})", 
            curriculum.current_target, curriculum.start_target, curriculum.end_target);
        println!("Collecting {} games...", args.games_per_iteration);
        
        // Collect trajectories
        let (trajectories, stats) = collect_games(
            &args,
            curriculum.current_target,
            &model,
            &device,
            &mut rng,
            args.temperature,
        );
        
        // Print collection summary
        print_collection_stats(&stats, curriculum.current_target, args.games_per_iteration);
        
        // Track curriculum advancement
        curriculum.update(stats.win_rate);
        
        // Augment and train
        println!("\nAugmenting {} trajectories with suit permutations...", trajectories.len());
        let augmented_trajectories = augmentation::augment_trajectories(&trajectories);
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

/// Collect multiple game trajectories
fn collect_games<B: Backend>(
    args: &Args,
    target_score: u16,
    model: &rl::Model<B>,
    device: &B::Device,
    rng: &mut WyRand,
    temperature: f64,
) -> (Vec<rl::Trajectory>, CollectionStats) {
    let mut trajectories = Vec::new();
    let mut total_reward = 0.0;
    let mut total_score = 0;
    let mut wins = 0;
    let mut total_steps = 0;
    
    for game_idx in 0..args.games_per_iteration {
        let initial_state = create_initial_state(args, target_score, rng);
        let trajectory = collection::collect_trajectory(initial_state, model, device, rng, temperature);
        
        let won = trajectory.terminal_reward >= 1.0;
        let final_score = trajectory.final_score;
        
        total_reward += trajectory.terminal_reward;
        total_score += final_score as u64;
        total_steps += trajectory.steps.len();
        if won {
            wins += 1;
        }
        
        if (game_idx + 1) % 32 == 0 || game_idx == args.games_per_iteration - 1 {
            println!("  Game {}/{}: Score={}, Steps={}, {}",
                game_idx + 1, args.games_per_iteration,
                final_score, trajectory.steps.len(),
                if won { "WIN" } else { "LOSS" }
            );
        }
        
        trajectories.push(trajectory);
    }
    
    let stats = CollectionStats {
        win_rate: wins as f64 / args.games_per_iteration as f64,
        avg_reward: total_reward / args.games_per_iteration as f64,
        avg_score: total_score as f64 / args.games_per_iteration as f64,
        avg_steps: total_steps as f64 / args.games_per_iteration as f64,
    };
    
    (trajectories, stats)
}

/// Print collection statistics
fn print_collection_stats(stats: &CollectionStats, target: u16, num_games: usize) {
    let wins = (stats.win_rate * num_games as f64).round() as usize;
    println!("\n--- Collection Summary ---");
    println!("  Win Rate: {}/{} ({:.1}%)", wins, num_games, stats.win_rate * 100.0);
    println!("  Avg Reward: {:.4}", stats.avg_reward);
    println!("  Avg Score: {:.1}/{}", stats.avg_score, target);
    println!("  Avg Steps: {:.1}", stats.avg_steps);
}

fn create_initial_state(args: &Args, target_score: u16, rng: &mut WyRand) -> BalatroState {
    let deck = CardSet::new_deck();
    let (hand, deck) = deck
        .draw_multiple(args.initial_hand_size as usize, rng)
        .unwrap();

    BalatroState {
        target_score,
        score: 0,
        discards_left: args.initial_discards,
        hands_left: args.initial_hands,
        hand,
        deck,
    }
}
