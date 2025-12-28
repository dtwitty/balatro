//! Balatro Training Orchestrator
//!
//! This program orchestrates CEM (Cross-Entropy Method) training by spawning
//! separate processes for collection and training. This architecture prevents
//! memory leaks from autodiff graph accumulation by isolating each phase.
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────┐     trajectories.bin      ┌─────────────────┐
//! │    COLLECTOR    │ ───────────────────────▶  │     TRAINER     │
//! │  (no autodiff)  │                           │   (autodiff)    │
//! │                 │ ◀───────────────────────  │                 │
//! │  Plays games    │      model.mpk            │ Trains on elite │
//! │  w/ seed pools  │                           │  trajectories   │
//! └─────────────────┘                           └─────────────────┘
//! ```

use balatro::config::{CEMConfig, CollectionConfig, CurriculumConfig, ModelConfig, TrainingConfig};
use balatro::deepsets::DeepSetsModel;
use balatro::util::get_memory_mb;
use burn::module::Module;
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};
use clap::Parser;
use rand::RngCore;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

type Backend = burn::backend::LibTorch;

#[derive(Parser, Debug, Clone)]
#[command(name = "balatro")]
#[command(about = "Balatro RL training using Cross-Entropy Method")]
struct Args {
    // === Iteration Control ===
    #[arg(long, default_value_t = 500, help = "Number of training iterations")]
    iterations: usize,

    // === Model Architecture ===
    #[arg(long, default_value_t = 128, help = "Card embedding dimension")]
    embed_dim: usize,

    #[arg(long, default_value_t = 256, help = "Model hidden layer size")]
    hidden_size: usize,

    // === Collection Settings ===
    #[arg(long, default_value_t = 32, help = "Number of distinct seeds per iteration")]
    num_seeds: usize,

    #[arg(long, default_value_t = 16, help = "Number of games per seed")]
    games_per_seed: usize,

    #[arg(long, default_value_t = 0.5, help = "Softmax temperature for action sampling")]
    temperature: f64,

    #[arg(long, default_value_t = 8, help = "Initial number of cards in hand")]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4, help = "Initial number of hands allowed")]
    initial_hands: u8,

    #[arg(long, default_value_t = 3, help = "Initial number of discards allowed")]
    initial_discards: u8,

    // === CEM Training Settings ===
    #[arg(long, default_value_t = 0.1, help = "Fraction of trajectories to use as elites")]
    elite_fraction: f64,

    #[arg(long, default_value_t = 10, help = "Minimum number of elite trajectories")]
    min_elites: usize,

    #[arg(long, default_value_t = 0.001, help = "Learning rate")]
    learning_rate: f64,

    #[arg(long, default_value_t = 3, help = "Number of training epochs per iteration")]
    epochs: usize,

    #[arg(long, default_value_t = 64, help = "Training batch size")]
    batch_size: usize,

    #[arg(long, default_value_t = 0.01, help = "Entropy coefficient")]
    entropy_coef: f64,

    // === Curriculum Settings ===
    #[arg(long, default_value_t = 150, help = "Starting target score")]
    start_target: u16,

    #[arg(long, default_value_t = 1000, help = "Maximum target score")]
    end_target: u16,

    #[arg(long, default_value_t = 0.50, help = "Win rate threshold to advance curriculum")]
    advance_threshold: f64,

    #[arg(long, default_value_t = 5, help = "Number of iterations to average for advancement")]
    eval_window: usize,

    // === Logging ===
    #[arg(long, default_value_t = false, help = "Log per-seed performance breakdown")]
    log_seed_breakdown: bool,

    // === Device ===
    #[arg(long, default_value = "cpu", help = "Device: cpu or mps (cpu is faster for small batches)")]
    device: String,
}

impl Args {
    fn to_training_config(&self) -> TrainingConfig {
        TrainingConfig {
            model: ModelConfig {
                embed_dim: self.embed_dim,
                hidden_size: self.hidden_size,
                ..Default::default()
            },
            collection: CollectionConfig {
                num_seeds: self.num_seeds,
                games_per_seed: self.games_per_seed,
                temperature: self.temperature,
                initial_hand_size: self.initial_hand_size,
                initial_hands: self.initial_hands,
                initial_discards: self.initial_discards,
                ..Default::default()
            },
            cem: CEMConfig {
                elite_fraction: self.elite_fraction,
                min_elites: self.min_elites,
                learning_rate: self.learning_rate,
                epochs: self.epochs,
                batch_size: self.batch_size,
                entropy_coef: self.entropy_coef,
                ..Default::default()
            },
            curriculum: CurriculumConfig {
                start_target: self.start_target,
                end_target: self.end_target,
                advance_threshold: self.advance_threshold,
                eval_window: self.eval_window,
                ..Default::default()
            },
            iterations: self.iterations,
            device: self.device.clone(),
            ..Default::default()
        }
    }
}

fn main() {
    let args = Args::parse();
    let config = args.to_training_config();

    // Set up termination handling
    let terminated = Arc::new(AtomicBool::new(false));
    let current_child: Arc<Mutex<Option<u32>>> = Arc::new(Mutex::new(None));

    {
        let terminated = terminated.clone();
        let current_child = current_child.clone();
        ctrlc::set_handler(move || {
            eprintln!("\nReceived Ctrl+C, terminating...");
            terminated.store(true, Ordering::SeqCst);

            if let Some(pid) = *current_child.lock().unwrap() {
                #[cfg(unix)]
                unsafe {
                    libc::kill(pid as i32, libc::SIGTERM);
                }
            }
        })
        .expect("Error setting Ctrl+C handler");
    }

    let seed = rand::rng().next_u64();
    println!("Using seed: {}", seed);

    // Print configuration
    println!("\n=== CEM Training Configuration ===");
    println!(
        "Model: embed_dim={}, hidden_size={}",
        config.model.embed_dim, config.model.hidden_size
    );
    println!(
        "Collection: {} seeds × {} games/seed = {} games, temperature={:.2}",
        config.collection.num_seeds,
        config.collection.games_per_seed,
        config.collection.total_games(),
        config.collection.temperature
    );
    println!(
        "CEM: elite_fraction={:.1}%, min_elites={}, lr={}, epochs={}, batch_size={}",
        config.cem.elite_fraction * 100.0,
        config.cem.min_elites,
        config.cem.learning_rate,
        config.cem.epochs,
        config.cem.batch_size
    );
    println!(
        "Curriculum: start={}, end={}, threshold={:.0}%, window={}",
        config.curriculum.start_target,
        config.curriculum.end_target,
        config.curriculum.advance_threshold * 100.0,
        config.curriculum.eval_window
    );
    println!("Device: {}", config.device);
    println!("===================================\n");

    // Create work directory for temporary files
    let work_dir = std::env::temp_dir().join("balatro_training");
    std::fs::create_dir_all(&work_dir).expect("Failed to create work directory");

    let model_path = work_dir.join("model");
    let trajectories_path = work_dir.join("trajectories.bin");

    // Initialize model and save it
    let model_file = format!("{}.mpk", model_path.display());
    if std::path::Path::new(&model_file).exists() {
        std::fs::remove_file(&model_file).expect("Failed to remove old model file");
    }

    let device = burn::backend::libtorch::LibTorchDevice::Cpu;
    let model: DeepSetsModel<Backend> = config.model.init_deepsets(&device);

    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
    model
        .save_file(&model_path, &recorder)
        .expect("Failed to save initial model");

    println!("Initialized DeepSets model at {:?}", model_path);
    println!("Starting CEM training...\n");

    // Get path to binaries
    let exe_path = std::env::current_exe().expect("Failed to get executable path");
    let exe_dir = exe_path.parent().expect("Failed to get executable directory");
    let collector_path = exe_dir.join("collector");
    let trainer_path = exe_dir.join("trainer");

    // Curriculum state
    let mut current_target = config.curriculum.start_target;
    let mut recent_win_rates: Vec<f64> = Vec::new();

    for iteration in 0..config.iterations {
        let iter_start = Instant::now();
        let iter_seed = seed + iteration as u64 * 1000;

        println!(
            "========== ITERATION {} (target={}) ==========",
            iteration, current_target
        );
        println!("  [MEM] {:.1} MB", get_memory_mb());

        // =====================================================================
        // STEP 1: COLLECT (separate process)
        // =====================================================================
        let collect_start = Instant::now();
        print!(
            "  Collecting {} games ({} seeds × {})...",
            config.collection.total_games(),
            config.collection.num_seeds,
            config.collection.games_per_seed
        );
        std::io::Write::flush(&mut std::io::stdout()).unwrap();

        let mut collector_cmd = Command::new(&collector_path);
        collector_cmd
            .arg("--model-path")
            .arg(&model_path)
            .arg("--output-path")
            .arg(&trajectories_path)
            .arg("--num-seeds")
            .arg(config.collection.num_seeds.to_string())
            .arg("--games-per-seed")
            .arg(config.collection.games_per_seed.to_string())
            .arg("--target-score")
            .arg(current_target.to_string())
            .arg("--embed-dim")
            .arg(config.model.embed_dim.to_string())
            .arg("--hidden-size")
            .arg(config.model.hidden_size.to_string())
            .arg("--initial-hand-size")
            .arg(config.collection.initial_hand_size.to_string())
            .arg("--initial-hands")
            .arg(config.collection.initial_hands.to_string())
            .arg("--initial-discards")
            .arg(config.collection.initial_discards.to_string())
            .arg("--temperature")
            .arg(config.collection.temperature.to_string())
            .arg("--base-seed")
            .arg(iter_seed.to_string())
            .arg("--device")
            .arg(&config.device)
            .stderr(Stdio::piped());

        if args.log_seed_breakdown {
            collector_cmd.arg("--log-seed-breakdown");
        }

        let mut collector_child = collector_cmd.spawn().expect("Failed to spawn collector");

        // Store child PID
        if let Some(pid) = collector_child.id().into() {
            *current_child.lock().unwrap() = Some(pid);
        }

        // Capture stderr to parse win rate
        let stderr = collector_child
            .stderr
            .take()
            .expect("Failed to capture stderr");
        let reader = BufReader::new(stderr);
        let mut win_rate: Option<f64> = None;

        for line in reader.lines() {
            if let Ok(line) = line {
                eprintln!("{}", line);
                // Parse win rate from "Results: X/Y wins (Z.Z%)"
                if line.contains("wins (") {
                    if let Some(start) = line.find("wins (") {
                        let after = &line[start + 6..];
                        if let Some(end) = after.find('%') {
                            if let Ok(rate) = after[..end].parse::<f64>() {
                                win_rate = Some(rate / 100.0);
                            }
                        }
                    }
                }
            }
        }

        let collector_status = collector_child.wait().expect("Collector error");
        *current_child.lock().unwrap() = None;

        if terminated.load(Ordering::SeqCst) {
            println!("\nTerminated by user.");
            std::process::exit(0);
        }

        if !collector_status.success() {
            eprintln!("Collector failed with status: {:?}", collector_status);
            std::process::exit(1);
        }
        let collect_time = collect_start.elapsed();
        println!(" done ({:.2}s)", collect_time.as_secs_f32());

        // Update curriculum based on win rate
        if let Some(wr) = win_rate {
            recent_win_rates.push(wr);
            if recent_win_rates.len() > config.curriculum.eval_window {
                recent_win_rates.remove(0);
            }

            if recent_win_rates.len() == config.curriculum.eval_window {
                let avg_win_rate: f64 =
                    recent_win_rates.iter().sum::<f64>() / recent_win_rates.len() as f64;
                if avg_win_rate >= config.curriculum.advance_threshold
                    && current_target < config.curriculum.end_target
                {
                    let new_target = config.curriculum.next_target(current_target);
                    println!(
                        "  🎓 CURRICULUM ADVANCE: {:.1}% win rate over {} iters",
                        avg_win_rate * 100.0,
                        config.curriculum.eval_window
                    );
                    println!("     Target: {} -> {}", current_target, new_target);
                    current_target = new_target;
                    recent_win_rates.clear();
                }
            }
        }

        // =====================================================================
        // STEP 2: TRAIN (separate process)
        // =====================================================================
        let train_start = Instant::now();
        print!(
            "  Training (elite_frac={:.0}%, epochs={})...",
            config.cem.elite_fraction * 100.0,
            config.cem.epochs
        );
        std::io::Write::flush(&mut std::io::stdout()).unwrap();

        let output_model_path = work_dir.join("model_new");
        let mut trainer_child = Command::new(&trainer_path)
            .arg("--model-path")
            .arg(&model_path)
            .arg("--output-path")
            .arg(&output_model_path)
            .arg("--trajectories-path")
            .arg(&trajectories_path)
            .arg("--embed-dim")
            .arg(config.model.embed_dim.to_string())
            .arg("--hidden-size")
            .arg(config.model.hidden_size.to_string())
            .arg("--elite-fraction")
            .arg(config.cem.elite_fraction.to_string())
            .arg("--min-elites")
            .arg(config.cem.min_elites.to_string())
            .arg("--learning-rate")
            .arg(config.cem.learning_rate.to_string())
            .arg("--epochs")
            .arg(config.cem.epochs.to_string())
            .arg("--batch-size")
            .arg(config.cem.batch_size.to_string())
            .arg("--entropy-coef")
            .arg(config.cem.entropy_coef.to_string())
            .arg("--device")
            .arg(&config.device)
            .stderr(Stdio::piped())
            .spawn()
            .expect("Failed to spawn trainer");

        // Store child PID
        if let Some(pid) = trainer_child.id().into() {
            *current_child.lock().unwrap() = Some(pid);
        }

        // Capture trainer output
        let trainer_stderr = trainer_child
            .stderr
            .take()
            .expect("Failed to capture trainer stderr");
        let trainer_reader = BufReader::new(trainer_stderr);

        for line in trainer_reader.lines() {
            if let Ok(line) = line {
                eprintln!("{}", line);
            }
        }

        let trainer_status = trainer_child.wait().expect("Trainer error");
        *current_child.lock().unwrap() = None;

        if terminated.load(Ordering::SeqCst) {
            println!("\nTerminated by user.");
            std::process::exit(0);
        }

        if !trainer_status.success() {
            eprintln!("Trainer failed with status: {:?}", trainer_status);
            std::process::exit(1);
        }
        let train_time = train_start.elapsed();
        println!(" done ({:.2}s)", train_time.as_secs_f32());

        // Move new model to replace old model
        std::fs::rename(
            format!("{}.mpk", output_model_path.display()),
            format!("{}.mpk", model_path.display()),
        )
        .expect("Failed to rename model file");

        // Clean up trajectories file
        let _ = std::fs::remove_file(&trajectories_path);

        let total_time = iter_start.elapsed();
        println!(
            "  Total: {:.2}s (Collect: {:.2}s, Train: {:.2}s)\n",
            total_time.as_secs_f32(),
            collect_time.as_secs_f32(),
            train_time.as_secs_f32()
        );
    }

    println!("Training complete!");
    println!("Final model saved at {:?}", model_path);
}
