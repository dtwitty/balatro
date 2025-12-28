//! Balatro PPO Training Orchestrator
//!
//! This program orchestrates training by spawning separate processes for
//! collection and training. This architecture prevents memory leaks from
//! autodiff graph accumulation by isolating each phase in its own process.
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────┐     trajectories.bin      ┌─────────────────┐
//! │   COLLECTOR     │ ───────────────────────▶  │    TRAINER      │
//! │   (no autodiff) │                           │   (autodiff)    │
//! │                 │ ◀───────────────────────  │                 │
//! │   Plays games   │      model.mpk            │  Updates model  │
//! └─────────────────┘                           └─────────────────┘
//! ```

use burn::module::Module;
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};
use clap::Parser;
use rand::RngCore;
use std::process::{Child, Command, Stdio};
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

mod adaptive;
mod augmentation;
mod card;
mod collection;
mod curriculum;
mod embedding;
mod game;
pub mod hand_lut;
mod low_level;
mod played_hand;
mod rl;
mod trajectory;
mod training;
mod util;

use adaptive::{AdaptiveEntropyConfig, AdaptiveEntropyController};

#[derive(Parser, Debug, Clone)]
#[command(name = "balatro")]
#[command(about = "PPO Training for Balatro (multi-process orchestrator)", long_about = None)]
struct Args {
    #[arg(long, default_value_t = 500, help = "Number of training iterations")]
    iterations: usize,

    #[arg(long, default_value_t = 512, help = "Number of games to collect per training iteration")]
    games_per_iteration: usize,

    #[arg(long, default_value_t = 150, help = "Starting target score for games")]
    start_target: u16,

    #[arg(long, default_value_t = 1000, help = "Maximum target score for curriculum")]
    end_target: u16,

    #[arg(long, default_value_t = 0.50, help = "Win rate threshold to advance curriculum")]
    advance_threshold: f64,

    #[arg(long, default_value_t = 5, help = "Number of iterations to average for advancement")]
    eval_window: usize,

    #[arg(long, default_value_t = 256, help = "Model hidden layer size")]
    hidden_size: usize,

    #[arg(long, default_value_t = 8, help = "Initial number of cards in hand")]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4, help = "Initial number of hands allowed")]
    initial_hands: u8,

    #[arg(long, default_value_t = 3, help = "Initial number of discards allowed")]
    initial_discards: u8,

    #[arg(long, default_value_t = 0.0003, help = "Base learning rate for optimizer")]
    learning_rate: f64,

    #[arg(long, default_value_t = 0.5, help = "Max gradient norm for clipping (0 = disabled)")]
    max_grad_norm: f64,

    #[arg(long, default_value_t = 4, help = "Number of training epochs per iteration")]
    epochs: usize,

    #[arg(long, default_value_t = 0.01, help = "Initial entropy coefficient")]
    entropy_coef: f64,

    #[arg(long, default_value_t = true, help = "Enable adaptive entropy coefficient")]
    adaptive_entropy: bool,

    #[arg(long, default_value_t = 5.5, help = "Target entropy for adaptive adjustment")]
    target_entropy: f64,

    #[arg(long, default_value_t = 128, help = "Training batch size")]
    batch_size: usize,

    #[arg(long, default_value_t = true, help = "Enable suit augmentation (6x data)")]
    augmentation: bool,

    #[arg(long, default_value_t = 1.0, help = "Softmax temperature for action sampling")]
    temperature: f64,

    #[arg(long, default_value = "mps", help = "Device: cpu or mps")]
    device: String,
}

type Backend = burn::backend::LibTorch;

/// Run a subprocess and wait for it, killing it if termination is requested.
fn run_subprocess(
    mut child: Child,
    terminated: &AtomicBool,
    current_child: &Mutex<Option<u32>>,
) -> std::io::Result<std::process::ExitStatus> {
    // Store child PID so signal handler can kill it
    if let Some(pid) = child.id().into() {
        *current_child.lock().unwrap() = Some(pid);
    }

    // Poll child while checking for termination
    loop {
        if terminated.load(Ordering::SeqCst) {
            let _ = child.kill();
            return child.wait();
        }

        match child.try_wait()? {
            Some(status) => {
                *current_child.lock().unwrap() = None;
                return Ok(status);
            }
            None => {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
    }
}

fn main() {
    let args = Args::parse();

    // Set up termination handling
    let terminated = Arc::new(AtomicBool::new(false));
    let current_child: Arc<Mutex<Option<u32>>> = Arc::new(Mutex::new(None));

    {
        let terminated = terminated.clone();
        let current_child = current_child.clone();
        ctrlc::set_handler(move || {
            eprintln!("\nReceived Ctrl+C, terminating...");
            terminated.store(true, Ordering::SeqCst);

            // Kill current child if any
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
    println!("\n=== Configuration (Multi-Process) ===");
    println!("Model: hidden_size={}", args.hidden_size);
    println!(
        "Training: lr={}, epochs={}, batch_size={}, entropy_coef={}",
        args.learning_rate, args.epochs, args.batch_size, args.entropy_coef
    );
    if args.adaptive_entropy {
        println!(
            "Adaptive entropy: enabled, target={:.2}",
            args.target_entropy
        );
    } else {
        println!("Adaptive entropy: disabled");
    }
    println!("Exploration: temperature={:.2}", args.temperature);
    println!(
        "Data: games_per_iteration={} (augmentation={}, with hindsight)",
        args.games_per_iteration,
        if args.augmentation { "6x" } else { "off" }
    );
    println!("Device: {}", args.device);
    println!(
        "Curriculum: start={}, end={}, threshold={:.0}%, window={}",
        args.start_target, args.end_target, args.advance_threshold * 100.0, args.eval_window
    );
    println!("======================================\n");

    // Create work directory for temporary files
    let work_dir = std::env::temp_dir().join("balatro_training");
    std::fs::create_dir_all(&work_dir).expect("Failed to create work directory");

    let model_path = work_dir.join("model");
    let trajectories_path = work_dir.join("trajectories.bin");

    // Initialize model and save it
    // Delete any existing model file to avoid format mismatch from previous runs
    let model_file = format!("{}.mpk", model_path.display());
    if std::path::Path::new(&model_file).exists() {
        std::fs::remove_file(&model_file).expect("Failed to remove old model file");
    }

    let model_config = rl::ModelConfig {
        hidden_size: args.hidden_size,
    };
    let device = burn::backend::libtorch::LibTorchDevice::Cpu;
    let model: rl::Model<Backend> = model_config.init(&device);

    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
    model
        .save_file(&model_path, &recorder)
        .expect("Failed to save initial model");

    println!("Initialized model at {:?}", model_path);
    println!("Starting multi-process PPO training...\n");

    // Get path to binaries (same directory as this binary)
    let exe_path = std::env::current_exe().expect("Failed to get executable path");
    let exe_dir = exe_path.parent().expect("Failed to get executable directory");
    let collector_path = exe_dir.join("collector");
    let trainer_path = exe_dir.join("trainer");

    // Curriculum state
    let mut current_target = args.start_target;
    let mut recent_win_rates: Vec<f64> = Vec::new();

    // Adaptive entropy controller
    let mut entropy_controller = if args.adaptive_entropy {
        let config = AdaptiveEntropyConfig {
            target_entropy: args.target_entropy,
            ..Default::default()
        };
        Some(AdaptiveEntropyController::new(args.entropy_coef, config))
    } else {
        None
    };
    let mut current_entropy_coef = args.entropy_coef;

    for iteration in 0..args.iterations {
        let iter_start = Instant::now();
        let iter_seed = seed + iteration as u64;

        println!("========== ITERATION {} (target={}) ==========", iteration, current_target);
        println!("  [MEM] {:.1} MB", util::get_memory_mb());

        // =====================================================================
        // STEP 1: COLLECT (separate process)
        // =====================================================================
        let collect_start = Instant::now();
        print!("  Collecting {} games...", args.games_per_iteration);
        std::io::Write::flush(&mut std::io::stdout()).unwrap();

        let mut collector_child = Command::new(&collector_path)
            .arg("--model-path")
            .arg(&model_path)
            .arg("--output-path")
            .arg(&trajectories_path)
            .arg("--num-games")
            .arg(args.games_per_iteration.to_string())
            .arg("--target-score")
            .arg(current_target.to_string())
            .arg("--hidden-size")
            .arg(args.hidden_size.to_string())
            .arg("--initial-hand-size")
            .arg(args.initial_hand_size.to_string())
            .arg("--initial-hands")
            .arg(args.initial_hands.to_string())
            .arg("--initial-discards")
            .arg(args.initial_discards.to_string())
            .arg("--temperature")
            .arg(args.temperature.to_string())
            .arg("--seed")
            .arg(iter_seed.to_string())
            .arg("--device")
            .arg(&args.device)
            .stderr(Stdio::piped())
            .spawn()
            .expect("Failed to spawn collector");

        // Capture stderr to parse win rate
        let stderr = collector_child.stderr.take().expect("Failed to capture stderr");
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
            if recent_win_rates.len() > args.eval_window {
                recent_win_rates.remove(0);
            }
            
            if recent_win_rates.len() == args.eval_window {
                let avg_win_rate: f64 = recent_win_rates.iter().sum::<f64>() / recent_win_rates.len() as f64;
                if avg_win_rate >= args.advance_threshold && current_target < args.end_target {
                    let step = if current_target >= 500 { 50 } else { 100 };
                    let new_target = (current_target + step).min(args.end_target);
                    println!("  🎓 CURRICULUM ADVANCE: {:.1}% win rate over {} iters", avg_win_rate * 100.0, args.eval_window);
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
        print!("  Training...");
        if entropy_controller.is_some() {
            print!(" [entropy_coef={:.4}]", current_entropy_coef);
        }
        std::io::Write::flush(&mut std::io::stdout()).unwrap();

        let output_model_path = work_dir.join("model_new");
        let mut trainer_child = Command::new(&trainer_path)
            .arg("--model-path")
            .arg(&model_path)
            .arg("--output-path")
            .arg(&output_model_path)
            .arg("--trajectories-path")
            .arg(&trajectories_path)
            .arg("--hidden-size")
            .arg(args.hidden_size.to_string())
            .arg("--learning-rate")
            .arg(args.learning_rate.to_string())
            .arg("--iteration")
            .arg(iteration.to_string())
            .arg("--total-iterations")
            .arg(args.iterations.to_string())
            .arg("--warmup-iterations")
            .arg("3")  // Short warmup for faster learning
            .arg("--epochs")
            .arg(args.epochs.to_string())
            .arg("--batch-size")
            .arg(args.batch_size.to_string())
            .arg("--max-grad-norm")
            .arg(args.max_grad_norm.to_string())
            .arg("--entropy-coef")
            .arg(current_entropy_coef.to_string())
            .arg("--augmentation")
            .arg(args.augmentation.to_string())
            .arg("--device")
            .arg(&args.device)
            .stderr(Stdio::piped())
            .spawn()
            .expect("Failed to spawn trainer");

        // Capture trainer stderr to parse entropy
        let trainer_stderr = trainer_child.stderr.take().expect("Failed to capture trainer stderr");
        let trainer_reader = BufReader::new(trainer_stderr);
        let mut observed_entropy: Option<f64> = None;

        for line in trainer_reader.lines() {
            if let Ok(line) = line {
                eprintln!("{}", line);
                // Parse entropy from "Training complete: ... | Entropy=X.XXX | ..."
                if line.contains("Entropy=") {
                    if let Some(start) = line.find("Entropy=") {
                        let after = &line[start + 8..];
                        if let Some(end) = after.find(|c: char| !c.is_numeric() && c != '.') {
                            if let Ok(ent) = after[..end].parse::<f64>() {
                                observed_entropy = Some(ent);
                            }
                        }
                    }
                }
            }
        }

        let trainer_status = trainer_child.wait().expect("Trainer error");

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

        // Update adaptive entropy controller
        if let (Some(controller), Some(entropy)) = (&mut entropy_controller, observed_entropy) {
            let (new_coef, action) = controller.update(entropy);
            if action.changed() {
                println!(
                    "  [ADAPTIVE] {} entropy_coef: {:.4} -> {:.4} (entropy={:.3}, target={:.3})",
                    action.symbol(),
                    current_entropy_coef,
                    new_coef,
                    entropy,
                    args.target_entropy
                );
            }
            current_entropy_coef = new_coef;
        }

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

