//! CEM Trainer binary: trains model on elite trajectories.
//!
//! This runs in a separate process from collection to prevent memory leaks
//! from autodiff graph accumulation.

use balatro::cem::{select_elites, train_cem, EliteStats};
use balatro::config::{CEMConfig, ModelConfig};
use balatro::deepsets::DeepSetsModel;
use balatro::trajectory::CEMTrajectory;
use burn::module::Module;
use burn::optim::AdamConfig;
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};
use clap::Parser;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

type MyBackend = burn::backend::Autodiff<burn::backend::LibTorch>;

#[derive(Parser, Debug)]
#[command(name = "cem_trainer")]
#[command(about = "Train model on elite trajectories using CEM")]
struct Args {
    /// Path to input model file (without extension)
    #[arg(long)]
    model_path: PathBuf,

    /// Path to output model file (without extension)
    #[arg(long)]
    output_path: PathBuf,

    /// Path to trajectories file
    #[arg(long)]
    trajectories_path: PathBuf,

    /// Model embedding dimension
    #[arg(long, default_value_t = 128)]
    embed_dim: usize,

    /// Model hidden size
    #[arg(long, default_value_t = 256)]
    hidden_size: usize,

    /// Fraction of trajectories to use as elites (0.0 to 1.0)
    #[arg(long, default_value_t = 0.1)]
    elite_fraction: f64,

    /// Minimum number of elite trajectories
    #[arg(long, default_value_t = 10)]
    min_elites: usize,

    /// Learning rate
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,

    /// Number of training epochs
    #[arg(long, default_value_t = 3)]
    epochs: usize,

    /// Batch size
    #[arg(long, default_value_t = 64)]
    batch_size: usize,

    /// Weight decay for regularization
    #[arg(long, default_value_t = 0.0001)]
    weight_decay: f64,

    /// Maximum gradient norm for clipping (0 = disabled)
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f64,

    /// Entropy coefficient
    #[arg(long, default_value_t = 0.01)]
    entropy_coef: f64,

    /// Log elite selection details
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    log_elite_selection: bool,

    /// Device: cpu or mps
    #[arg(long, default_value = "mps")]
    device: String,
}

fn log_elite_stats(stats: &EliteStats) {
    eprintln!(
        "Elite selection: {}/{} trajectories ({:.1}%)",
        stats.num_elites,
        stats.total_trajectories,
        stats.num_elites as f64 / stats.total_trajectories as f64 * 100.0
    );
    eprintln!(
        "  Elite: {:.1}% wins, avg score {:.1} (min={}, max={})",
        stats.elite_win_rate * 100.0,
        stats.elite_avg_score,
        stats.elite_min_score,
        stats.elite_max_score
    );
    eprintln!(
        "  Non-elite: {:.1}% wins, avg score {:.1}",
        stats.non_elite_win_rate * 100.0,
        stats.non_elite_avg_score
    );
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

    eprintln!("Loaded model from {:?}", args.model_path);

    // Load trajectories
    let mut file = File::open(&args.trajectories_path).expect("Failed to open trajectories file");
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).expect("Failed to read trajectories");
    let trajectories: Vec<CEMTrajectory> =
        bincode::deserialize(&bytes).expect("Failed to deserialize trajectories");

    eprintln!(
        "Loaded {} trajectories from {:?}",
        trajectories.len(),
        args.trajectories_path
    );

    // Configure CEM
    let cem_config = CEMConfig {
        elite_fraction: args.elite_fraction,
        min_elites: args.min_elites,
        learning_rate: args.learning_rate,
        epochs: args.epochs,
        batch_size: args.batch_size,
        weight_decay: args.weight_decay,
        max_grad_norm: args.max_grad_norm,
        entropy_coef: args.entropy_coef,
    };

    // Select elites
    let (elite_indices, elite_stats) = select_elites(&trajectories, &cem_config);

    if args.log_elite_selection {
        log_elite_stats(&elite_stats);
    }

    // Count total steps in elite trajectories
    let elite_steps: usize = elite_indices.iter()
        .map(|&i| trajectories[i].len())
        .sum();
    eprintln!(
        "Training on {} elite trajectories ({} steps)",
        elite_indices.len(),
        elite_steps
    );

    // Setup optimizer
    let optim_config = AdamConfig::new().with_weight_decay(Some(
        burn::optim::decay::WeightDecayConfig::new(cem_config.weight_decay as f32),
    ));
    let mut optim = optim_config.init();

    // Train
    let (trained_model, train_info) = train_cem(
        model,
        &trajectories,
        &elite_indices,
        &cem_config,
        &mut optim,
        &device,
    );

    eprintln!(
        "Training complete: Loss={:.4} | Entropy={:.3} | Steps={} | Epochs={}",
        train_info.policy_loss,
        train_info.entropy,
        train_info.num_steps,
        train_info.epochs_completed
    );

    // Save model
    trained_model
        .save_file(args.output_path.clone(), &recorder)
        .expect("Failed to save model");

    eprintln!("Saved model to {:?}", args.output_path);
}
