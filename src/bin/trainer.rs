//! Trainer binary: reads trajectories and trains the model.
//!
//! This runs in a separate process from collection. After training,
//! it saves the updated model and exits, clearing any accumulated memory.

use balatro::augmentation;
use balatro::lr_schedule::LRScheduler;
use balatro::rl::{ModelConfig, PPOConfig};
use balatro::trajectory::GameTrajectory;
use balatro::training;
use burn::module::Module;
use burn::optim::AdamConfig;
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};
use clap::Parser;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

type MyBackend = burn::backend::Autodiff<burn::backend::LibTorch>;

#[derive(Parser, Debug)]
#[command(name = "trainer")]
#[command(about = "Train model on collected trajectories")]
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

    /// Model hidden size
    #[arg(long, default_value_t = 256)]
    hidden_size: usize,

    /// Base learning rate (peak after warmup)
    #[arg(long, default_value_t = 0.0003)]
    learning_rate: f64,

    /// Current iteration (for LR scheduling)
    #[arg(long, default_value_t = 0)]
    iteration: usize,

    /// Total iterations (for LR scheduling)
    #[arg(long, default_value_t = 500)]
    total_iterations: usize,

    /// Warmup iterations (for LR scheduling)
    #[arg(long, default_value_t = 3)]
    warmup_iterations: usize,

    /// Number of training epochs
    #[arg(long, default_value_t = 4)]
    epochs: usize,

    /// Batch size
    #[arg(long, default_value_t = 128)]
    batch_size: usize,

    /// Maximum gradient norm for clipping (0 = disabled)
    #[arg(long, default_value_t = 0.5)]
    max_grad_norm: f64,

    /// Entropy coefficient to prevent policy collapse
    #[arg(long, default_value_t = 0.01)]
    entropy_coef: f64,

    /// Enable suit augmentation
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    augmentation: bool,

    /// Device: cpu or mps
    #[arg(long, default_value = "mps")]
    device: String,
}

fn main() {
    let args = Args::parse();

    let device = match args.device.as_str() {
        "mps" => burn::backend::libtorch::LibTorchDevice::Mps,
        _ => burn::backend::libtorch::LibTorchDevice::Cpu,
    };

    let model_config = ModelConfig {
        hidden_size: args.hidden_size,
    };

    // Load model
    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
    let model: balatro::rl::Model<MyBackend> = model_config
        .init(&device)
        .load_file(args.model_path.clone(), &recorder, &device)
        .expect("Failed to load model");

    eprintln!("Loaded model from {:?}", args.model_path);

    // Load trajectories
    let mut file = File::open(&args.trajectories_path).expect("Failed to open trajectories file");
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .expect("Failed to read trajectories");
    let trajectories: Vec<GameTrajectory> =
        bincode::deserialize(&bytes).expect("Failed to deserialize trajectories");

    eprintln!(
        "Loaded {} trajectories from {:?}",
        trajectories.len(),
        args.trajectories_path
    );

    // Generate hindsight experience
    let hindsight = augmentation::generate_hindsight_trajectories(&trajectories);
    let hindsight_count = hindsight.len();
    eprintln!("Generated {} hindsight trajectories", hindsight_count);

    // Combine original + hindsight
    let mut all_trajectories = trajectories;
    all_trajectories.extend(hindsight);

    // Augment with suit permutations
    let augmented = if args.augmentation {
        augmentation::augment_trajectories(&all_trajectories)
    } else {
        all_trajectories
    };

    let total_steps: usize = augmented.iter().map(|t| t.len()).sum();
    eprintln!(
        "Training on {} augmented trajectories ({} steps)",
        augmented.len(),
        total_steps
    );

    // Configure LR scheduler
    let lr_scheduler = LRScheduler::new(
        args.learning_rate,
        args.total_iterations,
        args.warmup_iterations,
    );
    let scheduled_lr = lr_scheduler.get_lr(args.iteration);
    let lr_phase = lr_scheduler.phase_description(args.iteration);
    let lr_progress = lr_scheduler.progress(args.iteration);
    
    eprintln!(
        "  [LR] iter={}/{} phase={} progress={:.1}% base={:.6} scheduled={:.6}",
        args.iteration, args.total_iterations, lr_phase, lr_progress * 100.0,
        args.learning_rate, scheduled_lr
    );

    // Configure training with scheduled LR
    let ppo_config = PPOConfig {
        learning_rate: scheduled_lr,
        epochs: args.epochs,
        batch_size: args.batch_size,
        max_grad_norm: args.max_grad_norm,
        entropy_coef: args.entropy_coef,
        ..PPOConfig::default()
    };

    let optim_config = AdamConfig::new().with_weight_decay(Some(
        burn::optim::decay::WeightDecayConfig::new(ppo_config.weight_decay as f32),
    ));
    let mut optim = optim_config.init();

    // Train
    let (trained_model, train_info) = training::train_ppo(
        model,
        &augmented,
        &ppo_config,
        &model_config,
        &mut optim,
        &device,
    );

    eprintln!(
        "Training complete: Policy={:.4} | Value={:.4} | KL={:.6} | Entropy={:.3} | Clip={:.1}% | Ratio={:.4}±{:.4}",
        train_info.policy_loss,
        train_info.value_loss,
        train_info.kl_divergence,
        train_info.entropy,
        train_info.clip_fraction * 100.0,
        train_info.ratio_mean,
        train_info.ratio_std
    );
    eprintln!(
        "  Metrics: ExplainedVar={:.3} | AdvMagnitude={:.3}",
        train_info.explained_variance,
        train_info.advantage_magnitude
    );

    // Save model
    trained_model
        .save_file(args.output_path.clone(), &recorder)
        .expect("Failed to save model");

    eprintln!("Saved model to {:?}", args.output_path);
}
