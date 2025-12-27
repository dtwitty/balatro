//! Collector binary: plays games and writes trajectories to file.
//!
//! This runs in a separate process from training to avoid memory leaks
//! from the autodiff graph accumulating.

use balatro::collection;
use balatro::curriculum::{CurriculumManager, Scenario};
use balatro::game::BalatroState;
use balatro::low_level::CardSet;
use balatro::rl::{Model, ModelConfig};
use balatro::trajectory::GameTrajectory;
use burn::module::Module;
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};
use clap::Parser;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use wyrand::WyRand;

type Backend = burn::backend::LibTorch;

#[derive(Parser, Debug)]
#[command(name = "collector")]
#[command(about = "Collect game trajectories using a trained model")]
struct Args {
    /// Path to model file (without extension)
    #[arg(long)]
    model_path: PathBuf,

    /// Path to output trajectories file
    #[arg(long)]
    output_path: PathBuf,

    /// Number of games to collect
    #[arg(long, default_value_t = 64)]
    num_games: usize,

    /// Target score for games
    #[arg(long, default_value_t = 300)]
    target_score: u16,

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

    /// Softmax temperature
    #[arg(long, default_value_t = 1.0)]
    temperature: f64,

    /// Random seed
    #[arg(long)]
    seed: u64,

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

    // Load model from file
    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
    let model: Model<Backend> = model_config
        .init(&device)
        .load_file(args.model_path.clone(), &recorder, &device)
        .expect("Failed to load model");

    eprintln!(
        "Loaded model from {:?}, collecting {} games at target {}",
        args.model_path, args.num_games, args.target_score
    );

    let mut rng = WyRand::new(args.seed);

    // Create curriculum manager for scenario sampling
    let mut curriculum = CurriculumManager::new(
        args.target_score,
        args.target_score,
        100,
        0.75,
        5,
        50,
        0.80,
    );

    let mut trajectories = Vec::with_capacity(args.num_games);
    let mut wins = 0;
    let mut total_score: u64 = 0;

    for i in 0..args.num_games {
        let scenario = curriculum.sample_scenario(&mut rng);
        let initial_state = create_initial_state(
            args.target_score,
            args.initial_hand_size,
            scenario,
            &mut rng,
        );

        let trajectory = collection::collect_trajectory(
            initial_state,
            &model,
            &device,
            &mut rng,
            args.temperature,
        );

        if trajectory.is_win() {
            wins += 1;
        }
        total_score += trajectory.final_score as u64;

        trajectories.push(trajectory);

        if (i + 1) % (args.num_games / 4).max(1) == 0 {
            eprint!(".");
        }
    }
    eprintln!(" done");

    eprintln!(
        "Results: {}/{} wins ({:.1}%), avg score: {:.1}",
        wins,
        args.num_games,
        wins as f64 / args.num_games as f64 * 100.0,
        total_score as f64 / args.num_games as f64
    );

    // Serialize and write trajectories
    let encoded = bincode::serialize(&trajectories).expect("Failed to serialize trajectories");
    let mut file = File::create(&args.output_path).expect("Failed to create output file");
    file.write_all(&encoded)
        .expect("Failed to write trajectories");

    eprintln!("Wrote {} trajectories to {:?}", trajectories.len(), args.output_path);
}

fn create_initial_state(
    target_score: u16,
    initial_hand_size: u8,
    scenario: Scenario,
    rng: &mut WyRand,
) -> BalatroState {
    let deck = CardSet::new_deck();
    let (hand, deck) = deck.draw_multiple(initial_hand_size as usize, rng).unwrap();

    BalatroState {
        target_score,
        score: 0,
        discards_left: scenario.discards,
        hands_left: scenario.hands,
        hand,
        deck,
    }
}
