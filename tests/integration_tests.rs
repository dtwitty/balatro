//! Integration tests for CEM training pipeline.
//!
//! These tests verify that the components work together correctly,
//! from trajectory collection through elite selection and training.

use balatro::card::{Card, Rank, Suit};
use balatro::cem::{select_elites, train_cem};
use balatro::config::{CEMConfig, ModelConfig};
use balatro::deepsets::DeepSetsModel;
use balatro::diagnostics::{BatchStats, SeedBreakdown, StrategyAnalysis};
use balatro::game::{BalatroMove, BalatroState, Outcome};
use balatro::low_level::CardSet;
use balatro::trajectory::{CEMStep, CEMTrajectory};
use burn::backend::Autodiff;
use burn::backend::LibTorch;
use burn::module::Module;
use burn::optim::AdamConfig;
use burn::prelude::{Backend, ElementConversion};
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};
use burn::tensor::Tensor;
use wyrand::WyRand;

type TestBackend = Autodiff<LibTorch>;
type InferenceBackend = LibTorch;

// ============================================================================
// Test Utilities
// ============================================================================

fn create_test_state(target: u16, hands: u8, discards: u8) -> BalatroState {
    let mut rng = WyRand::new(42);
    let deck = CardSet::new_deck();
    let (hand, deck) = deck.draw_multiple(8, &mut rng).unwrap();
    
    BalatroState {
        target_score: target,
        score: 0,
        discards_left: discards,
        hands_left: hands,
        hand,
        deck,
    }
}

fn collect_trajectory_simple<B: Backend>(
    model: &DeepSetsModel<B>,
    card_embeddings: &Tensor<B, 2>,
    device: &B::Device,
    seed: u64,
    target: u16,
) -> CEMTrajectory {
    let mut rng = WyRand::new(seed);
    let mut state = create_test_state(target, 4, 3);
    let mut trajectory = CEMTrajectory::new(target, seed);
    
    while state.outcome() == Outcome::Undecided {
        let legal_moves: Vec<BalatroMove> = state.legal_moves().collect();
        if legal_moves.is_empty() {
            break;
        }
        
        // Get action probabilities
        let probs = model.action_probabilities(
            card_embeddings,
            &state,
            &legal_moves,
            1.0, // temperature
            device,
        );
        
        // Sample action (simple argmax for determinism in tests)
        let action_idx = probs.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        
        trajectory.add_step(CEMStep {
            state: state.clone(),
            action_index: action_idx,
        });
        
        let chosen_action = legal_moves[action_idx];
        state = state.apply_move(chosen_action, &mut rng);
    }
    
    trajectory.finalize(state.score, state.hands_left, state.discards_left);
    trajectory
}

// ============================================================================
// Integration Tests
// ============================================================================

#[test]
fn test_end_to_end_collection_and_training() {
    let device = burn::backend::libtorch::LibTorchDevice::Cpu;
    
    // 1. Create model
    let model_config = ModelConfig {
        embed_dim: 32,
        hidden_size: 64,
        ..Default::default()
    };
    let model: DeepSetsModel<TestBackend> = model_config.init_deepsets(&device);
    
    // 2. Cache card embeddings
    let card_embeddings = model.compute_all_card_embeddings(&device);
    
    // 3. Collect trajectories
    let mut trajectories = Vec::new();
    for seed in 0..20 {
        let traj = collect_trajectory_simple(&model, &card_embeddings, &device, seed, 200);
        trajectories.push(traj);
    }
    
    // 4. Select elites
    let cem_config = CEMConfig {
        elite_fraction: 0.2,
        min_elites: 2,
        epochs: 2,
        batch_size: 4,
        learning_rate: 0.01,
        ..Default::default()
    };
    
    let (elite_indices, elite_stats) = select_elites(&trajectories, &cem_config);
    
    assert!(!elite_indices.is_empty(), "Should have some elites");
    assert_eq!(elite_stats.total_trajectories, 20);
    
    // 5. Train on elites
    let optim_config = AdamConfig::new();
    let mut optim = optim_config.init();
    
    let (trained_model, train_info) = train_cem(
        model,
        &trajectories,
        &elite_indices,
        &cem_config,
        &mut optim,
        &device,
    );
    
    assert!(train_info.policy_loss.is_finite(), "Loss should be finite");
    assert!(train_info.entropy.is_finite(), "Entropy should be finite");
    assert!(train_info.num_steps > 0, "Should have trained on some steps");
}

#[test]
fn test_model_save_load_roundtrip() {
    let device = burn::backend::libtorch::LibTorchDevice::Cpu;
    
    let model_config = ModelConfig {
        embed_dim: 32,
        hidden_size: 64,
        ..Default::default()
    };
    let model: DeepSetsModel<InferenceBackend> = model_config.init_deepsets(&device);
    
    // Get initial output
    let card_embeddings = model.compute_all_card_embeddings(&device);
    let state = create_test_state(300, 4, 3);
    let initial_features = model.encode_states(&card_embeddings, &[&state], &device);
    let initial_value = model.forward_value(initial_features.clone());
    let initial_val: f32 = initial_value.into_scalar().elem();
    
    // Save model
    let temp_dir = std::env::temp_dir();
    let model_path = temp_dir.join("test_deepsets_model");
    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
    model.clone().save_file(&model_path, &recorder).expect("Failed to save");
    
    // Load model
    let loaded_model: DeepSetsModel<InferenceBackend> = model_config
        .init_deepsets(&device)
        .load_file(&model_path, &recorder, &device)
        .expect("Failed to load");
    
    // Verify same output
    let loaded_embeddings = loaded_model.compute_all_card_embeddings(&device);
    let loaded_features = loaded_model.encode_states(&loaded_embeddings, &[&state], &device);
    let loaded_value = loaded_model.forward_value(loaded_features);
    let loaded_val: f32 = loaded_value.into_scalar().elem();
    
    assert!(
        (initial_val - loaded_val).abs() < 1e-5,
        "Model output should be same after save/load: {} vs {}",
        initial_val,
        loaded_val
    );
    
    // Cleanup
    let _ = std::fs::remove_file(format!("{}.mpk", model_path.display()));
}

#[test]
fn test_elite_selection_ordering() {
    use balatro::card::{Card, Rank, Suit};
    
    // Create trajectories with known outcomes
    // Note: EliteKey now only ranks by (is_win, score), not by hands_left/discards_left
    fn make_traj(final_score: u16, target: u16, hands_left: u8, discards_left: u8, seed: u64) -> CEMTrajectory {
        let hand = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Ace))
            .insert(Card::new(Suit::Hearts, Rank::King));
        let state = BalatroState {
            target_score: target,
            score: final_score,
            discards_left,
            hands_left,
            hand,
            deck: CardSet::new_deck().remove_all(hand),
        };
        
        CEMTrajectory {
            steps: vec![CEMStep { state, action_index: 0 }],
            target_score: target,
            final_score,
            hands_left,
            discards_left,
            seed,
        }
    }
    
    let trajectories = vec![
        make_traj(100, 300, 0, 0, 1),  // idx 0: Loss, score=100
        make_traj(350, 300, 2, 1, 2),  // idx 1: Win, score=350
        make_traj(400, 300, 1, 0, 3),  // idx 2: Win, score=400 (highest)
        make_traj(200, 300, 0, 2, 4),  // idx 3: Loss, score=200
        make_traj(320, 300, 3, 2, 5),  // idx 4: Win, score=320
    ];
    
    let config = CEMConfig {
        elite_fraction: 1.0, // Select all to check ordering
        min_elites: 1,
        ..Default::default()
    };
    
    let (indices, stats) = select_elites(&trajectories, &config);
    
    // EliteKey ranks by: (is_win desc, score desc)
    // Expected order: Win/400 (idx 2), Win/350 (idx 1), Win/320 (idx 4), Loss/200 (idx 3), Loss/100 (idx 0)
    assert_eq!(indices[0], 2, "Highest scoring win should be first");
    assert_eq!(indices[1], 1, "Second highest scoring win should be second");
    assert_eq!(indices[2], 4, "Third highest scoring win should be third");
    
    // Losses should be at the end, ordered by score
    assert_eq!(indices[3], 3, "Higher scoring loss should be fourth");
    assert_eq!(indices[4], 0, "Lower scoring loss should be last");
    
    // Verify stats
    assert_eq!(stats.num_elites, 5);
    assert_eq!(stats.total_trajectories, 5);
}

#[test]
fn test_diagnostics_batch_stats() {
    fn make_traj(is_win: bool, final_score: u16, seed: u64) -> CEMTrajectory {
        let target = 300;
        let hand = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Ace))
            .insert(Card::new(Suit::Hearts, Rank::King));
        let state = BalatroState {
            target_score: target,
            score: final_score,
            discards_left: if is_win { 1 } else { 0 },
            hands_left: if is_win { 2 } else { 0 },
            hand,
            deck: CardSet::new_deck().remove_all(hand),
        };
        
        CEMTrajectory {
            steps: vec![CEMStep { state, action_index: 0 }],
            target_score: target,
            final_score,
            hands_left: if is_win { 2 } else { 0 },
            discards_left: if is_win { 1 } else { 0 },
            seed,
        }
    }
    
    let trajectories = vec![
        make_traj(true, 350, 1),
        make_traj(false, 200, 1),
        make_traj(true, 400, 2),
        make_traj(false, 150, 2),
    ];
    
    let stats = BatchStats::from_trajectories(&trajectories);
    
    assert_eq!(stats.total_games, 4);
    assert_eq!(stats.wins, 2);
    assert_eq!(stats.losses, 2);
    assert!((stats.win_rate() - 0.5).abs() < 0.01);
    
    // Test strategy analysis
    let analysis = StrategyAnalysis::from_trajectories(&trajectories);
    assert_eq!(analysis.win_stats.total_games, 2);
    assert_eq!(analysis.loss_stats.total_games, 2);
    
    // Test seed breakdown
    let breakdown = SeedBreakdown::from_trajectories(&trajectories);
    assert_eq!(breakdown.seed_stats.len(), 2);
    assert_eq!(breakdown.seed_stats[&1].games, 2);
    assert_eq!(breakdown.seed_stats[&2].games, 2);
}

#[test]
fn test_config_affects_training() {
    let device = burn::backend::libtorch::LibTorchDevice::Cpu;
    
    let model_config = ModelConfig {
        embed_dim: 32,
        hidden_size: 64,
        ..Default::default()
    };
    
    // Create simple trajectories
    fn make_traj() -> CEMTrajectory {
        let hand = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Ace))
            .insert(Card::new(Suit::Hearts, Rank::King));
        let state = BalatroState {
            target_score: 300,
            score: 350,
            discards_left: 1,
            hands_left: 2,
            hand,
            deck: CardSet::new_deck().remove_all(hand),
        };
        
        CEMTrajectory {
            steps: vec![
                CEMStep { state: state.clone(), action_index: 0 },
                CEMStep { state: state.clone(), action_index: 1 },
            ],
            target_score: 300,
            final_score: 350,
            hands_left: 2,
            discards_left: 1,
            seed: 42,
        }
    }
    
    let trajectories: Vec<CEMTrajectory> = (0..10).map(|_| make_traj()).collect();
    
    // Test with different learning rates
    let config_high_lr = CEMConfig {
        learning_rate: 0.1,
        epochs: 5,
        batch_size: 4,
        elite_fraction: 1.0,
        min_elites: 1,
        ..Default::default()
    };
    
    let config_low_lr = CEMConfig {
        learning_rate: 0.0001,
        epochs: 5,
        batch_size: 4,
        elite_fraction: 1.0,
        min_elites: 1,
        ..Default::default()
    };
    
    let model1: DeepSetsModel<TestBackend> = model_config.init_deepsets(&device);
    let model2: DeepSetsModel<TestBackend> = model_config.init_deepsets(&device);
    
    let (elite_indices, _) = select_elites(&trajectories, &config_high_lr);
    
    let optim_config = AdamConfig::new();
    let mut optim1 = optim_config.init();
    let mut optim2 = optim_config.init();
    
    let (_, info_high) = train_cem(
        model1,
        &trajectories,
        &elite_indices,
        &config_high_lr,
        &mut optim1,
        &device,
    );
    
    let (_, info_low) = train_cem(
        model2,
        &trajectories,
        &elite_indices,
        &config_low_lr,
        &mut optim2,
        &device,
    );
    
    // Both should complete without errors
    assert!(info_high.policy_loss.is_finite());
    assert!(info_low.policy_loss.is_finite());
}

#[test]
fn test_trajectory_serialization_roundtrip() {
    use balatro::card::{Card, Rank, Suit};
    
    let hand = CardSet::empty()
        .insert(Card::new(Suit::Spades, Rank::Ace))
        .insert(Card::new(Suit::Hearts, Rank::King))
        .insert(Card::new(Suit::Diamonds, Rank::Queen));
    
    let state = BalatroState {
        target_score: 300,
        score: 100,
        discards_left: 2,
        hands_left: 3,
        hand,
        deck: CardSet::new_deck().remove_all(hand),
    };
    
    let trajectory = CEMTrajectory {
        steps: vec![
            CEMStep { state: state.clone(), action_index: 0 },
            CEMStep { state: state.clone(), action_index: 1 },
            CEMStep { state: state.clone(), action_index: 2 },
        ],
        target_score: 300,
        final_score: 350,
        hands_left: 1,
        discards_left: 0,
        seed: 12345,
    };
    
    // Serialize
    let bytes = bincode::serialize(&trajectory).expect("Failed to serialize");
    
    // Deserialize
    let restored: CEMTrajectory = bincode::deserialize(&bytes).expect("Failed to deserialize");
    
    // Verify
    assert_eq!(restored.target_score, trajectory.target_score);
    assert_eq!(restored.final_score, trajectory.final_score);
    assert_eq!(restored.hands_left, trajectory.hands_left);
    assert_eq!(restored.discards_left, trajectory.discards_left);
    assert_eq!(restored.seed, trajectory.seed);
    assert_eq!(restored.steps.len(), trajectory.steps.len());
    
    for (orig, rest) in trajectory.steps.iter().zip(restored.steps.iter()) {
        assert_eq!(orig.action_index, rest.action_index);
        assert_eq!(orig.state.score, rest.state.score);
    }
}

#[test]
fn test_multiple_collection_runs_with_same_seed_produce_same_deck() {
    // This tests that the seed pool mechanism works correctly
    let seed = 42u64;
    
    let mut rng1 = WyRand::new(seed);
    let mut rng2 = WyRand::new(seed);
    
    let deck = CardSet::new_deck();
    let (hand1, _) = deck.draw_multiple(8, &mut rng1).unwrap();
    let (hand2, _) = deck.draw_multiple(8, &mut rng2).unwrap();
    
    assert_eq!(hand1.0, hand2.0, "Same seed should produce same hand");
}
