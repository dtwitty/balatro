//! Balatro RL library
//!
//! This library provides the core components for training a neural network
//! to play Balatro using reinforcement learning with the Cross-Entropy Method.
//!
//! # Architecture
//!
//! - **DeepSets**: Permutation-invariant neural network for card set processing
//! - **CEM**: Cross-Entropy Method for policy optimization via elite selection
//!
//! # Key Modules
//!
//! - [`config`]: Configuration types for all training parameters
//! - [`deepsets`]: DeepSets neural network architecture
//! - [`cem`]: Cross-Entropy Method training logic
//! - [`trajectory`]: Trajectory types for experience collection
//! - [`diagnostics`]: Training analysis and logging utilities

// === Core Game Logic ===
pub mod card;
pub mod game;
pub mod hand_lut;
pub mod low_level;
pub mod played_hand;

// === Neural Network & Training ===
pub mod cem;
pub mod config;
pub mod deepsets;
pub mod diagnostics;
pub mod trajectory;

// === Utilities ===
pub mod util;
