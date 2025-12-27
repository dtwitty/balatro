//! Balatro RL library
//!
//! This library provides the core components for training a neural network
//! to play Balatro using PPO (Proximal Policy Optimization).

pub mod augmentation;
pub mod card;
pub mod collection;
pub mod curriculum;
pub mod embedding;
pub mod game;
pub mod hand_lut;
pub mod low_level;
pub mod played_hand;
pub mod rl;
pub mod trajectory;
pub mod training;
pub mod util;
