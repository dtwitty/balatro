//! Card embedding for neural network processing.
//!
//! This module provides GPU-friendly card set encoding using embedding tables.
//! Card sets are represented as variable-length lists of card indices (0-51),
//! and the embedding lookup + sum happens on GPU during the forward pass.

use burn::nn::{Embedding, EmbeddingConfig};
use burn::prelude::*;

/// Dimension of card embeddings
pub const CARD_EMBED_DIM: usize = 4;

/// Configuration for the card embedding layer
#[derive(Config, Debug)]
pub struct CardEmbeddingConfig {
    #[config(default = "4")]
    pub embed_dim: usize,
}

/// Card embedding layer that converts card indices to dense vectors.
///
/// Uses a simple sum-pooling approach for set encoding:
/// `encode(card_set) = Σ embedding[card_index]`
///
/// This is permutation-invariant and handles variable-size card sets.
#[derive(Module, Debug)]
pub struct CardEmbedding<B: Backend> {
    embedding: Embedding<B>,
}

impl CardEmbeddingConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> CardEmbedding<B> {
        CardEmbedding {
            embedding: EmbeddingConfig::new(52, self.embed_dim).init(device),
        }
    }
}

impl<B: Backend> CardEmbedding<B> {
    /// Encode multiple card sets in a single batched GPU operation.
    ///
    /// Uses matrix multiplication for GPU-native segment sum:
    /// result = indicator_matrix @ embeddings
    ///
    /// # Arguments
    /// * `indices` - Flat tensor of card indices [total_cards]
    /// * `boundaries` - Start index for each set: set i uses indices[boundaries[i]..boundaries[i+1]]
    ///
    /// # Returns
    /// Tensor of shape [num_sets, embed_dim] where each row is the sum of embeddings for that set.
    pub fn encode_cardsets_batched(
        &self,
        indices: Tensor<B, 1, Int>,
        boundaries: &[usize],
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let num_sets = boundaries.len() - 1;
        let embed_dim = CARD_EMBED_DIM;

        if num_sets == 0 {
            return Tensor::zeros([0, embed_dim], device);
        }

        let total_cards = indices.dims()[0];
        if total_cards == 0 {
            // All sets are empty
            return Tensor::zeros([num_sets, embed_dim], device);
        }

        // Single embedding lookup for all cards (GPU)
        let all_embeddings = self.embedding.forward(indices.unsqueeze()); // [1, total_cards, embed_dim]
        let all_embeddings = all_embeddings.reshape([total_cards, embed_dim]); // [total_cards, embed_dim]

        // Build indicator matrix on CPU, transfer to GPU once
        // indicator[i, j] = 1.0 if card j belongs to set i, else 0.0
        let mut indicator_data = vec![0.0f32; num_sets * total_cards];
        for i in 0..num_sets {
            let start = boundaries[i];
            let end = boundaries[i + 1];
            for j in start..end {
                indicator_data[i * total_cards + j] = 1.0;
            }
        }

        // GPU matrix multiply: [num_sets, total_cards] @ [total_cards, embed_dim] = [num_sets, embed_dim]
        let indicator = Tensor::<B, 1>::from_floats(indicator_data.as_slice(), device)
            .reshape([num_sets, total_cards]);
        
        indicator.matmul(all_embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestBackend = burn::backend::LibTorch;

    #[test]
    fn test_embedding_init() {
        let config = CardEmbeddingConfig::new();
        let device = Default::default();
        let _embedding = config.init::<TestBackend>(&device);
    }

    #[test]
    fn test_encode_single_card() {
        let config = CardEmbeddingConfig::new();
        let device = Default::default();
        let embedding = config.init::<TestBackend>(&device);

        // One set with one card (index 0)
        let indices = Tensor::<TestBackend, 1, Int>::from_ints([0], &device);
        let boundaries = vec![0, 1];

        let result = embedding.encode_cardsets_batched(indices, &boundaries, &device);
        assert_eq!(result.dims(), [1, CARD_EMBED_DIM]);
    }

    #[test]
    fn test_encode_multiple_sets() {
        let config = CardEmbeddingConfig::new();
        let device = Default::default();
        let embedding = config.init::<TestBackend>(&device);

        // Three sets: [0, 1], [2], [3, 4, 5]
        let indices = Tensor::<TestBackend, 1, Int>::from_ints([0, 1, 2, 3, 4, 5], &device);
        let boundaries = vec![0, 2, 3, 6];

        let result = embedding.encode_cardsets_batched(indices, &boundaries, &device);
        assert_eq!(result.dims(), [3, CARD_EMBED_DIM]);
    }

    #[test]
    fn test_encode_empty_set() {
        let config = CardEmbeddingConfig::new();
        let device = Default::default();
        let embedding = config.init::<TestBackend>(&device);

        // Two sets: [0, 1], [] (empty)
        let indices = Tensor::<TestBackend, 1, Int>::from_ints([0, 1], &device);
        let boundaries = vec![0, 2, 2]; // Second set is empty

        let result = embedding.encode_cardsets_batched(indices, &boundaries, &device);
        assert_eq!(result.dims(), [2, CARD_EMBED_DIM]);

        // Second row should be zeros
        let data: Vec<f32> = result.to_data().to_vec().unwrap();
        for i in 0..CARD_EMBED_DIM {
            assert_eq!(data[CARD_EMBED_DIM + i], 0.0);
        }
    }

    #[test]
    fn test_encode_all_empty() {
        let config = CardEmbeddingConfig::new();
        let device = Default::default();
        let embedding = config.init::<TestBackend>(&device);

        // Two empty sets
        let indices = Tensor::<TestBackend, 1, Int>::from_ints(&[] as &[i32], &device);
        let boundaries = vec![0, 0, 0];

        let result = embedding.encode_cardsets_batched(indices, &boundaries, &device);
        assert_eq!(result.dims(), [2, CARD_EMBED_DIM]);
    }

    #[test]
    fn test_permutation_invariance() {
        let config = CardEmbeddingConfig::new();
        let device = Default::default();
        let embedding = config.init::<TestBackend>(&device);

        // Same cards in different order
        let indices1 = Tensor::<TestBackend, 1, Int>::from_ints([0, 1, 2], &device);
        let indices2 = Tensor::<TestBackend, 1, Int>::from_ints([2, 0, 1], &device);
        let boundaries = vec![0, 3];

        let result1 = embedding.encode_cardsets_batched(indices1, &boundaries, &device);
        let result2 = embedding.encode_cardsets_batched(indices2, &boundaries, &device);

        let data1: Vec<f32> = result1.to_data().to_vec().unwrap();
        let data2: Vec<f32> = result2.to_data().to_vec().unwrap();

        for (v1, v2) in data1.iter().zip(data2.iter()) {
            assert!((v1 - v2).abs() < 1e-6, "Permutation changed encoding");
        }
    }
}
