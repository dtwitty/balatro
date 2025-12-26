use burn::prelude::*;
use burn::nn::{Embedding, EmbeddingConfig};
use crate::card::Card;
use crate::low_level::CardSet;

/// Configuration for the card encoder
#[derive(Config, Debug)]
pub struct CardEncoderConfig {
    /// Dimension of card embeddings (52 cards total)
    #[config(default = "4")]
    pub card_embed_dim: usize,
}

/// Simple card encoder using direct 52-card embedding table
/// f(set) = Σ card_embeddings
#[derive(Module, Debug)]
pub struct CardEncoder<B: Backend> {
    /// Direct embedding table for all 52 cards
    card_embedding: Embedding<B>,
}

impl CardEncoderConfig {
    /// Initialize the card encoder with a single embedding table
    pub fn init<B: Backend>(&self, device: &B::Device) -> CardEncoder<B> {
        CardEncoder {
            card_embedding: EmbeddingConfig::new(52, self.card_embed_dim).init(device),
        }
    }
}

impl<B: Backend> CardEncoder<B> {
    /// Encode a single card into an embedding vector using direct lookup
    /// Returns a tensor of shape [1, card_embed_dim]
    pub fn embed_card(&self, card: Card, device: &B::Device) -> Tensor<B, 2> {
        // Convert card to index (0-51)
        let card_idx = crate::low_level::card_to_index(card);
        
        // Create index tensor [1, 1]
        let card_tensor = Tensor::<B, 1, Int>::from_ints([card_idx as i32], device).unsqueeze();
        
        // Look up embedding - returns [1, 1, card_embed_dim], reshape to [1, card_embed_dim]
        let card_embed = self.card_embedding.forward(card_tensor);
        card_embed.reshape([1, self.card_embedding.weight.shape().dims[1]])
    }
    
    /// Encode a set of cards using simple embedding sum
    /// Returns a fixed-size permutation-invariant encoding
    /// 
    /// # Arguments
    /// * `cards` - The set of cards to encode
    /// * `device` - The device to use for computation
    /// 
    /// # Returns
    /// Tensor of shape [1, card_embed_dim] representing the set
    pub fn encode_cardset(&self, cards: CardSet, device: &B::Device) -> Tensor<B, 2> {
        let embed_dim = self.card_embedding.weight.shape().dims[1];
        
        if cards.len() == 0 {
            // Return zero vector for empty set
            return Tensor::zeros([1, embed_dim], device);
        }
        
        // Sum all card embeddings (permutation invariant)
        let mut embedding_sum: Option<Tensor<B, 2>> = None;
        
        for card in cards.iter() {
            let card_embed = self.embed_card(card, device);
            
            embedding_sum = match embedding_sum {
                None => Some(card_embed),
                Some(sum) => Some(sum + card_embed),
            };
        }
        
        embedding_sum.unwrap()
    }
    
    /// Encode a batch of card sets efficiently with a single embedding lookup
    /// 
    /// # Arguments
    /// * `card_sets` - Vector of CardSets to encode
    /// * `device` - The device to use for computation
    /// 
    /// # Returns
    /// Tensor of shape [batch_size, set_encoding_dim]
    pub fn encode_cardset_batch(&self, card_sets: &[CardSet], device: &B::Device) -> Tensor<B, 2> {
        let batch_size = card_sets.len();
        let embed_dim = self.card_embedding.weight.shape().dims[1];
        
        if batch_size == 0 {
            return Tensor::zeros([0, embed_dim], device);
        }
        
        // Collect ALL card indices and track which set they belong to
        let mut all_card_indices = Vec::new();
        let mut set_boundaries = vec![0]; // Start of each set in the flat array
        
        for card_set in card_sets {
            for card in card_set.iter() {
                all_card_indices.push(crate::low_level::card_to_index(card) as i32);
            }
            set_boundaries.push(all_card_indices.len());
        }
        
        // Single embedding lookup for ALL cards at once
        let result_tensor = if !all_card_indices.is_empty() {
            let total_cards = all_card_indices.len();
            let indices_tensor = Tensor::<B, 1, Int>::from_ints(all_card_indices.as_slice(), device);
            let all_embeddings = self.card_embedding.forward(indices_tensor.unsqueeze()); // [1, total_cards, embed_dim]
            let all_embeddings = all_embeddings.reshape([total_cards, embed_dim]); // [total_cards, embed_dim]
            
            // Extract to CPU once, then sum on CPU (avoids O(n²) tensor clones)
            let embeddings_data: Vec<f32> = all_embeddings.to_data().to_vec().unwrap();
            
            // Sum embeddings for each card set on CPU
            let mut result_data = vec![0.0f32; batch_size * embed_dim];
            for i in 0..batch_size {
                let start = set_boundaries[i];
                let end = set_boundaries[i + 1];
                
                for card_idx in start..end {
                    for dim in 0..embed_dim {
                        result_data[i * embed_dim + dim] += embeddings_data[card_idx * embed_dim + dim];
                    }
                }
            }
            
            Tensor::<B, 1>::from_floats(result_data.as_slice(), device)
                .reshape([batch_size, embed_dim])
        } else {
            // All sets are empty
            Tensor::zeros([batch_size, embed_dim], device)
        };
        
        result_tensor
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank::*, Suit::*};
    type TestBackend = burn::backend::NdArray<f32>;
    
    #[test]
    fn test_card_encoder_init() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let _encoder = config.init::<TestBackend>(&device);
        // Successfully creating the encoder is sufficient test
    }
    
    #[test]
    fn test_embed_single_card() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let card = Card::new(Spades, Ace);
        let embedding = encoder.embed_card(card, &device);
        
        // Should produce [1, card_embed_dim] tensor
        let shape = embedding.shape();
        assert_eq!(shape.dims[0], 1);
        assert_eq!(shape.dims[1], config.card_embed_dim);
    }
    
    #[test]
    fn test_encode_empty_cardset() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let empty = CardSet::empty();
        let encoding = encoder.encode_cardset(empty, &device);
        
        let shape = encoding.shape();
        assert_eq!(shape.dims[0], 1);
        // Direct card embedding: 4-dim
        assert_eq!(shape.dims[1], 4);
        
        // Should be all zeros
        let data = encoding.to_data().to_vec::<f32>().unwrap();
        for &val in &data {
            assert_eq!(val, 0.0);
        }
    }
    
    #[test]
    fn test_encode_single_card_set() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let cards = CardSet::empty().insert(Card::new(Hearts, King));
        let encoding = encoder.encode_cardset(cards, &device);
        
        let shape = encoding.shape();
        assert_eq!(shape.dims[0], 1);
        assert_eq!(shape.dims[1], 4); // Direct card embedding: 4-dim
    }
    
    #[test]
    fn test_encode_multiple_cards() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let mut cards = CardSet::empty();
        cards = cards.insert(Card::new(Spades, Ace));
        cards = cards.insert(Card::new(Hearts, King));
        cards = cards.insert(Card::new(Diamonds, Queen));
        
        let encoding = encoder.encode_cardset(cards, &device);
        
        let shape = encoding.shape();
        assert_eq!(shape.dims[0], 1);
        assert_eq!(shape.dims[1], 4); // Direct card embedding: 4-dim
    }
    
    #[test]
    fn test_permutation_invariance() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let card1 = Card::new(Spades, Ace);
        let card2 = Card::new(Hearts, King);
        let card3 = Card::new(Diamonds, Queen);
        
        // Create two sets with same cards in different insertion order
        let set1 = CardSet::empty()
            .insert(card1)
            .insert(card2)
            .insert(card3);
        
        let set2 = CardSet::empty()
            .insert(card3)
            .insert(card1)
            .insert(card2);
        
        let enc1 = encoder.encode_cardset(set1, &device);
        let enc2 = encoder.encode_cardset(set2, &device);
        
        // Encodings should be identical (permutation invariant)
        let data1 = enc1.to_data().to_vec::<f32>().unwrap();
        let data2 = enc2.to_data().to_vec::<f32>().unwrap();
        
        for (v1, v2) in data1.iter().zip(data2.iter()) {
            assert!((*v1 - *v2).abs() < 1e-6, "Encodings differ: {} vs {}", v1, v2);
        }
    }
    
    #[test]
    fn test_different_cards_different_encodings() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let set1 = CardSet::empty().insert(Card::new(Spades, Ace));
        let set2 = CardSet::empty().insert(Card::new(Hearts, Two));
        
        let enc1 = encoder.encode_cardset(set1, &device);
        let enc2 = encoder.encode_cardset(set2, &device);
        
        let data1 = enc1.to_data().to_vec::<f32>().unwrap();
        let data2 = enc2.to_data().to_vec::<f32>().unwrap();
        
        // Encodings should be different
        let mut differs = false;
        for (v1, v2) in data1.iter().zip(data2.iter()) {
            if (*v1 - *v2).abs() > 1e-6 {
                differs = true;
                break;
            }
        }
        assert!(differs, "Different cards should produce different encodings");
    }
    
    #[test]
    fn test_batch_encoding() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let set1 = CardSet::empty().insert(Card::new(Spades, Ace));
        let set2 = CardSet::empty().insert(Card::new(Hearts, King));
        let set3 = CardSet::empty().insert(Card::new(Diamonds, Queen));
        
        let batch = vec![set1, set2, set3];
        let batch_encoding = encoder.encode_cardset_batch(&batch, &device);
        
        let shape = batch_encoding.shape();
        assert_eq!(shape.dims[0], 3);
        assert_eq!(shape.dims[1], 4); // Direct card embedding: 4-dim
    }
    
}

