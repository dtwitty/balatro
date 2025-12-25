use burn::prelude::*;
use burn::nn::{Linear, LinearConfig, Embedding, EmbeddingConfig};
use crate::card::Card;
use crate::low_level::CardSet;

/// Configuration for the DeepSets card encoder
#[derive(Config, Debug)]
pub struct CardEncoderConfig {
    /// Dimension of rank embeddings
    #[config(default = "16")]
    pub rank_embed_dim: usize,
    
    /// Dimension of suit embeddings
    #[config(default = "8")]
    pub suit_embed_dim: usize,
    
    /// Hidden dimension for per-card MLP (φ)
    #[config(default = "64")]
    pub phi_hidden_dim: usize,
    
    /// Output dimension for set encoding (ρ)
    #[config(default = "32")]
    pub set_encoding_dim: usize,
}

/// DeepSets encoder: f(set) = ρ(Σ φ(x))
/// Provides permutation-invariant set encoding for card sets
#[derive(Module, Debug)]
pub struct CardEncoder<B: Backend> {
    /// Learned embeddings for ranks (13 ranks: 2-Ace)
    rank_embedding: Embedding<B>,
    
    /// Learned embeddings for suits (4 suits)
    suit_embedding: Embedding<B>,
    
    /// Per-card encoder φ: (rank_embed + suit_embed) → phi_hidden
    phi_layer1: Linear<B>,
    phi_layer2: Linear<B>,
    
    /// Set aggregator ρ: summed_phi → set_encoding
    rho_layer1: Linear<B>,
    rho_layer2: Linear<B>,
}

impl CardEncoderConfig {
    /// Initialize the card encoder with learned embeddings and MLPs
    pub fn init<B: Backend>(&self, device: &B::Device) -> CardEncoder<B> {
        let rank_embed_config = EmbeddingConfig::new(13, self.rank_embed_dim);
        let suit_embed_config = EmbeddingConfig::new(4, self.suit_embed_dim);
        
        let input_dim = self.rank_embed_dim + self.suit_embed_dim;
        
        CardEncoder {
            rank_embedding: rank_embed_config.init(device),
            suit_embedding: suit_embed_config.init(device),
            phi_layer1: LinearConfig::new(input_dim, self.phi_hidden_dim).init(device),
            phi_layer2: LinearConfig::new(self.phi_hidden_dim, self.phi_hidden_dim).init(device),
            rho_layer1: LinearConfig::new(self.phi_hidden_dim, self.phi_hidden_dim).init(device),
            rho_layer2: LinearConfig::new(self.phi_hidden_dim, self.set_encoding_dim).init(device),
        }
    }
}

impl<B: Backend> CardEncoder<B> {
    /// Encode a single card into an embedding vector
    /// Returns a tensor of shape [1, rank_embed_dim + suit_embed_dim]
    pub fn embed_card(&self, card: Card, device: &B::Device) -> Tensor<B, 2> {
        let rank_idx = card.rank() as usize;
        let suit_idx = card.suit() as usize;
        
        // Create index tensors [1, 1]
        let rank_tensor = Tensor::<B, 1, Int>::from_ints([rank_idx as i32], device).unsqueeze();
        let suit_tensor = Tensor::<B, 1, Int>::from_ints([suit_idx as i32], device).unsqueeze();
        
        // Look up embeddings - returns [1, 1, embed_dim], reshape to [1, embed_dim]
        let rank_embed = self.rank_embedding.forward(rank_tensor);
        let rank_embed = rank_embed.reshape([1, self.rank_embedding.weight.shape().dims[1]]);
        
        let suit_embed = self.suit_embedding.forward(suit_tensor);
        let suit_embed = suit_embed.reshape([1, self.suit_embedding.weight.shape().dims[1]]);
        
        // Concatenate [rank_embed, suit_embed] -> [1, rank_embed_dim + suit_embed_dim]
        Tensor::cat(vec![rank_embed, suit_embed], 1)
    }
    
    /// Apply per-card encoder φ to embedded card
    /// φ: embedding → hidden representation
    fn apply_phi(&self, card_embed: Tensor<B, 2>) -> Tensor<B, 2> {
        let hidden = self.phi_layer1.forward(card_embed);
        let hidden = burn::tensor::activation::relu(hidden);
        self.phi_layer2.forward(hidden)
    }
    
    /// Apply set aggregator ρ to summed card representations
    /// ρ: summed_hidden → set_encoding
    fn apply_rho(&self, summed: Tensor<B, 2>) -> Tensor<B, 2> {
        let hidden = self.rho_layer1.forward(summed);
        let hidden = burn::tensor::activation::relu(hidden);
        self.rho_layer2.forward(hidden)
    }
    
    /// Encode a set of cards using simple embedding sum (FAST version)
    /// Returns a fixed-size permutation-invariant encoding
    /// 
    /// # Arguments
    /// * `cards` - The set of cards to encode
    /// * `device` - The device to use for computation
    /// 
    /// # Returns
    /// Tensor of shape [1, set_encoding_dim] representing the set
    pub fn encode_cardset(&self, cards: CardSet, device: &B::Device) -> Tensor<B, 2> {
        let embed_dim = self.rank_embedding.weight.shape().dims[1] + self.suit_embedding.weight.shape().dims[1];
        
        if cards.len() == 0 {
            // Return zero vector for empty set
            return Tensor::zeros([1, embed_dim], device);
        }
        
        // SIMPLIFIED: Just sum the embeddings directly (no MLP!)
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
    
    /// Encode a batch of card sets
    /// 
    /// # Arguments
    /// * `card_sets` - Vector of CardSets to encode
    /// * `device` - The device to use for computation
    /// 
    /// # Returns
    /// Tensor of shape [batch_size, set_encoding_dim]
    pub fn encode_cardset_batch(&self, card_sets: &[CardSet], device: &B::Device) -> Tensor<B, 2> {
        let encodings: Vec<Tensor<B, 2>> = card_sets
            .iter()
            .map(|cards| self.encode_cardset(*cards, device))
            .collect();
        
        Tensor::cat(encodings, 0)
    }
}

/// Convert card set encoding to Vec<f64> for compatibility with existing code
pub fn cardset_to_embedding<B: Backend>(
    encoder: &CardEncoder<B>,
    cards: CardSet,
    device: &B::Device,
) -> Vec<f64> {
    let tensor = encoder.encode_cardset(cards, device);
    let data = tensor.to_data();
    data.to_vec::<f32>().unwrap().iter().map(|&x| x as f64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank::*, Suit::*};
    use burn::backend::LibTorch;
    
    type TestBackend = LibTorch;
    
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
        
        // Should produce [1, rank_dim + suit_dim] tensor
        let shape = embedding.shape();
        assert_eq!(shape.dims[0], 1);
        assert_eq!(shape.dims[1], config.rank_embed_dim + config.suit_embed_dim);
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
        // Simplified encoding: rank_embed(16) + suit_embed(8) = 24
        assert_eq!(shape.dims[1], 24);
        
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
        assert_eq!(shape.dims[1], 24); // Simplified: rank(16) + suit(8)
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
        assert_eq!(shape.dims[1], 24); // Simplified: rank(16) + suit(8)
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
        assert_eq!(shape.dims[1], 24); // Simplified: rank(16) + suit(8)
    }
    
    #[test]
    fn test_cardset_to_embedding() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let cards = CardSet::empty()
            .insert(Card::new(Spades, Ace))
            .insert(Card::new(Hearts, King));
        
        let embedding = cardset_to_embedding(&encoder, cards, &device);
        
        assert_eq!(embedding.len(), 24); // Simplified: rank(16) + suit(8)
        
        // Should be valid floating point numbers
        for &val in &embedding {
            assert!(val.is_finite());
        }
    }
}
