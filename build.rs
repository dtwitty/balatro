use std::env;
use std::fs;
use std::path::PathBuf;

const NUM_CARDS: usize = 52;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum HandType {
    HighCard = 0,
    Pair = 1,
    TwoPair = 2,
    ThreeOfAKind = 3,
    Straight = 4,
    Flush = 5,
    FullHouse = 6,
    FourOfAKind = 7,
    StraightFlush = 8,
}

fn get_rank(card_idx: usize) -> usize {
    card_idx / 4
}

fn get_suit(card_idx: usize) -> usize {
    card_idx % 4
}

fn mask_to_cards(mask: u64) -> Vec<usize> {
    let mut cards = Vec::new();
    for card_idx in 0..NUM_CARDS {
        if mask & (1u64 << card_idx) != 0 {
            cards.push(card_idx);
        }
    }
    cards
}

fn classify_and_find_scoring_cards(mask: u64) -> (HandType, u64) {
    let cards = mask_to_cards(mask);
    let num_cards = cards.len();
    
    if num_cards == 0 {
        return (HandType::HighCard, 0);
    }
    
    let mut rank_counts = [0u8; 13];
    let mut suit_counts = [0u8; 4];
    let mut cards_by_rank: [Vec<usize>; 13] = Default::default();
    let mut cards_by_suit: [Vec<usize>; 4] = Default::default();
    
    for &card_idx in &cards {
        let rank = get_rank(card_idx);
        let suit = get_suit(card_idx);
        rank_counts[rank] += 1;
        suit_counts[suit] += 1;
        cards_by_rank[rank].push(card_idx);
        cards_by_suit[suit].push(card_idx);
    }
    
    if num_cards == 5 {
        let is_flush = suit_counts.iter().any(|&c| c == 5);
        let ranks_present: Vec<usize> = rank_counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(r, _)| r)
            .collect();
        
        let is_straight = if ranks_present.len() == 5 {
            let mut sorted = ranks_present.clone();
            sorted.sort_unstable();
            sorted.windows(2).all(|w| w[1] == w[0] + 1)
        } else {
            false
        };
        
        if is_straight && is_flush {
            return (HandType::StraightFlush, mask);
        }
        
        let mut counts_vec: Vec<u8> = rank_counts.iter().copied().filter(|&c| c > 0).collect();
        counts_vec.sort_unstable_by(|a, b| b.cmp(a));
        
        match counts_vec.as_slice() {
            [4, 1] => {
                let quad_rank = rank_counts.iter().position(|&c| c == 4).unwrap();
                let scoring_mask = cards_by_rank[quad_rank].iter()
                    .fold(0u64, |acc, &c| acc | (1u64 << c));
                return (HandType::FourOfAKind, scoring_mask);
            }
            [3, 2] => return (HandType::FullHouse, mask),
            [3, 1, 1] => {
                let trip_rank = rank_counts.iter().position(|&c| c == 3).unwrap();
                let scoring_mask = cards_by_rank[trip_rank].iter()
                    .fold(0u64, |acc, &c| acc | (1u64 << c));
                return (HandType::ThreeOfAKind, scoring_mask);
            }
            [2, 2, 1] => {
                let pair_ranks: Vec<usize> = rank_counts.iter()
                    .enumerate()
                    .filter(|&(_, &c)| c == 2)
                    .map(|(r, _)| r)
                    .collect();
                let scoring_mask = pair_ranks.iter()
                    .flat_map(|&r| &cards_by_rank[r])
                    .fold(0u64, |acc, &c| acc | (1u64 << c));
                return (HandType::TwoPair, scoring_mask);
            }
            [2, 1, 1, 1] => {
                let pair_rank = rank_counts.iter().position(|&c| c == 2).unwrap();
                let scoring_mask = cards_by_rank[pair_rank].iter()
                    .fold(0u64, |acc, &c| acc | (1u64 << c));
                return (HandType::Pair, scoring_mask);
            }
            _ if is_flush => return (HandType::Flush, mask),
            _ if is_straight => return (HandType::Straight, mask),
            _ => {}
        }
    }
    
    if num_cards >= 4 {
        if let Some(quad_rank) = rank_counts.iter().enumerate().find(|(_, c)| **c == 4).map(|(r, _)| r) {
            let scoring_mask = cards_by_rank[quad_rank].iter()
                .fold(0u64, |acc, &c| acc | (1u64 << c));
            return (HandType::FourOfAKind, scoring_mask);
        }
        
        if let Some(pair1_rank) = rank_counts.iter().enumerate().filter(|(_, c)| **c == 2).map(|(r, _)| r).next() {
            if let Some(pair2_rank) = rank_counts.iter().enumerate().filter(|(_, c)| **c == 2).map(|(r, _)| r).skip(1).next() {
                let scoring_mask = cards_by_rank[pair1_rank].iter()
                    .chain(cards_by_rank[pair2_rank].iter())
                    .fold(0u64, |acc, &c| acc | (1u64 << c));
                return (HandType::TwoPair, scoring_mask);
            }
        }
    }
    
    if num_cards >= 3 {
        if let Some(trip_rank) = rank_counts.iter().enumerate().find(|(_, c)| **c == 3).map(|(r, _)| r) {
            let scoring_mask = cards_by_rank[trip_rank].iter()
                .fold(0u64, |acc, &c| acc | (1u64 << c));
            return (HandType::ThreeOfAKind, scoring_mask);
        }
    }
    
    if num_cards >= 2 {
        if let Some(pair_rank) = rank_counts.iter().enumerate().find(|(_, c)| **c == 2).map(|(r, _)| r) {
            let scoring_mask = cards_by_rank[pair_rank].iter()
                .fold(0u64, |acc, &c| acc | (1u64 << c));
            return (HandType::Pair, scoring_mask);
        }
    }
    
    let max_rank = cards.iter().map(|&c| get_rank(c)).max().unwrap();
    let high_card = cards_by_rank[max_rank][0];
    (HandType::HighCard, 1u64 << high_card)
}

fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    if k == 0 || k == n {
        return 1;
    }
    let k = k.min(n - k);
    let mut result = 1usize;
    for i in 0..k {
        result = result * (n - i) / (i + 1);
    }
    result
}

fn combination_to_index(cards: &[usize], _k: usize) -> usize {
    let mut sorted = cards.to_vec();
    sorted.sort_unstable();
    
    let mut index = 0;
    for (i, &card) in sorted.iter().enumerate() {
        index += binomial(card, i + 1);
    }
    index
}

fn generate_combinations_for_size(k: usize) -> Vec<(usize, Vec<usize>, HandType, u64)> {
    let mut results = Vec::new();
    
    fn recurse(
        cards: &mut Vec<usize>,
        start: usize,
        k: usize,
        results: &mut Vec<(usize, Vec<usize>, HandType, u64)>,
    ) {
        if cards.len() == k {
            let mut mask = 0u64;
            for &card in cards.iter() {
                mask |= 1u64 << card;
            }
            let (hand_type, scoring_mask) = classify_and_find_scoring_cards(mask);
            let index = combination_to_index(cards, k);
            results.push((index, cards.clone(), hand_type, scoring_mask));
            return;
        }
        
        for card in start..NUM_CARDS {
            cards.push(card);
            recurse(cards, card + 1, k, results);
            cards.pop();
        }
    }
    
    let mut cards = Vec::new();
    recurse(&mut cards, 0, k, &mut results);
    results
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let dest_path = out_dir.join("hand_lut.rs");
    
    let mut file = String::new();
    file.push_str("// Auto-generated lookup tables for all hand sizes.\n");
    file.push_str("// Do not edit manually.\n\n");
    
    let mut total_entries = 0;
    
    for hand_size in 1..=5 {
        println!("Generating {}-card combinations...", hand_size);
        let mut combinations = generate_combinations_for_size(hand_size);
        combinations.sort_by_key(|(idx, _, _, _)| *idx);
        
        let num_combinations = binomial(NUM_CARDS, hand_size);
        assert_eq!(combinations.len(), num_combinations);
        println!("Generated {} combinations for size {}", num_combinations, hand_size);
        
        let mut hand_types = vec![0u8; num_combinations];
        let mut scoring_masks = vec![0u64; num_combinations];
        
        for (idx, _, hand_type, scoring_mask) in combinations.iter() {
            hand_types[*idx] = *hand_type as u8;
            scoring_masks[*idx] = *scoring_mask;
        }
        
        file.push_str(&format!("// {}-card hands: {} combinations\n", hand_size, num_combinations));
        file.push_str(&format!("pub static HAND_TYPES_{}: &[u8; {}] = &[", hand_size, num_combinations));
        
        for (i, &ht) in hand_types.iter().enumerate() {
            if i % 16 == 0 {
                file.push_str("\n    ");
            }
            file.push_str(&ht.to_string());
            file.push(',');
        }
        file.push_str("\n];\n\n");
        
        file.push_str(&format!("pub static SCORING_MASKS_{}: &[u64; {}] = &[", hand_size, num_combinations));
        
        for (i, &mask) in scoring_masks.iter().enumerate() {
            if i % 4 == 0 {
                file.push_str("\n    ");
            }
            file.push_str(&format!("0x{:016x}", mask));
            file.push(',');
        }
        file.push_str("\n];\n\n");
        
        total_entries += num_combinations;
    }
    
    println!("Total entries generated: {}", total_entries);
    
    fs::write(&dest_path, file).unwrap();
    println!("cargo:rerun-if-changed=build.rs");
}
