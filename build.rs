use std::env;
use std::fs;
use std::path::PathBuf;

const NUM_CARDS: usize = 52;
const HAND_SIZE: usize = 5;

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

fn classify_hand(mask: u64) -> HandType {
    let mut rank_counts = [0u8; 13];
    let mut suit_counts = [0u8; 4];
    
    for card_idx in 0..NUM_CARDS {
        if mask & (1u64 << card_idx) != 0 {
            let rank = card_idx / 4;
            let suit = card_idx % 4;
            rank_counts[rank] += 1;
            suit_counts[suit] += 1;
        }
    }
    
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
        let is_sequential = sorted.windows(2).all(|w| w[1] == w[0] + 1);
        is_sequential
    } else {
        false
    };
    
    if is_straight && is_flush {
        return HandType::StraightFlush;
    }
    
    let mut counts_vec: Vec<u8> = rank_counts.iter().copied().filter(|&c| c > 0).collect();
    counts_vec.sort_unstable_by(|a, b| b.cmp(a));
    
    match counts_vec.as_slice() {
        [4, 1] => HandType::FourOfAKind,
        [3, 2] => HandType::FullHouse,
        [3, 1, 1] => HandType::ThreeOfAKind,
        [2, 2, 1] => HandType::TwoPair,
        [2, 1, 1, 1] => HandType::Pair,
        _ if is_flush => HandType::Flush,
        _ if is_straight => HandType::Straight,
        _ => HandType::HighCard,
    }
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

fn combination_to_index(cards: &[usize; HAND_SIZE]) -> usize {
    let mut sorted = *cards;
    sorted.sort_unstable();
    
    let mut index = 0;
    for (i, &card) in sorted.iter().enumerate() {
        if i > 0 && card <= sorted[i - 1] {
            panic!("Duplicate or unsorted cards");
        }
        index += binomial(card, i + 1);
    }
    index
}

fn generate_all_combinations() -> Vec<(usize, [usize; HAND_SIZE], HandType)> {
    let mut results = Vec::new();
    
    fn recurse(
        cards: &mut Vec<usize>,
        start: usize,
        results: &mut Vec<(usize, [usize; HAND_SIZE], HandType)>,
    ) {
        if cards.len() == HAND_SIZE {
            let cards_arr: [usize; HAND_SIZE] = cards.as_slice().try_into().unwrap();
            let mut mask = 0u64;
            for &card in cards.iter() {
                mask |= 1u64 << card;
            }
            let hand_type = classify_hand(mask);
            let index = combination_to_index(&cards_arr);
            results.push((index, cards_arr, hand_type));
            return;
        }
        
        for card in start..NUM_CARDS {
            cards.push(card);
            recurse(cards, card + 1, results);
            cards.pop();
        }
    }
    
    let mut cards = Vec::new();
    recurse(&mut cards, 0, &mut results);
    results
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let dest_path = out_dir.join("hand_lut.rs");
    
    println!("Generating all 5-card combinations...");
    let mut combinations = generate_all_combinations();
    combinations.sort_by_key(|(idx, _, _)| *idx);
    
    let num_combinations = binomial(NUM_CARDS, HAND_SIZE);
    assert_eq!(combinations.len(), num_combinations);
    println!("Generated {} combinations", num_combinations);
    
    let mut hand_types = vec![0u8; num_combinations];
    for (idx, _, hand_type) in combinations.iter() {
        hand_types[*idx] = *hand_type as u8;
    }
    
    let mut file = String::new();
    file.push_str("// Auto-generated lookup table for 5-card hand types.\n");
    file.push_str("// Do not edit manually.\n");
    file.push_str("// Total combinations: ");
    file.push_str(&num_combinations.to_string());
    file.push_str("\n\n");
    
    file.push_str("pub static HAND_TYPES: &[u8; ");
    file.push_str(&num_combinations.to_string());
    file.push_str("] = &[");
    
    for (i, &ht) in hand_types.iter().enumerate() {
        if i % 16 == 0 {
            file.push_str("\n    ");
        }
        file.push_str(&ht.to_string());
        file.push(',');
    }
    
    file.push_str("\n];\n");
    
    fs::write(&dest_path, file).unwrap();
    println!("cargo:rerun-if-changed=build.rs");
}
