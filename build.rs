use std::env;
use std::fs;
use std::path::PathBuf;

fn bit(rank: usize, suit: usize) -> u64 {
    1u64 << (rank * 4 + suit)
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let dest_path = out_dir.join("hand_lut.rs");

    // HIGH CARDS
    let mut high_cards: Vec<u64> = Vec::with_capacity(52);
    for r in 0..13 {
        for s in 0..4 {
            high_cards.push(bit(r, s));
        }
    }

    // PAIRS (2 of same rank)
    let mut pairs: Vec<u64> = Vec::with_capacity(13 * 6);
    for r in 0..13 {
        for a in 0..4 {
            for b in (a + 1)..4 {
                pairs.push(bit(r, a) | bit(r, b));
            }
        }
    }

    // TRIPS (3 of same rank)
    let mut trips: Vec<u64> = Vec::with_capacity(13 * 4);
    for r in 0..13 {
        for a in 0..4 {
            for b in (a + 1)..4 {
                for c in (b + 1)..4 {
                    trips.push(bit(r, a) | bit(r, b) | bit(r, c));
                }
            }
        }
    }

    // QUADS (4 of same rank)
    let mut quads: Vec<u64> = Vec::with_capacity(13);
    for r in 0..13 {
        let mut m = 0u64;
        for s in 0..4 { m |= bit(r, s); }
        quads.push(m);
    }

    // TWO PAIR (2 of rank A + 2 of rank B)
    let mut two_pairs: Vec<u64> = Vec::new();
    for r1 in 0..13 {
        for r2 in (r1 + 1)..13 {
            for a1 in 0..4 {
                for b1 in (a1 + 1)..4 {
                    let p1 = bit(r1, a1) | bit(r1, b1);
                    for a2 in 0..4 {
                        for b2 in (a2 + 1)..4 {
                            let p2 = bit(r2, a2) | bit(r2, b2);
                            two_pairs.push(p1 | p2);
                        }
                    }
                }
            }
        }
    }

    // FULL HOUSES (3 of rank A + 2 of rank B)
    let mut full_houses: Vec<u64> = Vec::new();
    for r3 in 0..13 {
        for r2 in 0..13 {
            if r2 == r3 { continue; }
            for a in 0..4 {
                for b in (a + 1)..4 {
                    for c in (b + 1)..4 {
                        let triple = bit(r3, a) | bit(r3, b) | bit(r3, c);
                        for d in 0..4 {
                            for e in (d + 1)..4 {
                                let pair = bit(r2, d) | bit(r2, e);
                                full_houses.push(triple | pair);
                            }
                        }
                    }
                }
            }
        }
    }

    // STRAIGHTS sequences (indices):
    // 2-6, 3-7, 4-8, 5-9, 6-10, 7-11, 8-12, 9-13(K) and Ten..Ace (0,9,10,11,12)
    let mut straight_seqs: Vec<[usize;5]> = Vec::new();
    for start in 1..=8 { // 1..8 inclusive -> 2..6 through 9..K
        straight_seqs.push([start, start+1, start+2, start+3, start+4]);
    }
    straight_seqs.push([0, 9, 10, 11, 12]); // Ten..Ace

    // STRAIGHTS (any suits)
    let mut straights: Vec<u64> = Vec::new();
    for seq in &straight_seqs {
        for s0 in 0..4 {
            for s1 in 0..4 {
                for s2 in 0..4 {
                    for s3 in 0..4 {
                        for s4 in 0..4 {
                            let mut m = 0u64;
                            m |= bit(seq[0], s0);
                            m |= bit(seq[1], s1);
                            m |= bit(seq[2], s2);
                            m |= bit(seq[3], s3);
                            m |= bit(seq[4], s4);
                            straights.push(m);
                        }
                    }
                }
            }
        }
    }

    // STRAIGHT FLUSHES (same suit across sequence)
    let mut straight_flushes: Vec<u64> = Vec::new();
    for seq in &straight_seqs {
        for s in 0..4 {
            let mut m = 0u64;
            for i in 0..5 { m |= bit(seq[i], s); }
            straight_flushes.push(m);
        }
    }

    // FLUSHES (any 5 ranks in same suit)
    let mut flushes: Vec<u64> = Vec::new();
    for s in 0..4 {
        for r0 in 0..(13 - 4) {           // choose 5 ranks in increasing order
            for r1 in (r0 + 1)..(13 - 3) {
                for r2 in (r1 + 1)..(13 - 2) {
                    for r3 in (r2 + 1)..(13 - 1) {
                        for r4 in (r3 + 1)..13 {
                            let m = bit(r0, s)
                                | bit(r1, s)
                                | bit(r2, s)
                                | bit(r3, s)
                                | bit(r4, s);
                            flushes.push(m);
                        }
                    }
                }
            }
        }
    }

    // sort and dedup for deterministic output
    let mut dedup_sort = |v: &mut Vec<u64>| {
        v.sort_unstable();
        v.dedup();
    };
    dedup_sort(&mut high_cards);
    dedup_sort(&mut pairs);
    dedup_sort(&mut trips);
    dedup_sort(&mut quads);
    dedup_sort(&mut two_pairs);
    dedup_sort(&mut full_houses);
    dedup_sort(&mut straights);
    dedup_sort(&mut straight_flushes);
    dedup_sort(&mut flushes);

    let mut file = String::new();

    fn emit_array(name: &str, data: &[u64], file: &mut String) {
        file.push_str(&format!("pub const {}: &[u64] = &[\n", name));
        // chunk lines for readability
        for chunk in data.chunks(8) {
            let line = chunk
                .iter()
                .map(|x| format!("0x{:016x}", x))
                .collect::<Vec<_>>()
                .join(", ");
            file.push_str("    ");
            file.push_str(&line);
            file.push_str(",\n");
        }
        file.push_str("];\n\n");
    }

    emit_array("HIGH_CARDS", &high_cards, &mut file);
    emit_array("PAIRS", &pairs, &mut file);
    emit_array("TRIPS", &trips, &mut file);
    emit_array("QUADS", &quads, &mut file);
    emit_array("TWO_PAIRS", &two_pairs, &mut file);
    emit_array("FULL_HOUSES", &full_houses, &mut file);
    emit_array("STRAIGHTS", &straights, &mut file);
    emit_array("STRAIGHT_FLUSHES", &straight_flushes, &mut file);
    emit_array("FLUSHES", &flushes, &mut file);

    fs::write(&dest_path, file).unwrap();

    // Invalidate when this build script changes
    println!("cargo:rerun-if-changed=build.rs");
}
