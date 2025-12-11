#![allow(dead_code)]
// Generated at build time into OUT_DIR/hand_lut.rs
// We include the generated file to expose PHF static sets and provide accessors.
include!(concat!(env!("OUT_DIR"), "/hand_lut.rs"));

#[inline]
pub fn high_cards() -> &'static ::phf::Set<u64> {
    &HIGH_CARDS_SET
}
#[inline]
pub fn pairs() -> &'static ::phf::Set<u64> {
    &PAIRS_SET
}
#[inline]
pub fn trips() -> &'static ::phf::Set<u64> {
    &TRIPS_SET
}
#[inline]
pub fn quads() -> &'static ::phf::Set<u64> {
    &QUADS_SET
}
#[inline]
pub fn two_pairs() -> &'static ::phf::Set<u64> {
    &TWO_PAIRS_SET
}
#[inline]
pub fn full_houses() -> &'static ::phf::Set<u64> {
    &FULL_HOUSES_SET
}
#[inline]
pub fn straights() -> &'static ::phf::Set<u64> {
    &STRAIGHTS_SET
}
#[inline]
pub fn straight_flushes() -> &'static ::phf::Set<u64> {
    &STRAIGHT_FLUSHES_SET
}
#[inline]
pub fn flushes() -> &'static ::phf::Set<u64> {
    &FLUSHES_SET
}
