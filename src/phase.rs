//! F_65 65-위상 정규 대표표(const) 및 디오판토스 접기 (spec §3.3, Rust spec §4).
//!
//! Folding vectors `u1 = (8, 1)`, `u2 = (-1, 8)`, `det = 65`. Exact identity:
//! `3^b 5^d = 3^b0 5^d0 · 2^(15 k1 + 17 k2) · (32805/32768)^k1 · (390625/393216)^k2`.

use crate::bigint::{BigInt, BigRat};
use crate::status::RoundingMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseEntry {
    /// -4..=4
    pub b0: i8,
    /// -4..=4
    pub d0: i8,
    /// exact integer `3^(b0+4) * 5^(d0+4) <= 854_296_875`
    pub int_mul: u32,
}

pub const PHASE_COUNT: usize = 65;
/// Hot `phase_idx` special states (65..=127).
pub const PHASE_EMPTY: u8 = 65;
pub const PHASE_ENTIRE: u8 = 66;
/// Promotion constant `I(0,0) = 3^4 5^4` used by the mixed-phase accumulator.
pub const PURE_PROMOTION: u32 = 50_625;
/// Hot lazy exponent window (spec §3.3 / v9.1 fix #8).
pub const LAZY_LIMIT: i32 = 64;

const fn ipow(base: u64, e: u32) -> u64 {
    let mut r = 1u64;
    let mut i = 0;
    while i < e {
        r *= base;
        i += 1;
    }
    r
}

const fn key_less(n1: i32, b1: i32, d1: i32, n2: i32, b2: i32, d2: i32) -> bool {
    if n1 != n2 {
        return n1 < n2;
    }
    if b1 != b2 {
        return b1 < b2;
    }
    d1 < d2
}

const fn build_table() -> [PhaseEntry; PHASE_COUNT] {
    let mut t = [PhaseEntry { b0: 0, d0: 0, int_mul: 0 }; PHASE_COUNT];
    let mut set = [false; PHASE_COUNT];
    let mut b = -4i32;
    while b <= 4 {
        let mut d = -4i32;
        while d <= 4 {
            let idx = (8 * b + d).rem_euclid(65) as usize;
            let better = if !set[idx] {
                true
            } else {
                let ob = t[idx].b0 as i32;
                let od = t[idx].d0 as i32;
                key_less(b * b + d * d, b, d, ob * ob + od * od, ob, od)
            };
            if better {
                set[idx] = true;
                t[idx] = PhaseEntry {
                    b0: b as i8,
                    d0: d as i8,
                    int_mul: (ipow(3, (b + 4) as u32) * ipow(5, (d + 4) as u32)) as u32,
                };
            }
            d += 1;
        }
        b += 1;
    }
    t
}

/// Unique representative table indexed by `phi(b, d) = (8b + d) mod 65`.
pub static PHASE_TABLE: [PhaseEntry; PHASE_COUNT] = build_table();

/// `phi(b, d) = (8b + d) mod 65`.
pub fn phase_index(b: i64, d: i64) -> usize {
    (8 * b + d).rem_euclid(65) as usize
}

/// Result of a Diophantine fold `(b, d) -> (b0, d0) + k1 u1 + k2 u2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fold {
    pub idx: u8,
    pub b0: i8,
    pub d0: i8,
    pub k1: i64,
    pub k2: i64,
    /// binary exponent shift `15 k1 + 17 k2`
    pub delta_a: i64,
}

/// Fold an arbitrary `(b, d)` onto its F_65 representative. `k1, k2` are exact.
pub fn fold_phase(b: i64, d: i64) -> Fold {
    let idx = phase_index(b, d);
    let e = PHASE_TABLE[idx];
    let db = b - e.b0 as i64;
    let dd = d - e.d0 as i64;
    let k1 = (8 * db + dd) / 65;
    let k2 = (-db + 8 * dd) / 65;
    debug_assert_eq!((8 * db + dd) % 65, 0);
    debug_assert_eq!((-db + 8 * dd) % 65, 0);
    Fold { idx: idx as u8, b0: e.b0, d0: e.d0, k1, k2, delta_a: 15 * k1 + 17 * k2 }
}

/// Exact correction factor `(32805/32768)^k1 · (390625/393216)^k2`.
pub fn fold_correction(k1: i64, k2: i64) -> BigRat {
    let r1 = BigRat::ratio(32_805, 32_768).unwrap_or_default();
    let r2 = BigRat::ratio(390_625, 393_216).unwrap_or_default();
    let p = |r: &BigRat, k: i64| -> BigRat {
        let base = if k >= 0 { r.clone() } else { r.recip().unwrap_or_default() };
        BigRat::new(base.numer().pow(k.unsigned_abs() as u32), base.denom().pow(k.unsigned_abs() as u32))
            .unwrap_or_default()
    };
    p(&r1, k1) * p(&r2, k2)
}

/// Exact phase factor `3^b0 5^d0` of a representative index.
pub fn phase_factor(idx: u8) -> BigRat {
    match PHASE_TABLE.get(idx as usize) {
        Some(e) => BigRat::pow235(0, e.b0 as i64, e.d0 as i64),
        None => BigRat::one(),
    }
}

/// Upward binary64 bound `phi_up(idx) >= φ = 3^b0 5^d0` of a representative's
/// phase factor (`φ = int_mul / 3^4 5^4`). Exact when `φ` is an integer
/// (`b0, d0 >= 0`, including pure phase 0). Otherwise the quotient of two exact
/// integers is faithfully rounded in every IEEE mode, so one `next_up` bounds it.
#[inline]
pub fn phi_up(idx: u8) -> f64 {
    if idx == 0 {
        return 1.0;
    }
    match PHASE_TABLE.get(idx as usize) {
        Some(e) => {
            let q = e.int_mul as f64 / PURE_PROMOTION as f64;
            if e.b0 >= 0 && e.d0 >= 0 {
                q
            } else {
                q.next_up()
            }
        }
        None => 1.0,
    }
}

/// Hot-layer ball fold. Radii are **absolute** (spec §1.2): the hot value
/// `B((h + h_lo)·3^b 5^d, r)` is rewritten as `B(h'·3^b0 5^d0, r')` with
/// `h' = RN((h + h_lo)·2^Δa·corr)` and `r' = RU(r + |h'·3^b0 5^d0 - center|)`.
/// Only the center changes unit; the radius only grows by the exact center
/// rounding error. `None` if `h'`/`r'` leave binary64 range.
pub fn fold_hot(h: f64, h_lo: f64, r: f64, b: i64, d: i64) -> Option<(f64, f64, u8)> {
    let f = fold_phase(b, d);
    let scale = fold_correction(f.k1, f.k2).mul_pow2(f.delta_a);
    let hx = (BigRat::from_f64(h)? + BigRat::from_f64(h_lo)?) * &scale;
    let h2 = hx.to_f64(RoundingMode::Rne);
    if !h2.is_finite() {
        return None;
    }
    let err = (&hx - &BigRat::from_f64(h2)?).abs() * phase_factor(f.idx);
    let r2 = (BigRat::from_f64(r)? + err).to_f64(RoundingMode::Ru);
    if !r2.is_finite() {
        return None;
    }
    Some((h2, r2, f.idx))
}

/// Exact integer promotion `I(b0, d0)` as a BigInt.
pub fn int_mul(idx: u8) -> BigInt {
    BigInt::from_u64(PHASE_TABLE.get(idx as usize).map(|e| e.int_mul).unwrap_or(PURE_PROMOTION) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn table_is_complete_and_matches_spec_constants() {
        let max = PHASE_TABLE.iter().map(|e| e.int_mul).max().unwrap();
        assert_eq!(max, 854_296_875);
        assert!(max < (1 << 30));
        assert_eq!(PHASE_TABLE[0], PhaseEntry { b0: 0, d0: 0, int_mul: PURE_PROMOTION });
        for (i, e) in PHASE_TABLE.iter().enumerate() {
            assert_eq!(phase_index(e.b0 as i64, e.d0 as i64), i);
            assert!(e.int_mul > 0);
        }
    }

    #[test]
    fn worst_octave_gap_is_1_over_161() {
        // normalise every representative 3^b0 5^d0 into [1, 2)
        let mut v: Vec<BigRat> = PHASE_TABLE
            .iter()
            .map(|e| {
                let x = BigRat::pow235(0, e.b0 as i64, e.d0 as i64);
                let k = x.floor_log2_abs().unwrap();
                x.mul_pow2(-k)
            })
            .collect();
        v.sort();
        let mut worst = BigRat::zero();
        let mut argmax: Vec<(BigRat, BigRat)> = Vec::new();
        for i in 0..v.len() {
            let p = v[i].clone();
            let q = if i + 1 < v.len() { v[i + 1].clone() } else { v[0].mul_pow2(1) };
            let g = (&q - &p).checked_div(&(&q + &p)).unwrap();
            if g > worst {
                worst = g;
                argmax.clear();
            }
            if (&q - &p).checked_div(&(&q + &p)).unwrap() == worst {
                argmax.push((p, q));
            }
        }
        assert_eq!(worst, BigRat::ratio(1, 161).unwrap());
        // the spec's gap [160/81, 2] attains it (tied with its mirror [1, 81/80])
        assert!(argmax.contains(&(BigRat::ratio(160, 81).unwrap(), BigRat::from_i64(2))));
        assert!(argmax.contains(&(BigRat::one(), BigRat::ratio(81, 80).unwrap())));
    }

    #[test]
    fn fold_identity_is_exact() {
        for &(b, d) in &[(0i64, 0i64), (100, -37), (-4096, 4096), (65, 1), (-200, -300), (7, 7)] {
            let f = fold_phase(b, d);
            let lhs = BigRat::pow235(0, b, d);
            let rhs = BigRat::pow235(f.delta_a, f.b0 as i64, f.d0 as i64) * fold_correction(f.k1, f.k2);
            assert_eq!(lhs, rhs, "fold of ({b},{d})");
            assert_eq!(f.b0 as i64 + 8 * f.k1 - f.k2, b);
            assert_eq!(f.d0 as i64 + f.k1 + 8 * f.k2, d);
        }
    }

    #[test]
    fn fold_hot_contains_value() {
        let r_in = 1e-9;
        let (h, r, idx) = fold_hot(1.5, 0.0, r_in, 70, -3).unwrap();
        let exact = BigRat::from_f64(1.5).unwrap() * BigRat::pow235(0, 70, -3);
        let c = BigRat::from_f64(h).unwrap() * phase_factor(idx);
        // radius is absolute: it must cover the input radius plus the center error
        let rad = BigRat::from_f64(r).unwrap();
        assert!(&(exact - c).abs() + &BigRat::from_f64(r_in).unwrap() <= rad);
    }

    #[test]
    fn phi_up_bounds_phase_factor() {
        assert_eq!(phi_up(0), 1.0);
        for i in 0..PHASE_COUNT as u8 {
            let exact = phase_factor(i);
            let up = BigRat::from_f64(phi_up(i)).unwrap();
            assert!(up >= exact, "phi_up({i}) below φ");
            assert!(up <= &exact + &exact.mul_pow2(-50), "phi_up({i}) too loose");
        }
    }
}
