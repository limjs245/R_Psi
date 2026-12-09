//! Layer 0.5: U9 32항 대수적 블록 축약기 + 2-비트 예측기 (spec §3.6, Rust spec §7.2).
//!
//! **Theorem 5.** For a 32-term block of normal, same-phase terms aligned to a
//! common unit with `x_i = A + u_i`, `y_i = B + v_i` (`x_i, y_i, A, B < 2^54`,
//! `|u_i|, |v_i| < 2^24`):
//! `N = A Σσ_i y_i + B Σσ_i u_i + Σσ_i u_i v_i`, with the three partial sums below
//! `2^59, 2^29, 2^53` (safe in `i64`) and `|N| < 2^114` after promotion to `i128`.
//! The block is then injected into Layer 1 **once** instead of 32 times.

use crate::acc::ExactIntAcc;
use crate::fpu_guard::{bits_of, opaque_bits};
use crate::status::RPsiStatus;

pub const U9_BLOCK: usize = 32;
const UV_LIMIT: i64 = 1 << 24;
const MANT: u64 = (1 << 52) - 1;

/// 2-bit saturating counter: state 0..=3 → check period 16, 4, 1, 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct U9Predictor {
    pub state: u8,
    pub skip_left: u8,
}

impl Default for U9Predictor {
    fn default() -> Self {
        U9Predictor { state: 2, skip_left: 0 }
    }
}

impl U9Predictor {
    pub fn period(state: u8) -> u8 {
        match state {
            0 => 16,
            1 => 4,
            _ => 1,
        }
    }
    /// Whether the next block should attempt the algebraic reduction.
    pub fn should_attempt(&mut self) -> bool {
        if self.skip_left > 0 {
            self.skip_left -= 1;
            false
        } else {
            true
        }
    }
    pub fn record(&mut self, success: bool) {
        self.state = if success { (self.state + 1).min(3) } else { self.state.saturating_sub(1) };
        self.skip_left = Self::period(self.state) - 1;
    }
}

/// Counters exposed for profiling (spec §8.1 empirical tuning wall).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct U9Stats {
    pub attempted: u64,
    pub reduced_blocks: u64,
    pub adjacent_pairs: u64,
    pub direct_terms: u64,
}

/// Δe ≤ 1 mantissa centring of one 32-term block. Returns `(N, common_exp)` with
/// `Σ x_i y_i = N · 2^common_exp` exactly, or `None` if the block is not eligible.
///
/// Review U9: one integer pass over the exponent fields rejects ineligible
/// blocks before any mantissa work, and the sums use branch-free signs. For
/// an eligible block every partial sum is exact (`|Σ y| < 2^59`,
/// `|Σ u| < 2^29`, `|Σ uv| < 2^53`), so the wrapping operations compute the
/// same integers as plain signed arithmetic. Bits are read as integers
/// (`bits_of`): normality is an exponent-field test, independent of FTZ/DAZ.
#[inline]
pub fn try_center_block(x: &[f64], y: &[f64]) -> Option<(i128, i64)> {
    if x.len() != U9_BLOCK || y.len() != U9_BLOCK {
        return None;
    }
    let (xb, yb) = (bits_of(x), bits_of(y));
    // pass 1: every value normal, exponent fields within one of each other
    let (mut xlo, mut xhi, mut ylo, mut yhi) = (u64::MAX, 0u64, u64::MAX, 0u64);
    for i in 0..U9_BLOCK {
        let (ex, ey) = ((xb[i] >> 52) & 0x7FF, (yb[i] >> 52) & 0x7FF);
        xlo = xlo.min(ex);
        xhi = xhi.max(ex);
        ylo = ylo.min(ey);
        yhi = yhi.max(ey);
    }
    if xlo == 0 || ylo == 0 || xhi == 0x7FF || yhi == 0x7FF || xhi - xlo > 1 || yhi - ylo > 1 {
        return None;
    }
    // pass 2: integer mantissas aligned to the smaller exponent (<= 54 bits)
    let mant = |b: u64, lo: u64| (((b & MANT) | (1 << 52)) << (((b >> 52) & 0x7FF) - lo)) as i64;
    let (a, b) = (mant(xb[0], xlo), mant(yb[0], ylo));
    let (mut sum_y, mut sum_u, mut sum_uv) = (0i64, 0i64, 0i64);
    let mut far = 0u64; // OR of every |u|, |v|: < 2^24 iff each one is
    for i in 0..U9_BLOCK {
        let (mx, my) = (mant(xb[i], xlo), mant(yb[i], ylo));
        let (u, v) = (mx - a, my - b);
        far |= u.unsigned_abs() | v.unsigned_abs();
        let s = (((xb[i] ^ yb[i]) >> 63) as i64).wrapping_neg(); // -1 for a negative product
        sum_y = sum_y.wrapping_add((my ^ s).wrapping_sub(s));
        sum_u = sum_u.wrapping_add((u ^ s).wrapping_sub(s));
        sum_uv = sum_uv.wrapping_add((u.wrapping_mul(v) ^ s).wrapping_sub(s));
    }
    if far >= UV_LIMIT as u64 {
        return None;
    }
    // 필수 승격 (mandatory i128 promotion)
    let n: i128 = (a as i128) * (sum_y as i128) + (b as i128) * (sum_u as i128) + (sum_uv as i128);
    // q = e - 1075 for a normal value with exponent field e
    Some((n, (xlo + ylo) as i64 - 2 * 1075))
}

/// Adjacent-number cancellation: terms `x1·y1 + x2·y2` with `|y1| == |y2|`
/// bit-identical, opposite product signs and `|x1|, |x2|` adjacent floats. The
/// difference is taken on integer mantissas, `(M2 << (q2 - q1)) - M1`, so the
/// binade boundary (`nextUp(-1)`) is exact. Returns `(N, exp)` with sum `N · 2^exp`.
///
/// Review U9: every test is on the bit patterns (finite and non-zero are
/// exponent/magnitude-field tests, signs are sign bits), so the decision does
/// not depend on FTZ/DAZ, and the cheapest rejection (`|y1| != |y2|`) comes
/// first.
#[inline]
pub fn cancel_adjacent(x1: f64, y1: f64, x2: f64, y2: f64) -> Option<(i128, i64)> {
    const ABS: u64 = !(1u64 << 63);
    const INF: u64 = 0x7FF0_0000_0000_0000;
    let (b1, b2) = (opaque_bits(y1), opaque_bits(y2));
    if (b1 ^ b2) & ABS != 0 {
        return None;
    }
    let (a1, a2) = (opaque_bits(x1), opaque_bits(x2));
    let (ax1, ax2, ay) = (a1 & ABS, a2 & ABS, b1 & ABS);
    // finite and non-zero: magnitude bits in [1, INF)
    if ax1.wrapping_sub(1) >= INF - 1 || ax2.wrapping_sub(1) >= INF - 1 || ay.wrapping_sub(1) >= INF - 1 {
        return None;
    }
    let s1 = (a1 ^ b1) >> 63 == 1; // sign of x1·y1
    let s2 = (a2 ^ b2) >> 63 == 1;
    if s1 == s2 || ax1.abs_diff(ax2) != 1 {
        return None;
    }
    // (m, q) of a finite non-zero magnitude: x = m·2^q
    let parts = |b: u64| -> (i64, i32) {
        let e = (b >> 52) as i32;
        let f = (b & ((1u64 << 52) - 1)) as i64;
        if e == 0 {
            (f, -1074)
        } else {
            (f | (1i64 << 52), e - 1075)
        }
    };
    let ((m1, q1), (m2, q2), (my, qy)) = (parts(ax1), parts(ax2), parts(ay));
    // adjacent magnitudes differ in exponent by at most one, so the aligned
    // mantissas stay below 2^54 and their difference fits an `i64`
    let qmin = q1.min(q2);
    let d = (m1 << (q1 - qmin)) - (m2 << (q2 - qmin)); // |x1| - |x2|
    let n = d as i128 * my as i128;
    Some((if s1 { -n } else { n }, qmin as i64 + qy as i64))
}

/// 32 direct products in order (kept out of the main kernel so that this
/// loop compiles as tightly as a plain Layer-1 loop).
#[inline(never)]
fn direct_block(acc: &mut ExactIntAcc, bx: &[f64], by: &[f64]) -> Result<(), RPsiStatus> {
    for (x, y) in bx.iter().zip(by) {
        acc.add_product(*x, *y)?;
    }
    Ok(())
}

/// Layer 0.5 → Layer 1 exact dot product kernel for pure binary64 operands.
pub fn dot_into(
    acc: &mut ExactIntAcc,
    x: &[f64],
    y: &[f64],
    pred: &mut U9Predictor,
    stats: &mut U9Stats,
) -> Result<(), RPsiStatus> {
    if x.len() != y.len() {
        return Err(RPsiStatus::InvalidInput);
    }
    let n = x.len();
    let mut i = 0;
    while n - i >= U9_BLOCK {
        let (bx, by) = (&x[i..i + U9_BLOCK], &y[i..i + U9_BLOCK]);
        let mut reduced = false;
        if pred.should_attempt() {
            stats.attempted += 1;
            if let Some((nn, e)) = try_center_block(bx, by) {
                acc.add_i128_scaled_fast(nn, e)?;
                stats.reduced_blocks += 1;
                reduced = true;
            }
            pred.record(reduced);
        }
        if !reduced {
            // review U9: `cancel_adjacent` first needs |y_j| == |y_j+1| bit
            // for bit; a block without such a pair is 32 plain products in
            // the same order as the pair loop would inject them
            let yb = bits_of(by);
            let mut candidate = false;
            for j in (0..U9_BLOCK).step_by(2) {
                candidate |= (yb[j] ^ yb[j + 1]) << 1 == 0;
            }
            if !candidate {
                direct_block(acc, bx, by)?;
                stats.direct_terms += U9_BLOCK as u64;
                i += U9_BLOCK;
                continue;
            }
            let mut j = 0;
            while j < U9_BLOCK {
                if let Some((nn, e)) = cancel_adjacent(bx[j], by[j], bx[j + 1], by[j + 1]) {
                    acc.add_i128_scaled_fast(nn, e)?;
                    stats.adjacent_pairs += 1;
                } else {
                    acc.add_product(bx[j], by[j])?;
                    acc.add_product(bx[j + 1], by[j + 1])?;
                    stats.direct_terms += 2;
                }
                j += 2;
            }
        }
        i += U9_BLOCK;
    }
    while i < n {
        acc.add_product(x[i], y[i])?;
        stats.direct_terms += 1;
        i += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bigint::BigRat;

    #[test]
    fn centred_block_matches_direct_sum() {
        let x: alloc::vec::Vec<f64> = (0..32).map(|i| 1.0 + i as f64 * 2f64.powi(-40)).collect();
        let y: alloc::vec::Vec<f64> = (0..32).map(|i| if i % 3 == 0 { -1.5 } else { 1.5 + i as f64 * 2f64.powi(-45) }).collect();
        // y mixes signs but |y| stays within one binade of B
        let (n, e) = try_center_block(&x, &y).expect("eligible");
        let mut direct = ExactIntAcc::new();
        for i in 0..32 {
            direct.add_product(x[i], y[i]).unwrap();
        }
        let mut red = ExactIntAcc::new();
        red.add_i128_scaled(n, e).unwrap();
        assert_eq!(direct.value(), red.value());
        assert_eq!(red.contributions, 1);
        let _ = BigRat::zero();
    }

    #[test]
    fn predictor_backs_off() {
        let mut p = U9Predictor::default();
        p.record(false);
        p.record(false);
        assert_eq!(p.state, 0);
        let mut attempts = 0;
        for _ in 0..32 {
            if p.should_attempt() {
                attempts += 1;
                p.record(false);
            }
        }
        assert_eq!(attempts, 2);
    }

    fn next(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn exact_sum(x: &[f64], y: &[f64]) -> BigRat {
        x.iter().zip(y).fold(BigRat::zero(), |s, (a, b)| s + BigRat::from_f64(*a).unwrap() * BigRat::from_f64(*b).unwrap())
    }

    /// Review U9: the integer-only block test accepts exactly the blocks of
    /// Theorem 5 (all normal, exponents within one, `|u|, |v| < 2^24` after
    /// alignment) and its `N·2^e` is the exact block sum, at the limits too.
    #[test]
    fn block_centring_matches_definition_and_exact_sum() {
        // straightforward eligibility test of Theorem 5
        let eligible = |v: &[f64]| -> bool {
            if v.iter().any(|t| !t.is_normal()) {
                return false;
            }
            let e: alloc::vec::Vec<i64> = v.iter().map(|t| ((t.to_bits() >> 52) & 0x7FF) as i64).collect();
            let (lo, hi) = (*e.iter().min().unwrap(), *e.iter().max().unwrap());
            if hi - lo > 1 {
                return false;
            }
            let m: alloc::vec::Vec<i64> = v.iter().zip(&e).map(|(t, ei)| (((t.to_bits() & MANT) | (1 << 52)) << (ei - lo)) as i64).collect();
            m.iter().all(|mi| (mi - m[0]).abs() < UV_LIMIT)
        };
        let mut s = 0x1F2E_3D4C_5B6A_7988u64;
        let mut hits = 0;
        for round in 0..3000u32 {
            let ulp = 2f64.powi(-52);
            // base just below a binade edge half the time: Δe = 1 blocks
            let bx = if round % 2 == 0 { 2.0 - 4.0 * ulp } else { 1.0 + (next(&mut s) >> 12) as f64 * ulp / 2.0 };
            let by = 1.25 + (next(&mut s) >> 13) as f64 * ulp / 2.0;
            let gap = 1u64 << (20 + round % 6); // 2^20 .. 2^25 ulp
            let mut x: alloc::vec::Vec<f64> = (0..32).map(|_| bx + (next(&mut s) % gap) as f64 * ulp).collect();
            let mut y: alloc::vec::Vec<f64> = (0..32).map(|_| by + (next(&mut s) % gap) as f64 * ulp).collect();
            for i in 0..32 {
                if next(&mut s).is_multiple_of(3) {
                    x[i] = -x[i];
                }
                if next(&mut s).is_multiple_of(4) {
                    y[i] = -y[i];
                }
            }
            match round % 50 {
                0 => x[5] = 0.0,
                1 => y[9] = f64::from_bits(3), // subnormal
                2 => x[31] = x[0] + (UV_LIMIT - 1) as f64 * ulp, // at the limit
                3 => y[17] = y[0] + UV_LIMIT as f64 * ulp,       // just over it
                4 => x[2] = f64::INFINITY,
                _ => {}
            }
            let got = try_center_block(&x, &y);
            assert_eq!(got.is_some(), eligible(&x) && eligible(&y), "round {round}");
            if let Some((n, e)) = got {
                hits += 1;
                assert_eq!(BigRat::from_int(crate::bigint::BigInt::from_i128(n)).mul_pow2(e), exact_sum(&x, &y), "round {round}");
            }
        }
        assert!(hits > 800 && hits < 2800, "hits {hits}");
    }

    /// Review U9: the bit-level adjacent test accepts exactly the pattern
    /// (|y1| == |y2|, opposite product signs, |x1|, |x2| one ulp apart, all
    /// finite and non-zero) and returns the exact pair sum.
    #[test]
    fn adjacent_cancellation_matches_definition_and_exact_sum() {
        let pattern = |x1: f64, y1: f64, x2: f64, y2: f64| -> bool {
            let fin = [x1, y1, x2, y2].iter().all(|t| t.is_finite());
            let nz = x1 != 0.0 && x2 != 0.0 && y1 != 0.0;
            let ab = |t: f64| t.to_bits() & !(1u64 << 63);
            let opposite = (x1.is_sign_negative() != y1.is_sign_negative()) != (x2.is_sign_negative() != y2.is_sign_negative());
            fin && nz && ab(y1) == ab(y2) && opposite && ab(x1).abs_diff(ab(x2)) == 1
        };
        let mut s = 0x7A3C_9E15_D2B8_4F61u64;
        let mut hits = 0;
        for round in 0..20_000u32 {
            let a = match round % 6 {
                0 => f64::from_bits(next(&mut s) % (1u64 << 53)), // subnormal or tiny normal
                1 => f64::from_bits(((1023 + next(&mut s) % 40) << 52) - 1), // just below a binade edge
                _ => f64::from_bits(next(&mut s) % 0x7FE0_0000_0000_0000 + 1),
            };
            let b = f64::from_bits(next(&mut s) % 0x7FE0_0000_0000_0000 + 1);
            let step = match next(&mut s) % 6 {
                0 => 0,
                1 => 2,
                2 => u64::MAX, // nextDown
                _ => 1,
            };
            let a2 = f64::from_bits(a.to_bits().wrapping_add(step));
            let (sa, sb, sa2, sb2) = (next(&mut s).is_multiple_of(2), next(&mut s).is_multiple_of(2), next(&mut s).is_multiple_of(2), !next(&mut s).is_multiple_of(4));
            let x1 = if sa { -a } else { a };
            let y1 = if sb { -b } else { b };
            let x2 = if sa2 { -a2 } else { a2 };
            let y2 = if sb2 { -y1 } else { y1 };
            let y2 = if round % 97 == 0 { f64::from_bits(y2.to_bits() ^ 1) } else { y2 };
            let x1 = if round % 89 == 0 { 0.0 } else { x1 };
            let got = cancel_adjacent(x1, y1, x2, y2);
            assert_eq!(got.is_some(), pattern(x1, y1, x2, y2), "round {round}: {x1:e} {y1:e} {x2:e} {y2:e}");
            if let Some((n, e)) = got {
                hits += 1;
                let v = BigRat::from_int(crate::bigint::BigInt::from_i128(n)).mul_pow2(e);
                assert_eq!(v, exact_sum(&[x1, x2], &[y1, y2]), "round {round}");
            }
        }
        assert!(hits > 3000, "hits {hits}");
    }

    /// The U9 kernel leaves the value a plain Layer-1 loop leaves, whatever
    /// mix of reduced blocks, adjacent pairs and direct terms it takes.
    #[test]
    fn dot_into_matches_layer1() {
        let mut s = 0x0F1E_2D3C_4B5A_6978u64;
        let ulp = 2f64.powi(-52);
        for round in 0..60u32 {
            let len = 32 * (1 + round as usize % 4) + round as usize % 7;
            let mut x = alloc::vec::Vec::with_capacity(len);
            let mut y = alloc::vec::Vec::with_capacity(len);
            while x.len() < len {
                match (x.len() / 32 + round as usize) % 3 {
                    0 => {
                        x.push(1.0 + (next(&mut s) % (1 << 20)) as f64 * ulp);
                        y.push(-1.5 - (next(&mut s) % (1 << 20)) as f64 * ulp);
                    }
                    1 if x.len() + 1 < len => {
                        let a = f64::from_bits(next(&mut s) % 0x7FE0_0000_0000_0000 + 1);
                        let b = f64::from_bits((next(&mut s) % 400 + 823) << 52 | next(&mut s) >> 12);
                        x.extend_from_slice(&[a, f64::from_bits(a.to_bits() + 1)]);
                        y.extend_from_slice(&[b, -b]);
                    }
                    _ => {
                        x.push(f64::from_bits((next(&mut s) % 300 + 873) << 52 | next(&mut s) >> 12));
                        y.push(f64::from_bits((next(&mut s) % 300 + 873) << 52 | next(&mut s) >> 12));
                    }
                }
            }
            let mut u9 = ExactIntAcc::new();
            let (mut p, mut st) = (U9Predictor::default(), U9Stats::default());
            dot_into(&mut u9, &x, &y, &mut p, &mut st).unwrap();
            let mut l1 = ExactIntAcc::new();
            for (a, b) in x.iter().zip(&y) {
                l1.add_product(*a, *b).unwrap();
            }
            assert_eq!(u9.value(), l1.value(), "round {round}: {st:?}");
        }
    }
}
