//! Layer 1: 90-림 기수 2^48 잉여 정확 정수 누산기 `ExactIntAcc` (spec §3.5, Rust spec §7.3).
//!
//! Every finite binary64 product is an integer multiple of `Q = 2^-2148`.
//! Width needed: `W_bin(K) = 1 + 4196 + ceil(log2 K)` (pure) and
//! `W_phase(K) = 1 + 4226 + ceil(log2 K)` (F_65-promoted); for `K < 2^64` at most
//! 4291 bits `<= 90 · 48 = 4320`. Each limb carries a 48-bit payload plus a 16-bit
//! signed carry guard, so 16 384 injections need no inter-limb carry at all.
//!
//! Extension fields (not in the spec struct): `phase_promoted` marks that the
//! integer is scaled by `3^4 5^4 = 50 625` (mixed-phase mode, 136-bit injections)
//! and `contributions` counts `K` for the merge budget check.

use alloc::vec::Vec;

use crate::bigint::{decompose_f64, BigInt, BigRat};
use crate::cold::ColdRecord;
use crate::fpu_guard::{add_up, is_pos_bits, is_zero_bits};
use crate::pack::pack;
use crate::phase::{PHASE_TABLE, PURE_PROMOTION};
use crate::status::{Collapse, RPsiOutcome, RPsiStatus, RoundingMode};

/// 90 * 48 = 4320 bits >= 4291 bits (mixed F_65, K < 2^64)
pub const NUM_LIMBS: usize = 90;
pub const LIMB_BITS: u32 = 48;
pub const LIMB_MASK: i64 = (1i64 << 48) - 1;
pub const FLUSH_INTERVAL: u32 = 16_384;
/// `Q = 2^-2148`
pub const Q_EXP: i64 = -2148;
/// Scratch digits of [`ExactIntAcc::abs_window`]: 90 limbs, one carry digit
/// and up to two fraction digits.
const WINDOW_DIGITS: usize = NUM_LIMBS + 3;

/// Fields are crate-private (review H2): the carry budget
/// (`|limb| <= (pending_ops + 1)·2^48`) and the promotion flag are invariants
/// that outside code could otherwise break (`pending_ops = 0` with dirty limbs
/// would let a later injection overflow an `i64` limb). Read access goes
/// through the getters; the `#[repr(C, align(64))]` layout is unchanged.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct ExactIntAcc {
    /// each limb: 48-bit payload + 16-bit sign/carry guard (720 B)
    pub(crate) limbs: [i64; NUM_LIMBS],
    /// limbs 0..64 active bitmap
    pub(crate) active_lo: u64,
    /// limbs 64..90 active bitmap
    pub(crate) active_hi: u64,
    /// `flush()` once this reaches 16 384
    pub(crate) pending_ops: u32,
    /// upward radius channel for non-zero input radii
    pub(crate) radius_upper: f64,
    /// integer is scaled by 3^4 5^4 (mixed-phase mode)
    pub(crate) phase_promoted: bool,
    /// number of contributions `K`
    pub(crate) contributions: u64,
}

impl Default for ExactIntAcc {
    fn default() -> Self {
        Self::new()
    }
}

fn shl192(v: [u64; 3], sh: u32) -> [u64; 3] {
    if sh == 0 {
        return v;
    }
    [v[0] << sh, (v[1] << sh) | (v[0] >> (64 - sh)), (v[2] << sh) | (v[1] >> (64 - sh))]
}

fn extract48(s: &[u64; 3], off: u32) -> i64 {
    let w = (off / 64) as usize;
    let bo = off % 64;
    if w >= 3 {
        return 0;
    }
    let mut x = s[w] >> bo;
    if bo > 16 && w + 1 < 3 {
        x |= s[w + 1] << (64 - bo);
    }
    (x as i64) & LIMB_MASK
}

/// 128 × 32 → 192-bit product.
fn mul_u128_u32(v: u128, m: u32) -> [u64; 3] {
    let lo = (v as u64) as u128 * m as u128;
    let hi = (v >> 64) * m as u128 + (lo >> 64);
    [lo as u64, hi as u64, (hi >> 64) as u64]
}

impl ExactIntAcc {
    pub const fn new() -> ExactIntAcc {
        ExactIntAcc {
            limbs: [0; NUM_LIMBS],
            active_lo: 0,
            active_hi: 0,
            pending_ops: 0,
            radius_upper: 0.0,
            phase_promoted: false,
            contributions: 0,
        }
    }

    /// Back to the freshly constructed state, zeroing only the limbs the
    /// active bitmaps mark (review M5: reuse one accumulator across the
    /// entries of a matrix loop). The bitmaps are a superset of the non-zero
    /// limbs (`inject` marks, `flush`/`promote` recompute, `merge` ORs).
    /// Unlike the guide's sketch this also clears the promotion flag and `K`,
    /// so a reused accumulator is indistinguishable from `new()`.
    pub fn reset(&mut self) {
        let mut lo = self.active_lo;
        while lo != 0 {
            self.limbs[lo.trailing_zeros() as usize] = 0;
            lo &= lo - 1;
        }
        let mut hi = self.active_hi;
        while hi != 0 {
            self.limbs[64 + hi.trailing_zeros() as usize] = 0;
            hi &= hi - 1;
        }
        self.active_lo = 0;
        self.active_hi = 0;
        self.pending_ops = 0;
        self.radius_upper = 0.0;
        self.phase_promoted = false;
        self.contributions = 0;
    }

    /// `RU(|value|)` straight from the limbs: no `BigInt`/`BigRat` (review M5).
    ///
    /// Bit-identical to `self.value().abs().to_f64(RoundingMode::Ru)`: the
    /// balanced form is computed on a stack copy (negated if the value is
    /// negative), divided by `3^4 5^4` with 96 extra fraction bits when
    /// promoted, and the leading `>= 80` bits plus a sticky bit are rounded
    /// once, upward, by the shared binary64 rounding core.
    pub fn abs_to_f64_up(&self) -> f64 {
        const EXTRA: usize = 2; // 96 fraction bits for the promoted division
        let mut d = [0i64; WINDOW_DIGITS];
        let Some((_, lo, top)) = self.abs_window(&mut d, EXTRA) else {
            return 0.0;
        };
        // every digit is now >= 0 (top digit possibly >= 2^48)
        let mut sticky = false;
        if self.phase_promoted {
            let mut rem: u64 = 0;
            for i in (0..=top).rev() {
                // rem < 50 625 and every digit below the top is < 2^48: cur < 2^64
                let cur = (rem << LIMB_BITS) | d[i] as u64;
                d[i] = (cur / PURE_PROMOTION as u64) as i64;
                rem = cur % PURE_PROMOTION as u64;
            }
            sticky = rem != 0;
        }
        let base_exp = Q_EXP + (lo as i64 - EXTRA as i64) * LIMB_BITS as i64;
        let Some(t) = (0..=top).rev().find(|&i| d[i] != 0) else {
            // zero quotient: only possible without a remainder (|value| >= Q/50625 > 0
            // gives a quotient >= 2^96/50625 thanks to the fraction digits)
            return 0.0;
        };
        let mut n: u128 = d[t] as u64 as u128;
        let mut i = t;
        while n < 1u128 << 80 && i > 0 {
            i -= 1;
            n = (n << LIMB_BITS) | d[i] as u128;
        }
        sticky |= d[..i].iter().any(|&x| x != 0);
        crate::fpu_guard::round_up_u128(n, base_exp + (i as i64) * LIMB_BITS as i64, sticky)
    }

    /// Lowest and highest limb the active bitmaps mark (`None`: the value is 0).
    /// Every limb outside this window is zero, because the bitmaps are a
    /// superset of the non-zero limbs.
    fn active_range(&self) -> Option<(usize, usize)> {
        let lo = if self.active_lo != 0 {
            self.active_lo.trailing_zeros() as usize
        } else if self.active_hi != 0 {
            64 + self.active_hi.trailing_zeros() as usize
        } else {
            return None;
        };
        let hi = if self.active_hi != 0 { 127 - self.active_hi.leading_zeros() as usize } else { 63 - self.active_lo.leading_zeros() as usize };
        Some((lo, hi))
    }

    /// `|integer|` as base-`2^48` digits over the active window only (review
    /// P1/P5: a value spanning a few limbs costs a few limbs, not 90).
    ///
    /// Digit `pad + i` gets weight `2^(48 (lo + i))`; the `pad` digits below
    /// are left as the caller set them (zero fraction digits). Returns
    /// `(negative, lo, top)`: digits `pad..top` lie in `[0, 2^48)` and the top
    /// digit is `>= 0` (it may exceed `2^48`). `None` when no limb is active.
    fn abs_window(&self, d: &mut [i64; WINDOW_DIGITS], pad: usize) -> Option<(bool, usize, usize)> {
        let (lo, hi) = self.active_range()?;
        let w = hi - lo + 1;
        let mut carry: i64 = 0;
        for i in 0..w {
            let v = self.limbs[lo + i] + carry;
            carry = v >> LIMB_BITS;
            d[pad + i] = v & LIMB_MASK;
        }
        // value = Σ d·2^(48 i) + carry·2^(48 w); the digit part is < 2^(48 w),
        // so the sign of the value is the sign of `carry`
        let neg = carry < 0;
        if neg {
            let mut c: i64 = 0;
            for i in 0..w {
                let v = c - d[pad + i];
                c = v >> LIMB_BITS;
                d[pad + i] = v & LIMB_MASK;
            }
            d[pad + w] = c - carry;
        } else {
            d[pad + w] = carry;
        }
        Some((neg, lo, pad + w))
    }

    /// Raw redundant limbs (value `Σ limbs[i]·2^(48 i)·Q`, divided by `3^4 5^4`
    /// when [`is_phase_promoted`](Self::is_phase_promoted)).
    pub fn limbs(&self) -> &[i64; NUM_LIMBS] {
        &self.limbs
    }
    /// Injections since the last carry normalisation (`< 16 384` after every
    /// public call).
    pub fn pending_ops(&self) -> u32 {
        self.pending_ops
    }
    /// Upward radius channel (`+inf` once it overflowed).
    pub fn radius_upper(&self) -> f64 {
        self.radius_upper
    }
    /// Whether the integer is scaled by `3^4 5^4` (mixed-phase mode).
    pub fn is_phase_promoted(&self) -> bool {
        self.phase_promoted
    }
    /// Number of exact contributions `K` (merge budget).
    pub fn contributions(&self) -> u64 {
        self.contributions
    }
    /// Active-limb bitmaps `(limbs 0..64, limbs 64..90)`.
    pub fn active_bitmaps(&self) -> (u64, u64) {
        (self.active_lo, self.active_hi)
    }

    fn mark(&mut self, i: usize) {
        if i < 64 {
            self.active_lo |= 1u64 << i;
        } else {
            self.active_hi |= 1u64 << (i - 64);
        }
    }

    /// Add `(-1)^neg · v · Q · 2^bit_pos` (v up to 136 bits). `Err` only on a
    /// budget violation that the spec's width theorem excludes.
    fn inject(&mut self, neg: bool, v: [u64; 3], bit_pos: i64) -> Result<(), RPsiStatus> {
        if v == [0, 0, 0] {
            return Ok(());
        }
        if bit_pos < 0 || v[2] >> 8 != 0 {
            return Err(RPsiStatus::ResourceLimit);
        }
        if self.contributions == u64::MAX {
            return Err(RPsiStatus::ResourceLimit);
        }
        if self.pending_ops >= FLUSH_INTERVAL {
            self.flush();
        }
        let bp = bit_pos as u64; // >= 0 checked above
        let idx = (bp / LIMB_BITS as u64) as usize;
        let s = shl192(v, (bp % LIMB_BITS as u64) as u32);
        let chunks = [extract48(&s, 0), extract48(&s, 48), extract48(&s, 96), extract48(&s, 144)];
        if idx + 3 < NUM_LIMBS - 1 {
            // common case (review P3): all four target limbs lie below the top
            // guard limb, so no chunk can fail; branch-free signed adds (adding
            // a zero chunk is a no-op) and only non-zero chunks are marked, so
            // limbs and bitmaps match the general loop below exactly
            let m = -(neg as i64); // 0 or -1: (c ^ m) - m = ±c
            let mut bits: u128 = 0;
            for (i, &c) in chunks.iter().enumerate() {
                self.limbs[idx + i] += (c ^ m) - m;
                bits |= ((c != 0) as u128) << i;
            }
            let bits = bits << idx;
            self.active_lo |= bits as u64;
            self.active_hi |= (bits >> 64) as u64;
        } else {
            for (i, &chunk) in chunks.iter().enumerate() {
                if chunk == 0 {
                    continue;
                }
                let li = idx + i;
                if li >= NUM_LIMBS - 1 {
                    return Err(RPsiStatus::ResourceLimit);
                }
                if neg {
                    self.limbs[li] -= chunk;
                } else {
                    self.limbs[li] += chunk;
                }
                self.mark(li);
            }
        }
        self.pending_ops += 1;
        self.contributions += 1;
        Ok(())
    }

    /// `add_u128_at_bit`: add `±v · 2^(bit_pos) · Q` (scaled by the promotion
    /// constant automatically when the accumulator is phase-promoted).
    pub fn add_u128_at_bit(&mut self, neg: bool, v: u128, bit_pos: i64) -> Result<(), RPsiStatus> {
        if self.phase_promoted {
            return self.inject(neg, mul_u128_u32(v, PURE_PROMOTION), bit_pos);
        }
        self.inject_u128(neg, v, bit_pos)
    }

    /// Add `n · 2^exp2` exactly (`exp2 >= -2148`), e.g. a U9 block result.
    pub fn add_i128_scaled(&mut self, n: i128, exp2: i64) -> Result<(), RPsiStatus> {
        self.add_u128_at_bit(n < 0, n.unsigned_abs(), exp2 - Q_EXP)
    }

    /// [`add_i128_scaled`](Self::add_i128_scaled) for the U9 kernel:
    /// inlinable in pure mode (same injection, same state).
    #[inline]
    pub(crate) fn add_i128_scaled_fast(&mut self, n: i128, exp2: i64) -> Result<(), RPsiStatus> {
        if self.phase_promoted {
            return self.add_i128_scaled(n, exp2);
        }
        self.inject_u128(n < 0, n.unsigned_abs(), exp2 - Q_EXP)
    }

    /// Add one exact product `x · y` of finite binary64 values (106-bit injection).
    #[inline]
    pub fn add_product(&mut self, x: f64, y: f64) -> Result<(), RPsiStatus> {
        let (nx, mx, qx) = decompose_f64(x).ok_or(RPsiStatus::InvalidInput)?;
        let (ny, my, qy) = decompose_f64(y).ok_or(RPsiStatus::InvalidInput)?;
        let v = mx as u128 * my as u128;
        let bit_pos = qx as i64 + qy as i64 - Q_EXP; // >= -1074 - 1074 + 2148 = 0
        if self.phase_promoted {
            return self.add_u128_at_bit(nx != ny, v, bit_pos);
        }
        self.inject_u128(nx != ny, v, bit_pos)
    }

    /// [`inject`](Self::inject) for a value below `2^128` (review P3: the
    /// pure-mode path of products, U9 block results and single values). Inlinable and branch-light: the 48-bit chunks
    /// are cut straight from the shifted `u128`, and the signed adds and
    /// bitmap marks match `inject` exactly. Anything near the top limb, or a
    /// negative position, takes the general path.
    #[inline]
    fn inject_u128(&mut self, neg: bool, v: u128, bit_pos: i64) -> Result<(), RPsiStatus> {
        let idx = (bit_pos as u64 / LIMB_BITS as u64) as usize;
        if bit_pos < 0 || idx + 3 >= NUM_LIMBS - 1 {
            return self.inject(neg, [v as u64, (v >> 64) as u64, 0], bit_pos);
        }
        if v == 0 {
            return Ok(());
        }
        if self.contributions == u64::MAX {
            return Err(RPsiStatus::ResourceLimit);
        }
        if self.pending_ops >= FLUSH_INTERVAL {
            self.flush();
        }
        let sh = (bit_pos as u64 % LIMB_BITS as u64) as u32;
        // 192-bit value v·2^sh = hi·2^128 + lo, hi < 2^47
        let lo = v << sh;
        let hi = if sh == 0 { 0 } else { (v >> (128 - sh)) as u64 };
        let mask = LIMB_MASK as u64;
        let chunks = [
            (lo as u64 & mask) as i64,
            ((lo >> 48) as u64 & mask) as i64,
            (((lo >> 96) as u64 | (hi << 32)) & mask) as i64,
            ((hi >> 16) & mask) as i64,
        ];
        let m = -(neg as i64); // 0 or -1: (c ^ m) - m = ±c
        let mut bits: u128 = 0;
        for (i, &c) in chunks.iter().enumerate() {
            self.limbs[idx + i] += (c ^ m) - m;
            bits |= ((c != 0) as u128) << i;
        }
        let bits = bits << idx;
        self.active_lo |= bits as u64;
        self.active_hi |= (bits >> 64) as u64;
        self.pending_ops += 1;
        self.contributions += 1;
        Ok(())
    }

    /// Add one finite binary64 value exactly.
    pub fn add_f64(&mut self, x: f64) -> Result<(), RPsiStatus> {
        let (n, m, q) = decompose_f64(x).ok_or(RPsiStatus::InvalidInput)?;
        self.add_u128_at_bit(n, m as u128, q as i64 - Q_EXP)
    }

    /// Mixed-phase product `(x · 3^b0 5^d0) · y` with `x` in phase `phase_idx`
    /// and pure `y` (136-bit injection after promotion by `I(b0, d0)`).
    pub fn add_product_phase(&mut self, x: f64, phase_idx: u8, y: f64) -> Result<(), RPsiStatus> {
        let e = *PHASE_TABLE.get(phase_idx as usize).ok_or(RPsiStatus::InvalidInput)?;
        let (nx, mx, qx) = decompose_f64(x).ok_or(RPsiStatus::InvalidInput)?;
        let (ny, my, qy) = decompose_f64(y).ok_or(RPsiStatus::InvalidInput)?;
        if !self.phase_promoted {
            self.promote();
        }
        let v = mul_u128_u32(mx as u128 * my as u128, e.int_mul);
        self.inject(nx != ny, v, qx as i64 + qy as i64 - Q_EXP)
    }

    /// Switch to mixed-phase mode: integer ← integer · 3^4 5^4 (exact).
    pub fn promote(&mut self) {
        if self.phase_promoted {
            return;
        }
        self.flush();
        let mut carry: i128 = 0;
        for i in 0..NUM_LIMBS {
            let v = self.limbs[i] as i128 * PURE_PROMOTION as i128 + carry;
            if i + 1 < NUM_LIMBS {
                self.limbs[i] = (v & LIMB_MASK as i128) as i64;
                carry = v >> LIMB_BITS;
            } else {
                self.limbs[i] = v as i64;
            }
        }
        self.phase_promoted = true;
        self.recompute_active();
    }

    fn recompute_active(&mut self) {
        self.active_lo = 0;
        self.active_hi = 0;
        for i in 0..NUM_LIMBS {
            if self.limbs[i] != 0 {
                self.mark(i);
            }
        }
    }

    /// Balanced carry normalisation: limbs 0..89 into `[0, 2^48)`, top limb signed.
    pub fn flush(&mut self) {
        let mut carry: i64 = 0;
        for i in 0..NUM_LIMBS {
            let v = self.limbs[i] + carry;
            if i + 1 < NUM_LIMBS {
                carry = v >> LIMB_BITS;
                self.limbs[i] = v & LIMB_MASK;
            } else {
                self.limbs[i] = v;
            }
        }
        self.pending_ops = 0;
        self.recompute_active();
    }

    /// Add an input-radius contribution to the upward channel.
    pub fn add_radius(&mut self, r: f64) {
        if is_pos_bits(r) || r.is_nan() {
            self.radius_upper = if r.is_finite() { add_up(self.radius_upper, r) } else { f64::INFINITY };
        }
    }

    /// Associative, bit-identical parallel merge.
    ///
    /// Carry budget: after a flush every limb below the top is in `[0, 2^48)`,
    /// and each pending injection moves a limb by less than `2^48`, so a limb is
    /// bounded by `(pending_ops + 1)·2^48`. Adding two accumulators adds their
    /// bounds, i.e. one *extra* `2^48` baseline: the merged count is
    /// `p_self + p_other + 1`. If that would reach the 16 384 budget both sides
    /// are flushed **before** the limb-wise sum. (Counting the baseline matters:
    /// merging many freshly flushed accumulators, each with `pending_ops = 0`,
    /// would otherwise overflow an `i64` limb after ~2^15 merges.)
    ///
    /// Only `self` is flushed when the budget is exceeded (review L11: no
    /// 768-byte clone of `other` in the common case): a flushed `self` has the
    /// baseline bound `2^48`, so the sum is bounded by
    /// `(p_other + 2)·2^48 <= 16 386·2^48 < 2^63`, and a final flush restores
    /// `pending_ops < 16 384`. `other` is cloned only when it must be promoted.
    pub fn merge(&mut self, other: &ExactIntAcc) {
        if other.phase_promoted && !self.phase_promoted {
            self.promote();
        }
        if self.phase_promoted && !other.phase_promoted {
            let mut o = other.clone();
            o.promote();
            self.merge_same_mode(&o);
        } else {
            self.merge_same_mode(other);
        }
    }

    fn merge_same_mode(&mut self, o: &ExactIntAcc) {
        if self.pending_ops as u64 + o.pending_ops as u64 + 1 >= FLUSH_INTERVAL as u64 {
            self.flush();
        }
        for i in 0..NUM_LIMBS {
            self.limbs[i] += o.limbs[i];
        }
        self.pending_ops += o.pending_ops + 1;
        if self.pending_ops >= FLUSH_INTERVAL {
            self.flush();
        }
        self.contributions = self.contributions.saturating_add(o.contributions);
        self.active_lo |= o.active_lo;
        self.active_hi |= o.active_hi;
        if !is_zero_bits(o.radius_upper) {
            self.radius_upper = add_up(self.radius_upper, o.radius_upper);
        }
    }

    /// Exact integer `Σ limbs[i] · 2^(48 i)` (no mutation, no flush needed).
    ///
    /// Built in one pass over the active window (review P1): the digits are
    /// carry-normalised, the sign is split off, and the 48-bit digits are
    /// repacked into 32-bit words, instead of 90 `BigInt` shift-and-add steps.
    pub fn to_bigint(&self) -> BigInt {
        let mut d = [0i64; WINDOW_DIGITS];
        let Some((neg, lo, top)) = self.abs_window(&mut d, 0) else {
            return BigInt::zero();
        };
        let mut words: Vec<u32> = Vec::with_capacity((top + 1) * 3 / 2 + 3);
        let (mut buf, mut nb) = (0u128, 0u32);
        for &x in &d[..=top] {
            buf |= (x as u64 as u128) << nb; // nb < 32, x < 2^63: no overflow
            nb += LIMB_BITS;
            while nb >= 32 {
                words.push(buf as u32);
                buf >>= 32;
                nb -= 32;
            }
        }
        // the top digit may be wider than 48 bits
        while buf != 0 {
            words.push(buf as u32);
            buf >>= 32;
        }
        BigInt::from_words(neg, words).shl_bits(LIMB_BITS as u64 * lo as u64)
    }

    /// Exact accumulated center value.
    pub fn value(&self) -> BigRat {
        let v = BigRat::from_int(self.to_bigint()).mul_pow2(Q_EXP);
        if self.phase_promoted {
            v.checked_div(&BigRat::from_i64(PURE_PROMOTION as i64)).unwrap_or_default()
        } else {
            v
        }
    }

    /// Exact zero test without a `BigInt` (review L12): one read-only carry
    /// pass. The balanced form (limbs `0..89` in `[0, 2^48)`, signed top limb)
    /// is unique, so the value is zero iff every normalised limb is zero.
    /// Only the active window is scanned: the limbs outside it are zero.
    pub fn is_zero(&self) -> bool {
        let Some((lo, hi)) = self.active_range() else {
            return true;
        };
        let mut carry: i64 = 0;
        for i in lo..=hi {
            let v = self.limbs[i] + carry;
            if v & LIMB_MASK != 0 {
                return false;
            }
            carry = v >> LIMB_BITS;
        }
        carry == 0
    }

    /// Exact enclosure `[value - radius_upper, value + radius_upper]`;
    /// `None` when the radius channel overflowed (Entire).
    pub fn enclosure(&self) -> Option<(BigRat, BigRat)> {
        let c = self.value();
        let r = BigRat::from_f64(self.radius_upper)?;
        Some((&c - &r, &c + &r))
    }

    /// Non-destructive observation (spec §5.1): both exact endpoints rounded by
    /// `mode`; equal → `Unique`, else `Ambiguous` with outward bounds.
    pub fn collapse(&self, mode: RoundingMode) -> Collapse {
        match self.enclosure() {
            None => Collapse::Entire,
            Some((lo, hi)) => collapse_interval(&lo, &hi, mode),
        }
    }

    /// Certified Cold ball of the accumulated value.
    pub fn to_ball(&self) -> RPsiOutcome<ColdRecord> {
        match self.enclosure() {
            None => RPsiOutcome::ok(
                ColdRecord::entire(),
                crate::status::DiagInfo::new(crate::status::Provenance::RangeWidened, false, crate::status::flags::OVERFLOW),
            ),
            Some((lo, hi)) => pack(&lo, &hi),
        }
    }
}

// ───────────────────── small-window exact dot (review P5) ─────────────────────

/// Most terms (single values plus products) [`small_dot_abs_up`] takes.
const SMALL_DOT_TERMS: usize = 64;
/// Widest exponent spread: a 106-bit product shifted by up to 140 bits, summed
/// 64 times, stays below `2^(106 + 140 + 6) = 2^252`, inside a signed 256-bit
/// integer.
const SMALL_DOT_SPAN: i64 = 140;

/// `RU(|Σ adds + Σ_i x_i y_i|)` for finite binary64 inputs, computed exactly in
/// a signed 256-bit integer when the terms' binary exponents lie within
/// [`SMALL_DOT_SPAN`] of each other (review P5: the solvers' entries are short
/// sums of nearby products). `None` when an input is not finite, there are
/// more than 64 terms, or the spread is too wide: the caller then uses
/// [`ExactIntAcc`].
///
/// Two passes (exponent range, then sum) and a register-resident `(lo, hi)`
/// `u128` pair with a branch-free sign: no buffer, no memory round trips.
/// Same exact value, same correctly rounding core (`round_up_u128`) as
/// [`ExactIntAcc::abs_to_f64_up`], hence the same result bit for bit.
pub(crate) fn small_dot_abs_up(adds: &[f64], n: usize, term: impl Fn(usize) -> (f64, f64)) -> Option<f64> {
    if adds.len() + n > SMALL_DOT_TERMS {
        return None;
    }
    let prod = |x: f64, y: f64| -> Option<(bool, u128, i64)> {
        let (nx, mx, qx) = decompose_f64(x)?;
        let (ny, my, qy) = decompose_f64(y)?;
        Some((nx != ny, mx as u128 * my as u128, qx as i64 + qy as i64))
    };
    let single = |c: f64| -> Option<(bool, u128, i64)> {
        let (neg, m, q) = decompose_f64(c)?;
        Some((neg, m as u128, q as i64))
    };
    // pass 1: exponent range of the non-zero terms (and finiteness); no
    // product is formed here
    let (mut emin, mut emax) = (i64::MAX, i64::MIN);
    let mut see = |nonzero: bool, e: i64| {
        if nonzero {
            emin = emin.min(e);
            emax = emax.max(e);
        }
    };
    for &c in adds {
        let (_, m, q) = decompose_f64(c)?;
        see(m != 0, q as i64);
    }
    for i in 0..n {
        let (x, y) = term(i);
        let (_, mx, qx) = decompose_f64(x)?;
        let (_, my, qy) = decompose_f64(y)?;
        see(mx != 0 && my != 0, qx as i64 + qy as i64);
    }
    if emin > emax {
        return Some(0.0); // every term is zero
    }
    if emax - emin > SMALL_DOT_SPAN {
        return None;
    }
    // pass 2: two's complement sum (lo, hi) = Σ ±m·2^(e - emin)
    let (mut lo, mut hi) = (0u128, 0u128);
    let mut add = |(neg, m, e): (bool, u128, i64)| {
        if m == 0 {
            return; // a zero term's exponent may lie outside [emin, emax]
        }
        let s = (e - emin) as u32; // 0..=140: e was seen by pass 1
        let (wl, wh) = if s == 0 {
            (m, 0)
        } else if s < 128 {
            (m << s, m >> (128 - s))
        } else {
            (0, m << (s - 128))
        };
        let mask = (neg as u128).wrapping_neg(); // 0 or all ones: -w = !w + 1
        let (l1, c1) = lo.overflowing_add(wl ^ mask);
        let (l2, c2) = l1.overflowing_add(neg as u128);
        lo = l2;
        hi = hi.wrapping_add(wh ^ mask).wrapping_add(c1 as u128 + c2 as u128);
    };
    for &c in adds {
        add(single(c)?);
    }
    for i in 0..n {
        let (x, y) = term(i);
        add(prod(x, y)?);
    }
    if hi >> 127 == 1 {
        // |value| = -(lo, hi)
        let (l, c) = (!lo).overflowing_add(1);
        lo = l;
        hi = (!hi).wrapping_add(c as u128);
    }
    if hi == 0 {
        return Some(if lo == 0 { 0.0 } else { crate::fpu_guard::round_up_u128(lo, emin, false) });
    }
    // top 128 bits [sh, sh + 128) and a sticky bit for the rest (n >= 2^127)
    let sh = 128 - hi.leading_zeros(); // 1..=127
    let top = (hi << (128 - sh)) | (lo >> sh);
    let sticky = lo & ((1u128 << sh) - 1) != 0;
    Some(crate::fpu_guard::round_up_u128(top, emin + sh as i64, sticky))
}

/// Shared `collapse` rule for an exact interval `[lo, hi]`.
pub fn collapse_interval(lo: &BigRat, hi: &BigRat, mode: RoundingMode) -> Collapse {
    let a = lo.to_f64(mode);
    let b = hi.to_f64(mode);
    if a == b {
        Collapse::Unique(a)
    } else {
        Collapse::Ambiguous { lo: lo.to_f64(RoundingMode::Rd), hi: hi.to_f64(RoundingMode::Ru) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_ops_and_flush_are_exact() {
        let mut acc = ExactIntAcc::new();
        for i in 0..40_000u32 {
            let x = (i as f64 + 0.5) * if i % 2 == 0 { 1.0 } else { -1.0 };
            acc.add_product(x, 3.0).unwrap();
        }
        // pairs (2k + 0.5) - (2k + 1.5) = -1, 20000 pairs, times 3
        assert_eq!(acc.value(), BigRat::from_i64(-60_000));
    }

    #[test]
    fn merge_is_associative() {
        let vals = [1e300, -1e-300, 3.5, -7.25, f64::MAX, f64::MIN_POSITIVE];
        let mut parts: [ExactIntAcc; 3] = [ExactIntAcc::new(), ExactIntAcc::new(), ExactIntAcc::new()];
        for (i, v) in vals.iter().enumerate() {
            parts[i % 3].add_product(*v, 1.5).unwrap();
        }
        let mut ab = parts[0].clone();
        ab.merge(&parts[1]);
        ab.merge(&parts[2]);
        let mut bc = parts[1].clone();
        bc.merge(&parts[2]);
        let mut a_bc = parts[0].clone();
        a_bc.merge(&bc);
        assert_eq!(ab.value(), a_bc.value());
    }

    #[test]
    fn merge_flushes_before_limb_overflow() {
        // a part whose limb 0 is at the flushed maximum 2^48 - 1, pending_ops = 0
        let mut part = ExactIntAcc::new();
        part.add_u128_at_bit(false, (1u128 << 48) - 1, 0).unwrap();
        part.flush();
        assert_eq!(part.pending_ops, 0);
        // 40 000 merges would push an unflushed limb to ~2^63.3 (i64 overflow)
        let mut total = ExactIntAcc::new();
        for _ in 0..40_000 {
            total.merge(&part);
            assert!(total.pending_ops < FLUSH_INTERVAL);
        }
        let expect = BigRat::from_int(BigInt::from_u64(((1u64 << 48) - 1) * 40_000)).mul_pow2(Q_EXP);
        assert_eq!(total.value(), expect);
    }

    /// Deterministic xorshift stream of awkward binary64 values (both signs,
    /// subnormals, extremes, exact cancellations).
    fn awkward(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        match *seed % 8 {
            0 => f64::from_bits(*seed >> 12), // subnormal or tiny
            1 => f64::MAX * if *seed & 1 == 0 { 1.0 } else { -1.0 },
            2 => f64::MIN_POSITIVE,
            _ => {
                let bits = (*seed & 0x800F_FFFF_FFFF_FFFF) | ((((*seed >> 52) % 2046) + 1) << 52);
                f64::from_bits(bits)
            }
        }
    }

    #[test]
    fn abs_to_f64_up_matches_bigrat_path() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut acc = ExactIntAcc::new();
        for round in 0..400 {
            acc.reset();
            let terms = 1 + round % 9;
            for t in 0..terms {
                let (x, y) = (awkward(&mut seed), awkward(&mut seed));
                if round % 3 == 0 && t == 0 {
                    let idx = (seed % 65) as u8;
                    acc.add_product_phase(x, idx, y).unwrap();
                } else {
                    acc.add_product(x, y).unwrap();
                }
                if round % 5 == 0 {
                    acc.add_product(-x, y).unwrap(); // exact cancellation
                }
            }
            let fast = acc.abs_to_f64_up();
            let slow = acc.value().abs().to_f64(RoundingMode::Ru);
            assert_eq!(fast.to_bits(), slow.to_bits(), "round {round}: {fast:e} vs {slow:e}");
            assert_eq!(acc.is_zero(), acc.value().is_zero());
        }
        // values that only the remainder of the promoted division keeps non-zero
        let mut p = ExactIntAcc::new();
        p.add_product_phase(f64::from_bits(1), crate::phase::phase_index(-4, -4) as u8, f64::from_bits(1)).unwrap();
        assert_eq!(p.abs_to_f64_up().to_bits(), p.value().abs().to_f64(RoundingMode::Ru).to_bits());
        assert_eq!(p.abs_to_f64_up(), f64::from_bits(1));
        assert_eq!(ExactIntAcc::new().abs_to_f64_up().to_bits(), 0);
    }

    #[test]
    fn reset_is_indistinguishable_from_new() {
        let mut acc = ExactIntAcc::new();
        acc.add_product(1e300, 1e8).unwrap();
        acc.add_product_phase(3.0, 9, -5.0).unwrap();
        acc.add_radius(0.25);
        acc.reset();
        let fresh = ExactIntAcc::new();
        assert_eq!(acc.limbs(), fresh.limbs());
        assert_eq!(
            (acc.pending_ops(), acc.radius_upper(), acc.is_phase_promoted(), acc.contributions(), acc.active_bitmaps()),
            (0, 0.0, false, 0, (0, 0))
        );
        assert!(acc.is_zero());
    }

    #[test]
    fn merge_of_mixed_modes_without_clone_is_exact() {
        let mut a = ExactIntAcc::new();
        let mut b = ExactIntAcc::new();
        a.add_product(1.5, 2.0).unwrap();
        b.add_product_phase(0.5, crate::phase::phase_index(1, 0) as u8, 4.0).unwrap();
        let (va, vb) = (a.value(), b.value());
        let mut ab = a.clone();
        ab.merge(&b); // self pure, other promoted
        let mut ba = b.clone();
        ba.merge(&a); // self promoted, other pure (rare clone path)
        assert_eq!(ab.value(), &va + &vb);
        assert_eq!(ba.value(), &va + &vb);
        assert!(ab.pending_ops() < FLUSH_INTERVAL && ba.pending_ops() < FLUSH_INTERVAL);
    }

    #[test]
    fn phase_promotion_is_exact() {
        let mut acc = ExactIntAcc::new();
        acc.add_product(2.0, 3.0).unwrap();
        // phase idx of (b,d) = (1,0) is 8 → value 0.5·3 · 4
        let idx = crate::phase::phase_index(1, 0) as u8;
        acc.add_product_phase(0.5, idx, 4.0).unwrap();
        assert_eq!(acc.value(), BigRat::from_i64(12));
    }

    /// `Σ limbs[i]·2^(48 i)`, the former `to_bigint` construction.
    fn limb_sum(acc: &ExactIntAcc) -> BigInt {
        let mut v = BigInt::zero();
        for (i, &l) in acc.limbs().iter().enumerate() {
            v = v + BigInt::from_i64(l).shl_bits(LIMB_BITS as u64 * i as u64);
        }
        v
    }

    /// Review P1/P3: the inline product path (`inject_u128`) leaves exactly
    /// the state of the general 192-bit `inject` (limbs,
    /// bitmaps, counters, across flushes), and the windowed `to_bigint` equals
    /// the plain limb sum, positive, negative and promoted.
    #[test]
    fn product_fast_path_and_to_bigint_match_reference() {
        let mut seed = 0x0123_4567_89AB_CDEFu64;
        let (mut fast, mut slow) = (ExactIntAcc::new(), ExactIntAcc::new());
        for i in 0..40_000u32 {
            let (x, y) = (awkward(&mut seed), awkward(&mut seed));
            let (nx, mx, qx) = decompose_f64(x).unwrap();
            let (ny, my, qy) = decompose_f64(y).unwrap();
            let rf = fast.add_product(x, y);
            let v = mx as u128 * my as u128;
            let rs = slow.inject(nx != ny, [v as u64, (v >> 64) as u64, 0], qx as i64 + qy as i64 - Q_EXP);
            assert_eq!(rf, rs, "op {i}");
            if i % 997 == 0 {
                assert_eq!(fast.limbs(), slow.limbs(), "op {i}");
                assert_eq!(
                    (fast.active_bitmaps(), fast.pending_ops(), fast.contributions()),
                    (slow.active_bitmaps(), slow.pending_ops(), slow.contributions()),
                    "op {i}"
                );
                assert_eq!(fast.to_bigint(), limb_sum(&fast), "op {i}");
            }
        }
        assert_eq!(fast.limbs(), slow.limbs());
        // a negative total, and the promoted mode
        let mut neg = ExactIntAcc::new();
        neg.add_product(-3.0, 1e200).unwrap();
        neg.add_product(1.0, 1e-300).unwrap();
        assert!(neg.to_bigint().is_negative());
        assert_eq!(neg.to_bigint(), limb_sum(&neg));
        neg.add_product_phase(0.75, crate::phase::phase_index(2, -1) as u8, -1e10).unwrap();
        assert!(neg.is_phase_promoted());
        assert_eq!(neg.to_bigint(), limb_sum(&neg));
        assert_eq!(ExactIntAcc::new().to_bigint(), BigInt::zero());
    }

    /// Review P5: the 256-bit small-window dot gives `abs_to_f64_up` of the
    /// exact accumulator bit for bit whenever it answers, and declines
    /// (`None`) wide spreads, too many terms and non-finite inputs.
    #[test]
    fn small_dot_matches_exact_accumulator() {
        fn next(s: &mut u64) -> u64 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s
        }
        // binary exponent fields clustered around `centre` (spread up to 70
        // per factor), subnormals included at the bottom of the range
        fn val(s: &mut u64, centre: i64, spread: u64) -> f64 {
            let r = next(s);
            if r.is_multiple_of(17) {
                return 0.0;
            }
            let be = (centre + (r % spread) as i64 - spread as i64 / 2).clamp(0, 2046) as u64;
            f64::from_bits((r & (1u64 << 63)) | (be << 52) | (next(s) & ((1u64 << 52) - 1)))
        }
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut answered = 0;
        for round in 0..4000u32 {
            let centre = (next(&mut seed) % 2046) as i64;
            let spread = 1 + next(&mut seed) % 70;
            let n = (round % 23) as usize;
            let mut xs: Vec<f64> = (0..n).map(|_| val(&mut seed, centre, spread)).collect();
            let mut ys: Vec<f64> = (0..n).map(|_| val(&mut seed, centre, spread)).collect();
            if round % 7 == 0 && n >= 2 {
                // exact cancellation of the first two products
                xs[1] = xs[0];
                ys[1] = -ys[0];
            }
            let adds: Vec<f64> = (0..(round % 3) as usize).map(|_| val(&mut seed, centre, spread)).collect();
            let mut acc = ExactIntAcc::new();
            for &c in &adds {
                acc.add_f64(c).unwrap();
            }
            for i in 0..n {
                acc.add_product(xs[i], ys[i]).unwrap();
            }
            if let Some(got) = small_dot_abs_up(&adds, n, |i| (xs[i], ys[i])) {
                answered += 1;
                assert_eq!(got.to_bits(), acc.abs_to_f64_up().to_bits(), "round {round}");
            }
        }
        assert!(answered > 1500, "only {answered} answered");
        // exact cancellation to zero, single subnormal product, sums >= 2^128 units
        let tiny = f64::from_bits(1);
        assert_eq!(small_dot_abs_up(&[], 2, |i| [(3.0, 0.5), (-3.0, 0.5)][i]), Some(0.0));
        assert_eq!(small_dot_abs_up(&[], 1, |_| (tiny, 0.5)), Some(tiny));
        assert_eq!(small_dot_abs_up(&[1.0], 1, |_| (f64::from_bits((1023 - 60) << 52), -1.0)), Some(1.0)); // RU(1 - 2^-60)
        assert_eq!(small_dot_abs_up(&[1.0], 1, |_| (tiny, -1.0)), None); // spread ~1022 bits
        // 64 products of 106-bit width spread over 40 binary places: the sum
        // needs the high word and the sticky bit
        let odd = f64::from_bits(0x433F_FFFF_FFFF_FFFF); // 2^53 - 1
        let term = |i: usize| (odd, if i.is_multiple_of(2) { odd } else { odd * f64::from_bits((1023 + 40) << 52) });
        let mut acc = ExactIntAcc::new();
        for i in 0..64 {
            let (x, y) = term(i);
            acc.add_product(x, y).unwrap();
        }
        let got = small_dot_abs_up(&[], 64, term);
        assert_eq!(got.map(f64::to_bits), Some(acc.abs_to_f64_up().to_bits()));
        // declined: non-finite, > 64 terms, spread > 140
        assert_eq!(small_dot_abs_up(&[f64::NAN], 0, |_| (0.0, 0.0)), None);
        assert_eq!(small_dot_abs_up(&[], 1, |_| (f64::INFINITY, 1.0)), None);
        assert_eq!(small_dot_abs_up(&[], 65, |_| (1.0, 1.0)), None);
        assert_eq!(small_dot_abs_up(&[1.0], 1, |_| (1e-30, 1e-30)), None);
    }
}
