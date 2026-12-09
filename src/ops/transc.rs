//! Rigorous transcendental kernels (no `libm`, no FPU state).
//!
//! Each kernel returns an outward-rounded dyadic enclosure `[lo, hi]` of the true
//! value. The series are evaluated in **fixed point**: an integer `N` stands for
//! `N·2^-P`, and every product and quotient is rounded *toward the bound being
//! computed* (`floor` for a lower bound, `ceil` for an upper bound), so each
//! partial result stays on its side of the exact value by induction. Truncation
//! is covered by an explicit tail term. Exact rational partial sums (the previous
//! approach) have denominators growing like `k!·2^(P·k)` and need a gcd per step;
//! fixed point keeps every operand at about `P` bits and needs none.
//!
//! Precision: kernels work with `P = p + 8` guard bits (plus the magnitude
//! exponent where needed), and results are rounded outward to `p` significant
//! bits with `p >= WP = 160`, far below the 113-bit Cold centre ulp.

use alloc::vec::Vec;

use crate::bigint::{BigInt, BigRat};

/// Working precision (bits) of the kernels; results are later closed by `pack`
/// (113-bit centres), so this keeps the kernel error far below the format ulp.
pub const WP: u32 = 160;

/// Round `x` to a dyadic with `prec` significant bits, toward `+inf` if `up`.
pub fn round_dir(x: &BigRat, prec: u32, up: bool) -> BigRat {
    let e = match x.floor_log2_abs() {
        Some(e) => e,
        None => return BigRat::zero(),
    };
    let k = prec as i64 - 1 - e;
    let s = x.mul_pow2(k);
    let n = if up { s.ceil() } else { s.floor() };
    BigRat::from_int(n).mul_pow2(-k)
}

/// Upward rounding to `bits` significant bits.
pub fn round_up_bits(x: &BigRat, bits: u32) -> BigRat {
    round_dir(x, bits, true)
}

// ─────────────────────────── fixed-point helpers ───────────────────────────

/// Dyadic working value `m · 2^e` (never gcd-normalised).
#[derive(Clone, Debug)]
struct Dy {
    m: BigInt,
    e: i64,
}

impl Dy {
    fn new(m: BigInt, e: i64) -> Dy {
        Dy { m, e }
    }
    /// Round to at most `p` significant bits, toward `+inf` if `up`, else `-inf`.
    fn round(self, p: u32, up: bool) -> Dy {
        let k = self.m.bit_length() as i64 - p as i64;
        if k <= 0 {
            return self;
        }
        Dy { m: shr_dir(&self.m, k as u64, up), e: self.e + k }
    }
    fn mul(&self, o: &Dy) -> Dy {
        Dy { m: &self.m * &o.m, e: self.e + o.e }
    }
    /// Directed `1/self` with `p` significant bits (`self > 0`).
    fn recip(&self, p: u32, up: bool) -> Dy {
        let k = p as u64 + self.m.bit_length() + 2;
        let num = BigInt::pow2(k);
        let q = if up { num.div_ceil(&self.m) } else { num.div_floor(&self.m) }.unwrap_or_default();
        Dy { m: q, e: -(k as i64) - self.e }.round(p, up)
    }
    fn to_rat(&self) -> BigRat {
        BigRat::from_int(self.m.clone()).mul_pow2(self.e)
    }
}

/// `floor` (or `ceil` if `up`) of `a / 2^bits`.
fn shr_dir(a: &BigInt, bits: u64, up: bool) -> BigInt {
    if up {
        a.shr_ceil(bits)
    } else {
        a.shr_floor(bits)
    }
}

/// `floor` (or `ceil` if `up`) of `a / d`, `d > 0`. Nested directed divisions
/// compose exactly: `floor(floor(a/b)/c) = floor(a/(bc))` (same for `ceil`).
fn div_dir(a: &BigInt, d: u64, up: bool) -> BigInt {
    let d = BigInt::from_u64(d);
    if up { a.div_ceil(&d) } else { a.div_floor(&d) }.unwrap_or_default()
}

/// Directed fixed-point image `x·2^pb`.
fn to_fixed(x: &BigRat, pb: u64, up: bool) -> BigInt {
    let s = x.mul_pow2(pb as i64);
    if up {
        s.ceil()
    } else {
        s.floor()
    }
}

/// `x = n·2^-k` exactly? Returns `(n, k)` for a dyadic `x`.
fn dyadic_parts(x: &BigRat) -> Option<(BigInt, u64)> {
    let den = x.denom();
    let k = den.trailing_zeros();
    if den.bit_length() == k + 1 {
        Some((x.numer().clone(), k))
    } else {
        None
    }
}

// ─────────────────────────────── sqrt ───────────────────────────────

/// `[⌊√x⌋, ⌈√x⌉]` at `prec` bits; exact for perfect squares (`x >= 0`).
pub fn sqrt_bounds(x: &BigRat, prec: u32) -> (BigRat, BigRat) {
    let e = match x.floor_log2_abs() {
        Some(e) if !x.is_negative() => e,
        _ => return (BigRat::zero(), BigRat::zero()),
    };
    let k = prec as i64 + 2 - e.div_euclid(2);
    let s = x.mul_pow2(2 * k);
    let lo = s.floor().isqrt();
    let nhi = s.ceil();
    let t = nhi.isqrt();
    let hi = if &t * &t == nhi { t } else { t + BigInt::one() };
    (BigRat::from_int(lo).mul_pow2(-k), BigRat::from_int(hi).mul_pow2(-k))
}

/// Upper bound of `sqrt(a^2 + b^2)`.
pub fn hypot_up(a: &BigRat, b: &BigRat) -> BigRat {
    sqrt_bounds(&(a * a + b * b), 80).1
}

// ──────────────────── fixed-capacity naturals (review P5) ────────────────────

/// Words of [`Fx`]: 1024 bits.
const FX_WORDS: usize = 16;

/// Fixed-capacity natural number (little-endian `u64` words, `len` used).
///
/// The series loops below run on `Fx` when their precision fits, performing
/// the very same integer steps as the `BigInt` code (products, `floor`/`ceil`
/// shifts, `floor`/`ceil` small divisions, sums) without heap traffic, so the
/// resulting integers, and every bound built from them, are identical.
#[derive(Clone, Copy)]
struct Fx {
    len: usize,
    w: [u64; FX_WORDS],
}

impl Fx {
    const ZERO: Fx = Fx { len: 0, w: [0; FX_WORDS] };

    fn trimmed(mut self) -> Fx {
        while self.len > 0 && self.w[self.len - 1] == 0 {
            self.len -= 1;
        }
        self
    }
    /// `|x|`, if it fits.
    fn from_big(x: &BigInt) -> Option<Fx> {
        let m = x.mag_words();
        if m.len() > 2 * FX_WORDS {
            return None;
        }
        let mut f = Fx::ZERO;
        for (i, &d) in m.iter().enumerate() {
            f.w[i / 2] |= (d as u64) << (32 * (i % 2));
        }
        f.len = m.len().div_ceil(2);
        Some(f.trimmed())
    }
    fn to_big(self) -> BigInt {
        let mut v: Vec<u32> = Vec::with_capacity(2 * self.len);
        for &d in &self.w[..self.len] {
            v.push(d as u32);
            v.push((d >> 32) as u32);
        }
        BigInt::from_words(false, v)
    }
    fn pow2(k: u64) -> Fx {
        let mut f = Fx::ZERO;
        f.w[(k / 64) as usize] = 1u64 << (k % 64);
        f.len = (k / 64) as usize + 1;
        f
    }
    fn is_zero(&self) -> bool {
        self.len == 0
    }
    /// `self > 1`
    fn gt_one(&self) -> bool {
        self.len > 1 || (self.len == 1 && self.w[0] > 1)
    }
    fn bits(&self) -> u64 {
        if self.len == 0 {
            0
        } else {
            64 * self.len as u64 - self.w[self.len - 1].leading_zeros() as u64
        }
    }
    /// `self · o`; the caller guarantees the product fits (`bits <= 1024`).
    /// Then `self.len + o.len <= 17`, so every `i + j` indexes a word, and a
    /// carry that would land at word 16 is zero (each row's partial product
    /// is at most the full one).
    fn mul(&self, o: &Fx) -> Fx {
        let mut r = Fx::ZERO;
        debug_assert!(self.bits() + o.bits() <= 64 * FX_WORDS as u64);
        for i in 0..self.len {
            let mut carry: u128 = 0;
            for j in 0..o.len {
                let t = self.w[i] as u128 * o.w[j] as u128 + r.w[i + j] as u128 + carry;
                r.w[i + j] = t as u64;
                carry = t >> 64;
            }
            if i + o.len < FX_WORDS {
                r.w[i + o.len] = carry as u64;
            } else {
                debug_assert_eq!(carry, 0);
            }
        }
        r.len = (self.len + o.len).min(FX_WORDS);
        r.trimmed()
    }
    fn add(&self, o: &Fx) -> Fx {
        let mut r = Fx::ZERO;
        let n = self.len.max(o.len);
        let mut carry = 0u64;
        for i in 0..n {
            let (s1, c1) = self.w[i].overflowing_add(o.w[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            r.w[i] = s2;
            carry = (c1 | c2) as u64;
        }
        r.len = n;
        if carry != 0 {
            r.w[n] = 1;
            r.len = n + 1;
        }
        r
    }
    /// `floor` (or `ceil` if `up`) of `self / 2^k`.
    fn shr_dir(&self, k: u64, up: bool) -> Fx {
        let (ws, bs) = ((k / 64) as usize, (k % 64) as u32);
        let mut r = Fx::ZERO;
        if ws < self.len {
            for i in ws..self.len {
                let hi = if bs > 0 && i + 1 < self.len { self.w[i + 1] << (64 - bs) } else { 0 };
                r.w[i - ws] = (self.w[i] >> bs) | hi;
            }
            r.len = self.len - ws;
            r = r.trimmed();
        }
        if up {
            let below = self.w[..ws.min(self.len)].iter().any(|&x| x != 0) || (bs > 0 && ws < self.len && self.w[ws] & ((1u64 << bs) - 1) != 0);
            if below {
                r = r.add(&Fx::pow2(0));
            }
        }
        r
    }
    /// `floor` (or `ceil` if `up`) of `self / d`, `d > 0`.
    fn div_dir(&self, d: u64, up: bool) -> Fx {
        let mut r = Fx::ZERO;
        let mut rem: u128 = 0;
        for i in (0..self.len).rev() {
            let cur = (rem << 64) | self.w[i] as u128;
            r.w[i] = (cur / d as u128) as u64;
            rem = cur % d as u128;
        }
        r.len = self.len;
        r = r.trimmed();
        if up && rem != 0 {
            r = r.add(&Fx::pow2(0));
        }
        r
    }
}

// ─────────────────────────────── exp ───────────────────────────────

/// `exp(y)·2^pb` for `0 <= y <= 1/2`, from `Y = y·2^pb` already rounded in the
/// direction `up`. Lower: each term `T_k = ⌊T_{k-1}·Y / (k·2^pb)⌋`, series
/// truncated (all terms positive, so the partial sum is below `exp(y)`). Upper:
/// each term rounded up until a term is `<= 1` unit; that term is added once
/// more for the tail `Σ_{j>K} y^j/j! <= t_K·(y/(K+1))/(1 - y/(K+2)) <= t_K`.
fn exp_fixed(y: &BigInt, pb: u64, up: bool) -> BigInt {
    exp_fixed_fx(y, pb, up).unwrap_or_else(|| exp_fixed_big(y, pb, up))
}

/// [`exp_fixed`] on [`Fx`]: term <= 2^pb, y < 2^pb, products < 2^(2 pb + 1).
/// `None` when the precision does not fit the fixed capacity.
fn exp_fixed_fx(y: &BigInt, pb: u64, up: bool) -> Option<BigInt> {
    if 2 * pb + 2 > 64 * FX_WORDS as u64 {
        return None;
    }
    let yf = Fx::from_big(y)?;
    let mut term = Fx::pow2(pb);
    let mut sum = term;
    let mut k = 1u64;
    while k < 100_000 {
        term = term.mul(&yf).shr_dir(pb, up).div_dir(k, up);
        sum = sum.add(&term);
        if (up && !term.gt_one()) || (!up && term.is_zero()) {
            break;
        }
        k += 1;
    }
    if up {
        sum = sum.add(&term);
    }
    Some(sum.to_big())
}

/// [`exp_fixed`] on [`BigInt`] (any precision).
fn exp_fixed_big(y: &BigInt, pb: u64, up: bool) -> BigInt {
    let one = BigInt::one();
    let mut term = BigInt::pow2(pb);
    let mut sum = term.clone();
    let mut k = 1u64;
    while k < 100_000 {
        term = div_dir(&shr_dir(&(&term * y), pb, up), k, up);
        sum = sum + &term;
        if (up && term <= one) || (!up && term.is_zero()) {
            break;
        }
        k += 1;
    }
    if up {
        sum = sum + &term;
    }
    sum
}

/// One directed bound of `exp(x)`: lower (`up = false`) or upper (`up = true`).
/// `None` when `x > 14200` (beyond every format bound).
pub fn exp_bound(x: &BigRat, up: bool) -> Option<BigRat> {
    if x.is_zero() {
        return Some(BigRat::one());
    }
    let lim = BigRat::from_i64(14_200);
    if *x > lim {
        return None;
    }
    if *x < lim.negated() {
        // exp(-14200) < 2^-20486
        return Some(if up { BigRat::pow2(-20_480) } else { BigRat::zero() });
    }
    let neg = x.is_negative();
    // exp(-y) = 1/exp(y): a lower bound of exp(x < 0) needs an upper exp(y)
    let dir = up != neg;
    let y = x.abs();
    let ly = y.floor_log2_abs().unwrap_or(0);
    let s = core::cmp::max(0, ly + 10) as u32; // y·2^-s < 2^-9
    let p = WP + s + 16; // s squarings cost s bits
    let pb = p as u64 + 8;
    let yi = to_fixed(&y.mul_pow2(-(s as i64)), pb, dir); // exp is increasing
    let mut v = Dy::new(exp_fixed(&yi, pb, dir), -(pb as i64)).round(p, dir);
    for _ in 0..s {
        v = v.mul(&v).round(p, dir);
    }
    if neg {
        v = v.recip(p, up);
    }
    Some(v.to_rat())
}

/// Enclosure of `exp(x)`; `None` when `x > 14200` (beyond every format bound).
pub fn exp_bounds(x: &BigRat) -> Option<(BigRat, BigRat)> {
    Some((exp_bound(x, false)?, exp_bound(x, true)?))
}

// ─────────────────────────────── ln ───────────────────────────────

/// `atanh(z)·2^pb` for `0 <= z <= 1/3`, from `Z = z·2^pb` rounded in the
/// direction `up`. Lower: truncated positive series, terms rounded down. Upper:
/// terms rounded up until a term is `<= 1` unit, plus that term again for the
/// tail `Σ_{j>K} z^(2j+1)/(2j+1) <= t_K·z²/(1 - z²) <= t_K/8`.
fn atanh_fixed(z: &BigInt, pb: u64, up: bool) -> BigInt {
    if z.is_zero() {
        return BigInt::zero();
    }
    let one = BigInt::one();
    let z2 = shr_dir(&(z * z), pb, up);
    let mut pw = z.clone();
    let mut term = z.clone();
    let mut sum = z.clone();
    let mut k = 0u64;
    while k < 100_000 && !((up && term <= one) || (!up && term.is_zero())) {
        k += 1;
        pw = shr_dir(&(&pw * &z2), pb, up);
        term = div_dir(&pw, 2 * k + 1, up);
        sum = sum + &term;
    }
    if up {
        sum = sum + &term;
    }
    sum
}

/// `ln 2 · 2^pb` bound via `ln 2 = 2 atanh(1/3)`.
fn ln2_fixed(pb: u64, up: bool) -> BigInt {
    let third = div_dir(&BigInt::pow2(pb), 3, up);
    atanh_fixed(&third, pb, up).shl_bits(1)
}

/// Enclosure of `ln 2 = 2 atanh(1/3)` at `p` bits.
pub fn ln2_bounds(p: u32) -> (BigRat, BigRat) {
    let pb = p as u64 + 8;
    (
        Dy::new(ln2_fixed(pb, false), -(pb as i64)).round(p, false).to_rat(),
        Dy::new(ln2_fixed(pb, true), -(pb as i64)).round(p, true).to_rat(),
    )
}

/// One directed bound of `ln(x)` for `x > 0` (lower if `!up`).
/// With `x = m·2^e`, `m ∈ [1, 2)`: `ln x = e·ln 2 + 2 atanh((m-1)/(m+1))`.
pub fn ln_bound(x: &BigRat, up: bool) -> BigRat {
    if *x == BigRat::one() {
        return BigRat::zero();
    }
    let e = x.floor_log2_abs().unwrap_or(0);
    let m = x.mul_pow2(-e);
    let p = WP + 8 + (64 - e.unsigned_abs().leading_zeros());
    let pb = p as u64 + 8;
    // atanh is increasing in z = (m-1)/(m+1) ∈ [0, 1/3)
    let z = (&m - &BigRat::one()).checked_div(&(&m + &BigRat::one())).unwrap_or_default();
    let mut total = atanh_fixed(&to_fixed(&z, pb, up), pb, up).shl_bits(1);
    if e != 0 {
        // a negative e flips which bound of ln 2 bounds e·ln 2 from the `up` side
        total = total + BigInt::from_i64(e) * ln2_fixed(pb, up == (e > 0));
    }
    Dy::new(total, -(pb as i64)).round(p, up).to_rat()
}

/// Enclosure of `ln(x)` for `x > 0`.
pub fn ln_bounds(x: &BigRat) -> (BigRat, BigRat) {
    (ln_bound(x, false), ln_bound(x, true))
}

// ─────────────────────────────── π, sin, cos ───────────────────────────────

/// Fixed-point bounds of `atan(1/n) · 2^P` (alternating series, |R| < 1 unit).
fn atan_inv_fixed(n: u64, pbits: u64) -> (BigInt, BigInt) {
    let one = BigInt::pow2(pbits);
    let n2 = BigInt::from_u64(n * n);
    let mut pw = BigInt::from_u64(n);
    let mut lo = BigInt::zero();
    let mut hi = BigInt::zero();
    let mut k: u64 = 0;
    loop {
        let d = &pw * &BigInt::from_u64(2 * k + 1);
        let t_lo = one.div_floor(&d).unwrap_or_default();
        if t_lo.is_zero() {
            break;
        }
        let t_hi = one.div_ceil(&d).unwrap_or_default();
        if k.is_multiple_of(2) {
            lo = lo + &t_lo;
            hi = hi + &t_hi;
        } else {
            lo = lo - &t_hi;
            hi = hi - &t_lo;
        }
        pw = &pw * &n2;
        k += 1;
    }
    (lo - BigInt::one(), hi + BigInt::one())
}

/// Fractional bits of [`PI_WORDS`].
const PI_FRAC_BITS: u64 = 4414;
/// `floor(π · 2^4414)` as 69 big-endian 64-bit words (4416 bits), generated
/// from the Machin enclosure below at 4480 bits and re-verified against it by
/// the test `pi_table_matches_machin` (review L4). Covers every working
/// precision `trig_interval` uses (`p + 12 <= 160 + 4097 + 12 + 8 < 4414`).
#[rustfmt::skip]
const PI_WORDS: [u64; 69] = [
    0xC90FDAA22168C234, 0xC4C6628B80DC1CD1, 0x29024E088A67CC74, 0x020BBEA63B139B22,
    0x514A08798E3404DD, 0xEF9519B3CD3A431B, 0x302B0A6DF25F1437, 0x4FE1356D6D51C245,
    0xE485B576625E7EC6, 0xF44C42E9A637ED6B, 0x0BFF5CB6F406B7ED, 0xEE386BFB5A899FA5,
    0xAE9F24117C4B1FE6, 0x49286651ECE45B3D, 0xC2007CB8A163BF05, 0x98DA48361C55D39A,
    0x69163FA8FD24CF5F, 0x83655D23DCA3AD96, 0x1C62F356208552BB, 0x9ED529077096966D,
    0x670C354E4ABC9804, 0xF1746C08CA18217C, 0x32905E462E36CE3B, 0xE39E772C180E8603,
    0x9B2783A2EC07A28F, 0xB5C55DF06F4C52C9, 0xDE2BCBF695581718, 0x3995497CEA956AE5,
    0x15D2261898FA0510, 0x15728E5A8AAAC42D, 0xAD33170D04507A33, 0xA85521ABDF1CBA64,
    0xECFB850458DBEF0A, 0x8AEA71575D060C7D, 0xB3970F85A6E1E4C7, 0xABF5AE8CDB0933D7,
    0x1E8C94E04A25619D, 0xCEE3D2261AD2EE6B, 0xF12FFA06D98A0864, 0xD87602733EC86A64,
    0x521F2B18177B200C, 0xBBE117577A615D6C, 0x770988C0BAD946E2, 0x08E24FA074E5AB31,
    0x43DB5BFCE0FD108E, 0x4B82D120A9210801, 0x1A723C12A787E6D7, 0x88719A10BDBA5B26,
    0x99C327186AF4E23C, 0x1A946834B6150BDA, 0x2583E9CA2AD44CE8, 0xDBBBC2DB04DE8EF9,
    0x2E8EFC141FBECAA6, 0x287C59474E6BC05D, 0x99B2964FA090C3A2, 0x233BA186515BE7ED,
    0x1F612970CEE2D7AF, 0xB81BDD762170481C, 0xD0069127D5B05AA9, 0x93B4EA988D8FDDC1,
    0x86FFB7DC90A6C08F, 0x4DF435C934028492, 0x36C3FAB4D27C7026, 0xC1D4DCB2602646DE,
    0xC9751E763DBA37BD, 0xF8FF9406AD9E530E, 0xE5DB382F413001AE, 0xB06A53ED9027D831,
    0x179727B0865A8918,
];

/// `floor(π · 2^pb)` from the table (`None` beyond its precision).
fn pi_table_floor(pb: u64) -> Option<BigInt> {
    if pb > PI_FRAC_BITS {
        return None;
    }
    // Review P5: only the leading `w` words are read, as one little-endian
    // word vector (no 69-step shift-and-add). They hold `floor(π·2^f)` with
    // `f = 64 w - 2 >= pb`, and floor(floor(y) / 2^k) = floor(y / 2^k).
    let w = pb.div_ceil(64).max(1) as usize + 1;
    let w = w.min(PI_WORDS.len());
    let f = PI_FRAC_BITS + 64 * w as u64 - 64 * PI_WORDS.len() as u64;
    let mut words: Vec<u32> = Vec::with_capacity(2 * w);
    for &x in PI_WORDS[..w].iter().rev() {
        words.push(x as u32);
        words.push((x >> 32) as u32);
    }
    Some(BigInt::from_words(false, words).shr_trunc(f - pb))
}

/// Enclosure of `π` at `p` bits (fixed point `2^-(p+8)`).
///
/// Up to 4406 bits: the precomputed table, `[F, F + 1]·2^-(p+8)` with
/// `F = floor(π 2^(p+8))` (π is irrational, so both inequalities are strict).
/// Beyond: Machin's formula, as before.
pub fn pi_bounds(p: u32) -> (BigRat, BigRat) {
    let pb = p as u64 + 8;
    if let Some(f) = pi_table_floor(pb) {
        let hi = &f + &BigInt::one();
        return (BigRat::from_int(f).mul_pow2(-(pb as i64)), BigRat::from_int(hi).mul_pow2(-(pb as i64)));
    }
    pi_bounds_machin(pb)
}

/// Machin: `π = 16 atan(1/5) - 4 atan(1/239)` at fixed point `2^-pb`.
fn pi_bounds_machin(pb: u64) -> (BigRat, BigRat) {
    let (a5l, a5h) = atan_inv_fixed(5, pb);
    let (a2l, a2h) = atan_inv_fixed(239, pb);
    let k16 = BigInt::from_u64(16);
    let k4 = BigInt::from_u64(4);
    let lo = &k16 * &a5l - &k4 * &a2h;
    let hi = &k16 * &a5h - &k4 * &a2l;
    (BigRat::from_int(lo).mul_pow2(-(pb as i64)), BigRat::from_int(hi).mul_pow2(-(pb as i64)))
}

/// `(lo, hi)` of `sin(r)` (`cos(r)` if `cos`) for a dyadic `0 < |r| < 1`.
///
/// Fixed point at scale `2^-pb` with `r = R·2^-pb` **exact** (`pb` covers both
/// the dyadic denominator of `r` and `p + 8` bits below the magnitude of the
/// result). Term magnitudes are carried as a pair `A_k <= |t_k|·2^pb <= B_k`
/// (`A` rounded down, `B` up); a positive term adds `A` to `lo` and `B` to `hi`,
/// a negative one subtracts `B` from `lo` and `A` from `hi`. Because `r² < 1`
/// the term magnitudes decrease, so the alternating remainder after term `K` is
/// at most `|t_{K+1}| <= |t_K| <= B_K`, subtracted from `lo` and added to `hi`.
/// Inputs outside the contract (non-dyadic or `|r| >= 1`) get `[-1, 1]`.
fn sincos_series(r: &BigRat, p: u32, cos: bool) -> (BigRat, BigRat) {
    let one = BigRat::one();
    if r.is_zero() {
        return if cos { (one.clone(), one) } else { (BigRat::zero(), BigRat::zero()) };
    }
    let e = r.floor_log2_abs().unwrap_or(0);
    let (num, kden) = match dyadic_parts(r) {
        Some(t) if e < 0 => t,
        _ => return (one.negated(), one),
    };
    let pb = core::cmp::max(kden, p as u64 + 8 + e.unsigned_abs());
    let rr = num.shl_bits(pb - kden);
    let r2 = &rr * &rr; // scale 2^-2pb
    let first_positive = cos || !rr.is_negative();
    let (lo, hi) = sincos_fixed_fx(&rr, &r2, pb, cos, first_positive).unwrap_or_else(|| sincos_fixed_big(&rr, &r2, pb, cos, first_positive));
    (Dy::new(lo, -(pb as i64)).round(p, false).to_rat(), Dy::new(hi, -(pb as i64)).round(p, true).to_rat())
}

/// Fixed-point bounds `(lo, hi)·2^-pb` of the sin (or cos) series at
/// `rr·2^-pb`, `r2 = rr^2`, on [`Fx`]: a, b <= 2^pb, r2 < 2^(2 pb), products
/// < 2^(3 pb + 1). `lo` and `hi` are kept as (added, subtracted) magnitude
/// pairs; their differences equal the signed running sums of
/// [`sincos_fixed_big`]. `None` when the precision does not fit.
fn sincos_fixed_fx(rr: &BigInt, r2: &BigInt, pb: u64, cos: bool, first_positive: bool) -> Option<(BigInt, BigInt)> {
    if 3 * pb + 2 > 64 * FX_WORDS as u64 {
        return None;
    }
    let (r2f, raf) = (Fx::from_big(r2)?, Fx::from_big(rr)?);
    let start = if cos { Fx::pow2(pb) } else { raf };
    let (mut a, mut b) = (start, start);
    let (mut lo_p, mut lo_n, mut hi_p, mut hi_n) = (Fx::ZERO, Fx::ZERO, Fx::ZERO, Fx::ZERO);
    if first_positive {
        (lo_p, hi_p) = (a, b);
    } else {
        (lo_n, hi_n) = (b, a);
    }
    let mut k = 0u64;
    while b.gt_one() && k < 100_000 {
        k += 1;
        let d = if cos { (2 * k - 1) * (2 * k) } else { (2 * k) * (2 * k + 1) };
        a = a.mul(&r2f).shr_dir(2 * pb, false).div_dir(d, false);
        b = b.mul(&r2f).shr_dir(2 * pb, true).div_dir(d, true);
        if first_positive == k.is_multiple_of(2) {
            lo_p = lo_p.add(&a);
            hi_p = hi_p.add(&b);
        } else {
            lo_n = lo_n.add(&b);
            hi_n = hi_n.add(&a);
        }
    }
    lo_n = lo_n.add(&b);
    hi_p = hi_p.add(&b);
    Some((lo_p.to_big() - lo_n.to_big(), hi_p.to_big() - hi_n.to_big()))
}

/// [`sincos_fixed_fx`] on [`BigInt`] (any precision).
fn sincos_fixed_big(rr: &BigInt, r2: &BigInt, pb: u64, cos: bool, first_positive: bool) -> (BigInt, BigInt) {
    let ra = rr.abs();
    let (mut a, mut b) = if cos { (BigInt::pow2(pb), BigInt::pow2(pb)) } else { (ra.clone(), ra) };
    let (mut lo, mut hi) = if first_positive { (a.clone(), b.clone()) } else { (b.negated(), a.negated()) };
    let one_i = BigInt::one();
    let mut k = 0u64;
    while b > one_i && k < 100_000 {
        k += 1;
        let d = if cos { (2 * k - 1) * (2 * k) } else { (2 * k) * (2 * k + 1) };
        a = div_dir(&(&a * r2).shr_floor(2 * pb), d, false);
        b = div_dir(&(&b * r2).shr_ceil(2 * pb), d, true);
        if first_positive == k.is_multiple_of(2) {
            lo = lo + &a;
            hi = hi + &b;
        } else {
            lo = lo - &b;
            hi = hi - &a;
        }
    }
    (lo - &b, hi + &b)
}

fn sin_iv(rl: &BigRat, rh: &BigRat, p: u32) -> (BigRat, BigRat) {
    (sincos_series(rl, p, false).0, sincos_series(rh, p, false).1)
}

fn cos_iv(rl: &BigRat, rh: &BigRat, p: u32) -> (BigRat, BigRat) {
    if rl.signum() <= 0 && rh.signum() >= 0 {
        let lo = BigRat::min_of(&sincos_series(rl, p, true).0, &sincos_series(rh, p, true).0);
        (lo, BigRat::one())
    } else if rl.signum() > 0 {
        (sincos_series(rh, p, true).0, sincos_series(rl, p, true).1)
    } else {
        (sincos_series(rl, p, true).0, sincos_series(rh, p, true).1)
    }
}

/// Enclosure of `sin(x)` / `cos(x)` at one rational point via π/2 reduction.
fn trig_point(x: &BigRat, is_cos: bool, pl: &BigRat, ph: &BigRat, p: u32) -> (BigRat, BigRat) {
    let hl = pl.mul_pow2(-1);
    let hh = ph.mul_pow2(-1);
    let k = x.checked_div(&hl).unwrap_or_default().round_half_even();
    let kr = BigRat::from_int(k.clone());
    let (rl, rh) = if !k.is_negative() { (x - &(&kr * &hh), x - &(&kr * &hl)) } else { (x - &(&kr * &hl), x - &(&kr * &hh)) };
    let (rl, rh) = (round_dir(&rl, p, false), round_dir(&rh, p, true));
    let m = k.rem_u32(4);
    let kmod = if k.is_negative() { (4 - m) % 4 } else { m };
    let q = (kmod + if is_cos { 1 } else { 0 }) % 4;
    let negate = |(a, b): (BigRat, BigRat)| (b.negated(), a.negated());
    match q {
        0 => sin_iv(&rl, &rh, p),
        1 => cos_iv(&rl, &rh, p),
        2 => negate(sin_iv(&rl, &rh, p)),
        _ => negate(cos_iv(&rl, &rh, p)),
    }
}

/// Enclosure of `sin([l, u])` or `cos([l, u])`; third value = range widened to
/// `[-1, 1]` because `|x| > 2^4096` (π reduction budget).
pub fn trig_interval(l: &BigRat, u: &BigRat, is_cos: bool) -> (BigRat, BigRat, bool) {
    let one = BigRat::one();
    let mone = one.negated();
    if u - l >= BigRat::from_i64(7) {
        return (mone, one, false);
    }
    let mx = BigRat::max_of(&l.abs(), &u.abs());
    let bits = match mx.floor_log2_abs() {
        Some(e) if e >= 0 => (e + 1) as u32,
        _ => 0,
    };
    if bits > 4096 {
        return (mone, one, true);
    }
    let p = WP + bits + 8;
    let (pl, ph) = pi_bounds(p + 4);
    let (al, ah) = trig_point(l, is_cos, &pl, &ph, p);
    // review L3: a point argument needs one evaluation, not two identical ones
    let (mut lo, mut hi) = if l == u {
        (al, ah)
    } else {
        let (bl, bh) = trig_point(u, is_cos, &pl, &ph, p);
        (BigRat::min_of(&al, &bl), BigRat::max_of(&ah, &bh))
    };
    // interior extrema: sin at π/2 + kπ, cos at kπ, value (-1)^k
    let off = if is_cos { BigRat::zero() } else { BigRat::ratio(1, 2).unwrap_or_default() };
    let kmin = (l.checked_div(&pl).unwrap_or_default() - &off).floor() - BigInt::one();
    let kmax = (u.checked_div(&pl).unwrap_or_default() - &off).floor() + BigInt::one();
    let mut k = kmin;
    while k <= kmax {
        let kk = BigRat::from_int(k.clone()) + &off;
        let (cl, ch) = if !kk.is_negative() { (&kk * &pl, &kk * &ph) } else { (&kk * &ph, &kk * &pl) };
        if ch >= *l && cl <= *u {
            if k.is_odd() {
                lo = mone.clone();
            } else {
                hi = one.clone();
            }
        }
        k = k + BigInt::one();
    }
    (BigRat::max_of(&lo, &mone), BigRat::min_of(&hi, &one), false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn dec(s: &str) -> BigRat {
        BigRat::from_decimal_str(s).unwrap()
    }

    #[test]
    fn pi_digits() {
        let (lo, hi) = pi_bounds(200);
        let p = dec("3.14159265358979323846264338327950288419716939937510");
        let tol = dec("1e-49");
        assert!(lo <= hi && (&p - &lo).abs() < tol && (&hi - &p).abs() < tol);
    }

    /// L4: the 4416-bit table is exactly `floor(π 2^4414)` according to the
    /// rigorous Machin enclosure at 4480 bits, and every table bracket
    /// contains that enclosure's interval.
    #[test]
    fn pi_table_matches_machin() {
        let (ml, mh) = pi_bounds_machin(4480);
        let floor_at = |x: &BigRat, k: i64| x.mul_pow2(k).floor();
        assert_eq!(floor_at(&ml, 4414), floor_at(&mh, 4414), "Machin bracket too wide to decide");
        assert_eq!(pi_table_floor(PI_FRAC_BITS), Some(floor_at(&ml, 4414)));
        for p in [0u32, 1, 52, 200, 1000, 4097, 4406] {
            let (lo, hi) = pi_bounds(p);
            assert!(lo < ml && mh < hi, "p = {p}");
            assert_eq!(&hi - &lo, BigRat::pow2(-(p as i64 + 8)));
        }
        // beyond the table: Machin fallback
        let (lo, hi) = pi_bounds(4407);
        assert!(lo <= ml && mh <= hi);
        // the leading words are π's well-known hex expansion 3.243F6A88 85A308D3…
        assert_eq!(PI_WORDS[0], 0xC90F_DAA2_2168_C234); // = 0x3.243F6A8885A308D3 · 2^62
    }

    #[test]
    fn exp_ln_known_values() {
        let (lo, hi) = exp_bounds(&BigRat::one()).unwrap();
        let e = dec("2.71828182845904523536028747135266249775724709369995");
        assert!(lo <= e.clone() + dec("1e-45") && e <= hi.clone() + dec("1e-45"));
        assert!(&hi - &lo < dec("1e-40"));
        let (l2lo, l2hi) = ln_bounds(&BigRat::from_i64(2));
        let ln2 = dec("0.69314718055994530941723212145817656807550013436025");
        assert!(l2lo <= ln2.clone() + dec("1e-45") && ln2 <= l2hi.clone() + dec("1e-45"));
        let (nl, nh) = exp_bounds(&BigRat::from_i64(-3)).unwrap();
        let e3 = dec("0.04978706836786394297934241565006177663169959218842");
        assert!(nl <= e3.clone() + dec("1e-45") && e3 <= nh + dec("1e-45"));
        let (al, ah) = ln2_bounds(200);
        // the 50-digit literal is truncated (true ln 2 = …436025525…): compare with slack
        assert!(al <= &ln2 + &dec("1e-50") && ln2 <= &ah + &dec("1e-50") && &ah - &al < dec("1e-58"));
    }

    #[test]
    fn sin_cos_known_values() {
        let (lo, hi, _) = trig_interval(&BigRat::one(), &BigRat::one(), false);
        let s1 = dec("0.84147098480789650665250232163029899962256306079837");
        assert!(lo <= s1.clone() + dec("1e-45") && s1 <= hi.clone() + dec("1e-45"));
        // [1, 2] contains π/2: max must be 1
        let (_, hi2, _) = trig_interval(&BigRat::one(), &BigRat::from_i64(2), false);
        assert_eq!(hi2, BigRat::one());
        let (clo, chi, _) = trig_interval(&BigRat::from_i64(100), &BigRat::from_i64(100), true);
        let c100 = dec("0.862318872287684");
        assert!(clo <= c100.clone() + dec("1e-14") && c100 <= chi.clone() + dec("1e-14"));
        assert!(&chi - &clo < dec("1e-40"));
    }

    #[test]
    fn sqrt_exact_square() {
        let (lo, hi) = sqrt_bounds(&BigRat::ratio(9, 4).unwrap(), 140);
        assert_eq!(lo, BigRat::ratio(3, 2).unwrap());
        assert_eq!(hi, BigRat::ratio(3, 2).unwrap());
    }

    /// Sample points: dyadic and non-dyadic, tiny, near quadrant edges, large.
    fn points() -> Vec<BigRat> {
        let mut v = Vec::new();
        for &(p, q) in &[
            (1i64, 3i64),
            (-1, 3),
            (7, 10),
            (-7, 10),
            (355, 113),
            (-22, 7),
            (1, 1_000_000),
            (-1, 1_000_000_007),
            (157, 100),
            (-314_159, 100_000),
            (1_000_001, 1000),
            (-5_000_000, 3),
            (123_456_789, 7),
        ] {
            v.push(BigRat::ratio(p, q).unwrap());
        }
        v.push(BigRat::pow2(-200));
        v.push(BigRat::pow2(-200).negated());
        v.push(BigRat::pow2(60) + BigRat::ratio(1, 3).unwrap());
        v
    }

    fn width_ok(lo: &BigRat, hi: &BigRat, mag: &BigRat) -> bool {
        // relative 2^-120 of max(|value|, 2^-1000): far tighter than the 113-bit format
        let m = BigRat::max_of(&mag.abs(), &BigRat::pow2(-1000));
        lo <= hi && (hi - lo) <= m.mul_pow2(-120)
    }

    #[test]
    fn exp_identities_hold_on_bounds() {
        for x in points() {
            if x.abs() > BigRat::from_i64(14_000) {
                continue;
            }
            let (lo, hi) = exp_bounds(&x).unwrap();
            let (nlo, nhi) = exp_bounds(&x.negated()).unwrap();
            // exp(x)·exp(-x) = 1
            assert!(&lo * &nlo <= BigRat::one() && BigRat::one() <= &hi * &nhi, "exp(x)exp(-x), x = {x}");
            assert!(lo.signum() >= 0 && width_ok(&lo, &hi, &lo), "exp width, x = {x}");
            // ln(exp(x)) = x through monotone bounds
            if !lo.is_zero() {
                assert!(ln_bound(&lo, false) <= x && x <= ln_bound(&hi, true), "ln∘exp, x = {x}");
            }
            // exp(2x) = exp(x)²
            let (dlo, dhi) = exp_bounds(&x.mul_pow2(1)).unwrap();
            assert!(dlo <= &hi * &hi && &lo * &lo <= dhi, "exp(2x), x = {x}");
        }
    }

    #[test]
    fn ln_identities_hold_on_bounds() {
        for x in points() {
            let y = x.abs();
            if y.is_zero() {
                continue;
            }
            let (lo, hi) = ln_bounds(&y);
            assert!(width_ok(&lo, &hi, &BigRat::max_of(&lo.abs(), &hi.abs())), "ln width, y = {y}");
            // ln(y) + ln(1/y) = 0
            let (rl, rh) = ln_bounds(&y.recip().unwrap());
            assert!(&lo + &rl <= BigRat::zero() && BigRat::zero() <= &hi + &rh, "ln(y)+ln(1/y), y = {y}");
            // ln(y²) = 2 ln(y)
            let (sl, sh) = ln_bounds(&(&y * &y));
            assert!(sl <= hi.mul_pow2(1) && lo.mul_pow2(1) <= sh, "ln(y²), y = {y}");
        }
    }

    #[test]
    fn sin_cos_identities_hold_on_bounds() {
        let sq = |lo: &BigRat, hi: &BigRat| -> (BigRat, BigRat) {
            let (a, b) = (lo * lo, hi * hi);
            let top = BigRat::max_of(&a, &b);
            let bot = if lo.signum() <= 0 && hi.signum() >= 0 { BigRat::zero() } else { BigRat::min_of(&a, &b) };
            (bot, top)
        };
        for x in points() {
            let (sl, sh, w1) = trig_interval(&x, &x, false);
            let (cl, ch, w2) = trig_interval(&x, &x, true);
            assert!(!w1 && !w2);
            assert!(width_ok(&sl, &sh, &sl) || width_ok(&sl, &sh, &sh), "sin width, x = {x}");
            assert!(width_ok(&cl, &ch, &cl) || width_ok(&cl, &ch, &ch), "cos width, x = {x}");
            // sin² + cos² = 1
            let (s2l, s2h) = sq(&sl, &sh);
            let (c2l, c2h) = sq(&cl, &ch);
            assert!(&s2l + &c2l <= BigRat::one() && BigRat::one() <= &s2h + &c2h, "sin²+cos², x = {x}");
            // sin(2x) = 2 sin(x) cos(x)  (interval product)
            let (dl, dh, _) = trig_interval(&x.mul_pow2(1), &x.mul_pow2(1), false);
            let prods = [&sl * &cl, &sl * &ch, &sh * &cl, &sh * &ch];
            let pmin = prods.iter().skip(1).fold(prods[0].clone(), |m, v| BigRat::min_of(&m, v)).mul_pow2(1);
            let pmax = prods.iter().skip(1).fold(prods[0].clone(), |m, v| BigRat::max_of(&m, v)).mul_pow2(1);
            assert!(dl <= pmax && pmin <= dh, "sin(2x), x = {x}");
        }
    }

    /// Coarse cross-check against the platform libm (independent code path).
    #[cfg(feature = "std")]
    #[test]
    fn agrees_with_libm() {
        use crate::status::RoundingMode;
        for x in points() {
            let xf = x.to_f64(RoundingMode::Rne);
            let mid = |lo: &BigRat, hi: &BigRat| (lo + hi).mul_pow2(-1).to_f64(RoundingMode::Rne);
            let close = |a: f64, b: f64, what: &str| {
                assert!((a - b).abs() <= 1e-12 * b.abs().max(1e-300), "{what}({x}): {a} vs libm {b}");
            };
            if xf.abs() < 700.0 {
                let (lo, hi) = exp_bounds(&x).unwrap();
                close(mid(&lo, &hi), xf.exp(), "exp");
            }
            if xf != 0.0 {
                let (lo, hi) = ln_bounds(&x.abs());
                close(mid(&lo, &hi), xf.abs().ln(), "ln");
            }
            // libm's own reduction is only trustworthy for moderate |x|
            if xf.abs() < 1e6 && xf.abs() > 1e-300 {
                let (lo, hi, _) = trig_interval(&x, &x, false);
                let s = xf.sin();
                assert!((mid(&lo, &hi) - s).abs() <= 1e-12, "sin({x})");
                let (lo, hi, _) = trig_interval(&x, &x, true);
                assert!((mid(&lo, &hi) - xf.cos()).abs() <= 1e-12, "cos({x})");
            }
        }
    }

    /// Independent references: exact rational Taylor partial sums (no fixed
    /// point, no reduction) whose truncation error is far below `2^-250`.
    #[test]
    fn matches_exact_rational_series() {
        let tol = BigRat::pow2(-250);
        let inside = |lo: &BigRat, hi: &BigRat, r: &BigRat, what: &str| {
            assert!(&(lo - &tol) <= r && r <= &(hi + &tol), "{what}: reference outside [{lo}, {hi}]");
            assert!(hi - lo < BigRat::pow2(-150), "{what}: enclosure too wide");
        };
        // x = 1/3: Σ x^k/k!, 80 terms (tail < 10^-160)
        let x = BigRat::ratio(1, 3).unwrap();
        let (mut t, mut ex, mut sn, mut cs) = (BigRat::one(), BigRat::one(), BigRat::zero(), BigRat::one());
        for k in 1..=80i64 {
            t = (&t * &x).checked_div(&BigRat::from_i64(k)).unwrap();
            ex = &ex + &t;
            match k % 4 {
                1 => sn = &sn + &t,
                2 => cs = &cs - &t,
                3 => sn = &sn - &t,
                _ => cs = &cs + &t,
            }
        }
        let (lo, hi) = exp_bounds(&x).unwrap();
        inside(&lo, &hi, &ex, "exp(1/3)");
        let (lo, hi) = exp_bounds(&x.negated()).unwrap();
        inside(&lo, &hi, &ex.recip().unwrap(), "exp(-1/3)");
        let (lo, hi, _) = trig_interval(&x, &x, false);
        inside(&lo, &hi, &sn, "sin(1/3)");
        let (lo, hi, _) = trig_interval(&x, &x, true);
        inside(&lo, &hi, &cs, "cos(1/3)");
        // ln 3 = 2 atanh(1/2) — a different z than the kernel's (ln 2 + 2 atanh(1/5))
        let h = BigRat::ratio(1, 2).unwrap();
        let (mut pw, mut l3) = (h.clone(), BigRat::zero());
        for j in 0..200i64 {
            l3 = &l3 + &pw.checked_div(&BigRat::from_i64(2 * j + 1)).unwrap();
            pw = &pw * &h * &h;
        }
        let l3 = l3.mul_pow2(1);
        let (lo, hi) = ln_bounds(&BigRat::from_i64(3));
        inside(&lo, &hi, &l3, "ln 3");
    }

    #[test]
    fn kernel_contract_violations_stay_sound() {
        // non-dyadic or |r| >= 1 inputs to the series get the trivial enclosure
        let one = BigRat::one();
        assert_eq!(sincos_series(&BigRat::ratio(1, 3).unwrap(), 160, false), (one.negated(), one.clone()));
        assert_eq!(sincos_series(&BigRat::from_i64(2), 160, true), (one.negated(), one));
    }

    /// splitmix64 stream for the fast-path equivalence tests.
    fn mix(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform natural below `2^bits`.
    fn below_pow2(s: &mut u64, bits: u64) -> BigInt {
        let nw = bits.div_ceil(32).max(1);
        let words: Vec<u32> = (0..nw).map(|_| mix(s) as u32).collect();
        BigInt::from_words(false, words).shr_trunc(32 * nw - bits)
    }

    /// Review P5: the fixed-capacity `exp` series performs the same integer
    /// steps as the `BigInt` one, for every precision `Fx` accepts.
    #[test]
    fn exp_series_fx_matches_bigint() {
        let mut s = 7u64;
        for pb in [1u64, 2, 9, 63, 64, 65, 127, 128, 129, 176, 200, 256, 333, 400, 447, 500, 510, 511] {
            let mut ys = alloc::vec![BigInt::zero(), BigInt::one(), BigInt::pow2(pb - 1), BigInt::pow2(pb) - BigInt::one()];
            for _ in 0..10 {
                let bits = mix(&mut s) % (pb + 1);
                ys.push(below_pow2(&mut s, bits));
            }
            for y in &ys {
                for up in [false, true] {
                    assert_eq!(exp_fixed_fx(y, pb, up), Some(exp_fixed_big(y, pb, up)), "pb = {pb}, up = {up}, y = {y:?}");
                }
            }
        }
        // beyond the capacity: the BigInt loop takes over
        assert!(exp_fixed_fx(&BigInt::one(), 512, true).is_none());
    }

    /// Review P5: the same for the sin/cos series, both signs, both kernels.
    #[test]
    fn sincos_series_fx_matches_bigint() {
        let mut s = 11u64;
        for pb in [1u64, 2, 9, 63, 64, 65, 127, 128, 129, 168, 200, 255, 256, 300, 339, 340] {
            let mut rs = alloc::vec![BigInt::one(), BigInt::pow2(pb - 1), BigInt::pow2(pb) - BigInt::one()];
            for _ in 0..8 {
                let bits = mix(&mut s) % (pb + 1);
                rs.push(below_pow2(&mut s, bits));
            }
            for r in &rs {
                for rr in [r.clone(), r.negated()] {
                    let r2 = &rr * &rr;
                    for cos in [false, true] {
                        let fp = cos || !rr.is_negative();
                        assert_eq!(
                            sincos_fixed_fx(&rr, &r2, pb, cos, fp),
                            Some(sincos_fixed_big(&rr, &r2, pb, cos, fp)),
                            "pb = {pb}, cos = {cos}, rr = {rr:?}"
                        );
                    }
                }
            }
        }
        let one = BigInt::one();
        assert!(sincos_fixed_fx(&one, &one, 341, true, true).is_none());
    }

    /// Review P5: reading only the leading table words gives the value of the
    /// former full-table construction (69 shift-and-add steps, then a shift).
    #[test]
    fn pi_table_floor_matches_full_table() {
        let mut full = BigInt::zero();
        for &x in PI_WORDS.iter() {
            full = full.shl_bits(64) + BigInt::from_u64(x);
        }
        for pb in 0..=PI_FRAC_BITS {
            assert_eq!(pi_table_floor(pb), Some(full.shr_trunc(PI_FRAC_BITS - pb)), "pb = {pb}");
        }
        assert_eq!(pi_table_floor(PI_FRAC_BITS + 1), None);
    }
}
