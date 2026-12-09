//! 내부 정확 연산용 경량 BigInt / BigRat (외부 크레이트 무의존).
//!
//! Sign-magnitude integers with little-endian `u32` limbs, schoolbook
//! multiplication and Knuth algorithm D division. Everything is integer-only and
//! therefore bit-identical across CPUs. No method panics on valid use; division by
//! zero is reported through `Option`.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use crate::status::RoundingMode;

// ───────────────────────────── magnitude helpers ─────────────────────────────

fn trim(v: &mut Vec<u32>) {
    while v.last() == Some(&0) {
        v.pop();
    }
}

fn mag_cmp(a: &[u32], b: &[u32]) -> Ordering {
    if a.len() != b.len() {
        return a.len().cmp(&b.len());
    }
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    Ordering::Equal
}

fn mag_add(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut r = Vec::with_capacity(long.len() + 1);
    let mut carry = 0u64;
    for i in 0..long.len() {
        let s = long[i] as u64 + if i < short.len() { short[i] as u64 } else { 0 } + carry;
        r.push(s as u32);
        carry = s >> 32;
    }
    if carry != 0 {
        r.push(carry as u32);
    }
    r
}

/// `a - b`, requires `a >= b`.
fn mag_sub(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut r = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for i in 0..a.len() {
        let mut d = a[i] as i64 - borrow - if i < b.len() { b[i] as i64 } else { 0 };
        if d < 0 {
            d += 1i64 << 32;
            borrow = 1;
        } else {
            borrow = 0;
        }
        r.push(d as u32);
    }
    trim(&mut r);
    r
}

fn mag_mul(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut r = vec![0u32; a.len() + b.len()];
    for i in 0..a.len() {
        let ai = a[i] as u64;
        if ai == 0 {
            continue;
        }
        let mut carry = 0u64;
        for j in 0..b.len() {
            let t = ai * b[j] as u64 + r[i + j] as u64 + carry;
            r[i + j] = t as u32;
            carry = t >> 32;
        }
        let mut k = i + b.len();
        while carry != 0 {
            let t = r[k] as u64 + carry;
            r[k] = t as u32;
            carry = t >> 32;
            k += 1;
        }
    }
    trim(&mut r);
    r
}

fn mag_shl(a: &[u32], bits: u64) -> Vec<u32> {
    if a.is_empty() {
        return Vec::new();
    }
    let limbs = (bits / 32) as usize;
    let s = (bits % 32) as u32;
    let mut r = vec![0u32; limbs];
    r.reserve(a.len() + 1);
    if s == 0 {
        r.extend_from_slice(a);
    } else {
        let mut carry = 0u32;
        for &x in a {
            r.push((x << s) | carry);
            carry = x >> (32 - s);
        }
        if carry != 0 {
            r.push(carry);
        }
    }
    trim(&mut r);
    r
}

fn mag_shr(a: &[u32], bits: u64) -> Vec<u32> {
    let limbs = (bits / 32) as usize;
    if limbs >= a.len() {
        return Vec::new();
    }
    let s = (bits % 32) as u32;
    let src = &a[limbs..];
    let mut r = Vec::with_capacity(src.len());
    if s == 0 {
        r.extend_from_slice(src);
    } else {
        for i in 0..src.len() {
            let hi = if i + 1 < src.len() { src[i + 1] << (32 - s) } else { 0 };
            r.push((src[i] >> s) | hi);
        }
    }
    trim(&mut r);
    r
}

/// True iff any of the lowest `bits` bits of `a` is set.
fn mag_low_bits_nonzero(a: &[u32], bits: u64) -> bool {
    let limbs = (bits / 32) as usize;
    for i in 0..limbs.min(a.len()) {
        if a[i] != 0 {
            return true;
        }
    }
    let s = (bits % 32) as u32;
    s != 0 && limbs < a.len() && (a[limbs] & ((1u32 << s) - 1)) != 0
}

fn mag_divrem_small(a: &[u32], d: u32) -> (Vec<u32>, u32) {
    let mut q = vec![0u32; a.len()];
    let mut rem = 0u64;
    for i in (0..a.len()).rev() {
        let cur = (rem << 32) | a[i] as u64;
        q[i] = (cur / d as u64) as u32;
        rem = cur % d as u64;
    }
    trim(&mut q);
    (q, rem as u32)
}

/// Knuth algorithm D (Hacker's Delight `divmnu`). `v` non-empty, normalized.
fn mag_divrem(u: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    if mag_cmp(u, v) == Ordering::Less {
        return (Vec::new(), u.to_vec());
    }
    if v.len() == 1 {
        let (q, r) = mag_divrem_small(u, v[0]);
        return (q, if r == 0 { Vec::new() } else { vec![r] });
    }
    let n = v.len();
    let m = u.len() - n;
    let s = v[n - 1].leading_zeros();
    let mut vn = vec![0u32; n];
    let mut un = vec![0u32; u.len() + 1];
    if s == 0 {
        vn.copy_from_slice(v);
        un[..u.len()].copy_from_slice(u);
    } else {
        for i in (1..n).rev() {
            vn[i] = (v[i] << s) | (v[i - 1] >> (32 - s));
        }
        vn[0] = v[0] << s;
        un[u.len()] = u[u.len() - 1] >> (32 - s);
        for i in (1..u.len()).rev() {
            un[i] = (u[i] << s) | (u[i - 1] >> (32 - s));
        }
        un[0] = u[0] << s;
    }
    const B: u64 = 1 << 32;
    let mut q = vec![0u32; m + 1];
    for j in (0..=m).rev() {
        let num = ((un[j + n] as u64) << 32) | un[j + n - 1] as u64;
        let mut qhat = num / vn[n - 1] as u64;
        let mut rhat = num % vn[n - 1] as u64;
        while qhat >= B || qhat * vn[n - 2] as u64 > ((rhat << 32) | un[j + n - 2] as u64) {
            qhat -= 1;
            rhat += vn[n - 1] as u64;
            if rhat >= B {
                break;
            }
        }
        let mut borrow: i64 = 0;
        let mut carry: u64 = 0;
        for i in 0..n {
            let p = qhat * vn[i] as u64 + carry;
            carry = p >> 32;
            let t = un[i + j] as i64 - borrow - (p & 0xFFFF_FFFF) as i64;
            un[i + j] = t as u32;
            borrow = if t < 0 { 1 } else { 0 };
        }
        let t = un[j + n] as i64 - borrow - carry as i64;
        un[j + n] = t as u32;
        if t < 0 {
            qhat -= 1;
            let mut c = 0u64;
            for i in 0..n {
                let sum = un[i + j] as u64 + vn[i] as u64 + c;
                un[i + j] = sum as u32;
                c = sum >> 32;
            }
            un[j + n] = un[j + n].wrapping_add(c as u32);
        }
        q[j] = qhat as u32;
    }
    trim(&mut q);
    let mut r = Vec::with_capacity(n);
    if s == 0 {
        r.extend_from_slice(&un[..n]);
    } else {
        for i in 0..n {
            r.push((un[i] >> s) | (un[i + 1] << (32 - s)));
        }
    }
    trim(&mut r);
    (q, r)
}

fn mag_bits(a: &[u32]) -> u64 {
    match a.last() {
        None => 0,
        Some(&top) => (a.len() as u64 - 1) * 32 + (32 - top.leading_zeros() as u64),
    }
}

/// `floor(a / 2^shift)`, which the caller guarantees to be `< 2^64`.
fn mag_top64(a: &[u32], shift: u64) -> u64 {
    let limb = (shift / 32) as usize;
    let mut r: u128 = 0;
    for k in (0..3).rev() {
        r = (r << 32) | a.get(limb + k).copied().unwrap_or(0) as u128;
    }
    (r >> (shift % 32)) as u64
}

fn mag_mul_u128(a: &[u32], m: u128) -> Vec<u32> {
    let mut mm = [m as u32, (m >> 32) as u32, (m >> 64) as u32, (m >> 96) as u32].to_vec();
    trim(&mut mm);
    mag_mul(a, &mm)
}

/// `s_a·|a|·x + s_b·|b|·y` for a Lehmer cosequence pair (opposite signs, or
/// one of them zero); `None` if the result would be negative, which the
/// theory excludes (the caller then falls back to a plain Euclid step).
fn mag_lin(x: &[u32], a: i128, y: &[u32], b: i128) -> Option<Vec<u32>> {
    let px = mag_mul_u128(x, a.unsigned_abs());
    let py = mag_mul_u128(y, b.unsigned_abs());
    match (a < 0, b < 0) {
        (false, false) => Some(mag_add(&px, &py)),
        (false, true) if mag_cmp(&px, &py) != Ordering::Less => Some(mag_sub(&px, &py)),
        (true, false) if mag_cmp(&py, &px) != Ordering::Less => Some(mag_sub(&py, &px)),
        _ => None,
    }
}

/// Lehmer's gcd (Knuth Algorithm L, TAOCP 4.5.2) on 64-bit leading digits:
/// each outer step simulates up to ~30 Euclid steps on the leading words and
/// applies them as one 2×2 unimodular transform (`O(n)`), instead of one
/// `O(n·m)` long division per quotient (review M4(c)). Whatever the
/// cosequence does, the transform has determinant ±1, so the gcd is
/// preserved; a transform that would go negative is replaced by a plain step.
fn mag_gcd(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (mut x, mut y) = if mag_cmp(a, b) != Ordering::Less { (a.to_vec(), b.to_vec()) } else { (b.to_vec(), a.to_vec()) };
    while y.len() > 2 {
        let shift = mag_bits(&x) - 64; // x >= y >= 2^64
        let mut xh = mag_top64(&x, shift) as i128;
        let mut yh = mag_top64(&y, shift) as i128;
        let (mut aa, mut bb, mut cc, mut dd) = (1i128, 0i128, 0i128, 1i128);
        loop {
            let (d1, d2) = (yh + cc, yh + dd);
            if d1 <= 0 || d2 <= 0 || xh + aa < 0 || xh + bb < 0 {
                break;
            }
            let q = (xh + aa) / d1;
            if q != (xh + bb) / d2 {
                break;
            }
            // |cofactors| stay below 2^65 in theory; checked anyway (no panic)
            let (Some(qc), Some(qd), Some(qy)) = (q.checked_mul(cc), q.checked_mul(dd), q.checked_mul(yh)) else {
                break;
            };
            (aa, cc) = (cc, aa - qc);
            (bb, dd) = (dd, bb - qd);
            (xh, yh) = (yh, xh - qy);
        }
        let step = if bb == 0 {
            None
        } else {
            match (mag_lin(&x, aa, &y, bb), mag_lin(&x, cc, &y, dd)) {
                (Some(nx), Some(ny)) => Some((nx, ny)),
                _ => None,
            }
        };
        match step {
            Some((nx, ny)) => {
                x = nx;
                y = ny;
            }
            None => {
                let (_, r) = mag_divrem(&x, &y);
                x = core::mem::replace(&mut y, r);
            }
        }
        if mag_cmp(&x, &y) == Ordering::Less {
            core::mem::swap(&mut x, &mut y);
        }
    }
    if y.is_empty() {
        return x;
    }
    // y < 2^64: one long division, then word-size Euclid
    let (_, r) = mag_divrem(&x, &y);
    let word = |v: &[u32]| v.iter().rev().fold(0u64, |acc, &l| (acc << 32) | l as u64);
    let (mut u, mut v) = (word(&y), word(&r));
    while v != 0 {
        (u, v) = (v, u % v);
    }
    let mut out = vec![u as u32, (u >> 32) as u32];
    trim(&mut out);
    out
}

// ───────────────────────────────── BigInt ─────────────────────────────────

/// Arbitrary-precision signed integer. Zero is always `neg == false`.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct BigInt {
    neg: bool,
    mag: Vec<u32>,
}

impl BigInt {
    fn from_mag(neg: bool, mut mag: Vec<u32>) -> BigInt {
        trim(&mut mag);
        let neg = neg && !mag.is_empty();
        BigInt { neg, mag }
    }
    /// `±` the magnitude given as little-endian 32-bit words (trimmed here).
    pub(crate) fn from_words(neg: bool, mag: Vec<u32>) -> BigInt {
        BigInt::from_mag(neg, mag)
    }
    /// Magnitude as little-endian 32-bit words (trimmed: no leading zeros).
    pub(crate) fn mag_words(&self) -> &[u32] {
        &self.mag
    }
    pub fn zero() -> BigInt {
        BigInt::default()
    }
    pub fn one() -> BigInt {
        BigInt::from_u64(1)
    }
    pub fn from_u64(v: u64) -> BigInt {
        BigInt::from_mag(false, vec![v as u32, (v >> 32) as u32])
    }
    pub fn from_i64(v: i64) -> BigInt {
        let mut r = BigInt::from_u64(v.unsigned_abs());
        r.neg = v < 0;
        r
    }
    pub fn from_u128(v: u128) -> BigInt {
        BigInt::from_mag(
            false,
            vec![v as u32, (v >> 32) as u32, (v >> 64) as u32, (v >> 96) as u32],
        )
    }
    pub fn from_i128(v: i128) -> BigInt {
        let mut r = BigInt::from_u128(v.unsigned_abs());
        r.neg = v < 0 && !r.mag.is_empty();
        r
    }
    /// `2^k`
    pub fn pow2(k: u64) -> BigInt {
        BigInt::from_mag(false, mag_shl(&[1], k))
    }

    pub fn is_zero(&self) -> bool {
        self.mag.is_empty()
    }
    pub fn is_negative(&self) -> bool {
        self.neg
    }
    pub fn is_positive(&self) -> bool {
        !self.neg && !self.mag.is_empty()
    }
    pub fn signum(&self) -> i32 {
        if self.mag.is_empty() {
            0
        } else if self.neg {
            -1
        } else {
            1
        }
    }
    pub fn abs(&self) -> BigInt {
        BigInt { neg: false, mag: self.mag.clone() }
    }
    pub fn negated(&self) -> BigInt {
        BigInt::from_mag(!self.neg, self.mag.clone())
    }
    pub fn is_odd(&self) -> bool {
        self.mag.first().map(|x| x & 1 == 1).unwrap_or(false)
    }
    /// Bit length of |self| (0 for zero).
    pub fn bit_length(&self) -> u64 {
        match self.mag.last() {
            None => 0,
            Some(&top) => (self.mag.len() as u64 - 1) * 32 + (32 - top.leading_zeros() as u64),
        }
    }
    /// Number of trailing zero bits of |self| (0 for zero).
    pub fn trailing_zeros(&self) -> u64 {
        for (i, &x) in self.mag.iter().enumerate() {
            if x != 0 {
                return i as u64 * 32 + x.trailing_zeros() as u64;
            }
        }
        0
    }
    /// Lowest 64 bits of |self|.
    pub fn low_u64(&self) -> u64 {
        let lo = *self.mag.first().unwrap_or(&0) as u64;
        let hi = *self.mag.get(1).unwrap_or(&0) as u64;
        lo | (hi << 32)
    }
    pub fn to_u128(&self) -> Option<u128> {
        if self.neg || self.mag.len() > 4 {
            return None;
        }
        let mut v = 0u128;
        for (i, &x) in self.mag.iter().enumerate() {
            v |= (x as u128) << (32 * i);
        }
        Some(v)
    }
    pub fn to_u64(&self) -> Option<u64> {
        if self.neg || self.mag.len() > 2 {
            return None;
        }
        Some(self.low_u64())
    }
    pub fn to_i128(&self) -> Option<i128> {
        let m = BigInt { neg: false, mag: self.mag.clone() }.to_u128()?;
        if self.neg {
            if m <= (1u128 << 127) {
                Some((m as i128).wrapping_neg())
            } else {
                None
            }
        } else if m < (1u128 << 127) {
            Some(m as i128)
        } else {
            None
        }
    }
    pub fn to_i64(&self) -> Option<i64> {
        let v = self.to_i128()?;
        if v >= i64::MIN as i128 && v <= i64::MAX as i128 {
            Some(v as i64)
        } else {
            None
        }
    }

    fn add_impl(&self, o: &BigInt) -> BigInt {
        if self.neg == o.neg {
            return BigInt::from_mag(self.neg, mag_add(&self.mag, &o.mag));
        }
        match mag_cmp(&self.mag, &o.mag) {
            Ordering::Equal => BigInt::zero(),
            Ordering::Greater => BigInt::from_mag(self.neg, mag_sub(&self.mag, &o.mag)),
            Ordering::Less => BigInt::from_mag(o.neg, mag_sub(&o.mag, &self.mag)),
        }
    }
    fn sub_impl(&self, o: &BigInt) -> BigInt {
        self.add_impl(&o.negated())
    }
    fn mul_impl(&self, o: &BigInt) -> BigInt {
        BigInt::from_mag(self.neg != o.neg, mag_mul(&self.mag, &o.mag))
    }

    /// Truncating division `(q, r)` with `self = q*o + r`, `sign(r) = sign(self)`.
    pub fn div_rem_trunc(&self, o: &BigInt) -> Option<(BigInt, BigInt)> {
        if o.is_zero() {
            return None;
        }
        let (q, r) = mag_divrem(&self.mag, &o.mag);
        Some((BigInt::from_mag(self.neg != o.neg, q), BigInt::from_mag(self.neg, r)))
    }
    /// `floor(self / o)`; `None` if `o == 0`.
    pub fn div_floor(&self, o: &BigInt) -> Option<BigInt> {
        let (q, r) = self.div_rem_trunc(o)?;
        if !r.is_zero() && (r.neg != o.neg) {
            Some(q.sub_impl(&BigInt::one()))
        } else {
            Some(q)
        }
    }
    /// `ceil(self / o)`; `None` if `o == 0`.
    pub fn div_ceil(&self, o: &BigInt) -> Option<BigInt> {
        let (q, r) = self.div_rem_trunc(o)?;
        if !r.is_zero() && (r.neg == o.neg) {
            Some(q.add_impl(&BigInt::one()))
        } else {
            Some(q)
        }
    }
    /// Exact division when `o | self` (otherwise truncates).
    pub fn div_exact(&self, o: &BigInt) -> Option<BigInt> {
        self.div_rem_trunc(o).map(|(q, _)| q)
    }

    /// `self * 2^bits` (sign preserved).
    pub fn shl_bits(&self, bits: u64) -> BigInt {
        BigInt::from_mag(self.neg, mag_shl(&self.mag, bits))
    }
    /// `trunc(self / 2^bits)` (magnitude shift).
    pub fn shr_trunc(&self, bits: u64) -> BigInt {
        BigInt::from_mag(self.neg, mag_shr(&self.mag, bits))
    }
    /// `floor(self / 2^bits)`.
    pub fn shr_floor(&self, bits: u64) -> BigInt {
        let q = self.shr_trunc(bits);
        if self.neg && mag_low_bits_nonzero(&self.mag, bits) {
            q.sub_impl(&BigInt::one())
        } else {
            q
        }
    }
    /// `ceil(self / 2^bits)`.
    pub fn shr_ceil(&self, bits: u64) -> BigInt {
        let q = self.shr_trunc(bits);
        if !self.neg && mag_low_bits_nonzero(&self.mag, bits) {
            q.add_impl(&BigInt::one())
        } else {
            q
        }
    }
    /// True iff any of the low `bits` bits of |self| is set.
    pub fn low_bits_nonzero(&self, bits: u64) -> bool {
        mag_low_bits_nonzero(&self.mag, bits)
    }

    pub fn pow(&self, mut e: u32) -> BigInt {
        let mut base = self.clone();
        let mut acc = BigInt::one();
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul_impl(&base);
            }
            e >>= 1;
            if e > 0 {
                base = base.mul_impl(&base);
            }
        }
        acc
    }

    /// Non-negative greatest common divisor (Lehmer, review M4(c)).
    ///
    /// Fast paths: if either operand is a power of two, `gcd(2^k, x) =
    /// 2^min(k, v2(x))` — the common case for dyadic rationals, whose
    /// denominators are powers of two. Common factors of two are split off
    /// first (`gcd = 2^min(v2) · gcd(odd parts)`).
    pub fn gcd(a: &BigInt, b: &BigInt) -> BigInt {
        if a.is_zero() {
            return b.abs();
        }
        if b.is_zero() {
            return a.abs();
        }
        let (za, zb) = (a.trailing_zeros(), b.trailing_zeros());
        if a.bit_length() == za + 1 || b.bit_length() == zb + 1 {
            return BigInt::pow2(za.min(zb));
        }
        let g = mag_gcd(&mag_shr(&a.mag, za), &mag_shr(&b.mag, zb));
        BigInt::from_mag(false, mag_shl(&g, za.min(zb)))
    }

    /// Reference Euclid gcd (tests only: cross-check of the Lehmer path).
    #[cfg(test)]
    pub(crate) fn gcd_euclid(a: &BigInt, b: &BigInt) -> BigInt {
        let mut x = a.mag.clone();
        let mut y = b.mag.clone();
        while !y.is_empty() {
            let (_, r) = mag_divrem(&x, &y);
            x = y;
            y = r;
        }
        BigInt::from_mag(false, x)
    }

    /// `|self| mod d`.
    pub fn rem_u32(&self, d: u32) -> u32 {
        if d == 0 {
            return 0;
        }
        mag_divrem_small(&self.mag, d).1
    }

    /// Remove every factor `p` from `self`: returns `(self / p^k, k)`.
    pub fn remove_factor(&self, p: u32) -> (BigInt, u64) {
        self.remove_factor_upto(p, u64::MAX)
    }

    /// Remove at most `max` factors `p`: returns `(self / p^k, k)` with
    /// `k = min(max, v_p(self))`.
    pub fn remove_factor_upto(&self, p: u32, max: u64) -> (BigInt, u64) {
        if self.is_zero() || p < 2 || max == 0 {
            return (self.clone(), 0);
        }
        if p == 2 {
            let tz = self.trailing_zeros().min(max);
            return (self.shr_trunc(tz), tz);
        }
        let mut pk: u64 = p as u64;
        let mut k: u64 = 1;
        while pk * p as u64 <= u32::MAX as u64 {
            pk *= p as u64;
            k += 1;
        }
        let mut cur = self.mag.clone();
        let mut count = 0u64;
        while max - count >= k {
            let (q, r) = mag_divrem_small(&cur, pk as u32);
            if r != 0 {
                break;
            }
            cur = q;
            count += k;
        }
        while count < max {
            let (q, r) = mag_divrem_small(&cur, p);
            if r != 0 {
                break;
            }
            cur = q;
            count += 1;
        }
        (BigInt::from_mag(self.neg, cur), count)
    }

    /// `floor(sqrt(self))` for `self >= 0` (returns 0 for negative input).
    pub fn isqrt(&self) -> BigInt {
        if self.neg || self.is_zero() {
            return BigInt::zero();
        }
        let bl = self.bit_length();
        let mut x = BigInt::pow2(bl.div_ceil(2));
        loop {
            let q = self.div_exact(&x).unwrap_or_default();
            let y = x.add_impl(&q).shr_trunc(1);
            if y >= x {
                return x;
            }
            x = y;
        }
    }

    pub fn to_decimal_string(&self) -> String {
        if self.is_zero() {
            return String::from("0");
        }
        let mut parts: Vec<u32> = Vec::new();
        let mut cur = self.mag.clone();
        while !cur.is_empty() {
            let (q, r) = mag_divrem_small(&cur, 1_000_000_000);
            parts.push(r);
            cur = q;
        }
        let mut s = String::new();
        if self.neg {
            s.push('-');
        }
        let last = parts.len() - 1;
        s.push_str(&alloc::format!("{}", parts[last]));
        for i in (0..last).rev() {
            s.push_str(&alloc::format!("{:09}", parts[i]));
        }
        s
    }
}

impl Ord for BigInt {
    fn cmp(&self, o: &BigInt) -> Ordering {
        match (self.neg, o.neg) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => mag_cmp(&self.mag, &o.mag),
            (true, true) => mag_cmp(&o.mag, &self.mag),
        }
    }
}
impl PartialOrd for BigInt {
    fn partial_cmp(&self, o: &BigInt) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_decimal_string())
    }
}
impl fmt::Debug for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BigInt({})", self.to_decimal_string())
    }
}

macro_rules! forward_binop {
    ($T:ty, $Tr:ident, $m:ident, $f:ident) => {
        impl<'a, 'b> core::ops::$Tr<&'b $T> for &'a $T {
            type Output = $T;
            fn $m(self, o: &'b $T) -> $T {
                self.$f(o)
            }
        }
        impl core::ops::$Tr<$T> for $T {
            type Output = $T;
            fn $m(self, o: $T) -> $T {
                (&self).$f(&o)
            }
        }
        impl<'b> core::ops::$Tr<&'b $T> for $T {
            type Output = $T;
            fn $m(self, o: &'b $T) -> $T {
                (&self).$f(o)
            }
        }
        impl<'a> core::ops::$Tr<$T> for &'a $T {
            type Output = $T;
            fn $m(self, o: $T) -> $T {
                self.$f(&o)
            }
        }
    };
}
forward_binop!(BigInt, Add, add, add_impl);
forward_binop!(BigInt, Sub, sub, sub_impl);
forward_binop!(BigInt, Mul, mul, mul_impl);
impl core::ops::Neg for BigInt {
    type Output = BigInt;
    fn neg(self) -> BigInt {
        self.negated()
    }
}
impl core::ops::Neg for &BigInt {
    type Output = BigInt;
    fn neg(self) -> BigInt {
        self.negated()
    }
}

// ─────────────────────────── binary64 rounding core ───────────────────────────

/// Round `(-1)^neg * (n + eps) * 2^q` to binary64 under `mode`, where `eps in [0,1)`
/// and `eps > 0` iff `sticky`. When `sticky` is set, `n` must carry at least two
/// bits below the target quantum (callers pass >= 60-bit `n`). Zero results are `+0.0`.
pub fn round_scaled_to_f64(neg: bool, n: u64, q: i64, sticky: bool, mode: RoundingMode) -> f64 {
    if n == 0 {
        if !sticky {
            return 0.0;
        }
        // strictly between 0 and 2^q, q far below any quantum: treat as tiny
        let up = matches!((mode, neg), (RoundingMode::Ru, false) | (RoundingMode::Rd, true));
        return if up { signed(neg, f64::from_bits(1)) } else { 0.0 };
    }
    let bl = 64 - n.leading_zeros() as i64;
    let e = bl - 1 + q; // floor(log2 |v|)
    let qq = core::cmp::max(e - 52, -1074);
    let (mut big_n, half_cmp, inexact) = if qq <= q {
        // exact: shift left (no bits below quantum)
        let sh = (q - qq) as u32;
        ((n as u128) << sh, Ordering::Less, sticky)
    } else {
        let s = (qq - q) as u32;
        if s >= 128 {
            (0u128, Ordering::Less, true)
        } else {
            // 0 < s < 128 here (review L9: the inner `s >= 128` re-check was dead)
            let nn = n as u128;
            let kept = nn >> s;
            let rem = nn & ((1u128 << s) - 1);
            let half = 1u128 << (s - 1);
            let c = match rem.cmp(&half) {
                Ordering::Equal if sticky => Ordering::Greater,
                o => o,
            };
            (kept, c, rem != 0 || sticky)
        }
    };
    let away = match mode {
        RoundingMode::Rne => {
            half_cmp == Ordering::Greater || (half_cmp == Ordering::Equal && big_n & 1 == 1)
        }
        RoundingMode::Ru => inexact && !neg,
        RoundingMode::Rd => inexact && neg,
        RoundingMode::Rz => false,
    };
    if away {
        big_n += 1;
    }
    let mut qe = qq;
    if big_n == (1u128 << 53) {
        big_n = 1u128 << 52;
        qe += 1;
    }
    if big_n == 0 {
        return 0.0;
    }
    let biased = qe + 1075;
    if big_n >= (1u128 << 52) && biased >= 2047 {
        return overflow_result(neg, mode);
    }
    let bits = if big_n >= (1u128 << 52) {
        ((biased as u64) << 52) | ((big_n as u64) - (1u64 << 52))
    } else {
        big_n as u64 // subnormal, qe == -1074
    };
    signed(neg, f64::from_bits(bits))
}

fn signed(neg: bool, x: f64) -> f64 {
    if neg {
        -x
    } else {
        x
    }
}

fn overflow_result(neg: bool, mode: RoundingMode) -> f64 {
    let inf = signed(neg, f64::INFINITY);
    let max = signed(neg, f64::MAX);
    match mode {
        RoundingMode::Rne => inf,
        RoundingMode::Rz => max,
        RoundingMode::Ru => {
            if neg {
                max
            } else {
                inf
            }
        }
        RoundingMode::Rd => {
            if neg {
                inf
            } else {
                max
            }
        }
    }
}

/// Exact decomposition of a finite binary64 (spec §3.5):
/// `E = 0 -> (M = frac, q = -1074)`, `1 <= E <= 2046 -> (M = 2^52 + frac, q = E - 1075)`.
/// Returns `(negative, M, q)`; `None` for NaN/Inf.
#[inline]
pub fn decompose_f64(x: f64) -> Option<(bool, u64, i32)> {
    // opaque: callers' `m == 0` tests must not become `x == 0.0` (DAZ-unsafe)
    let bits = crate::fpu_guard::opaque_bits(x);
    let neg = bits >> 63 == 1;
    let e = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    match e {
        0x7FF => None,
        0 => Some((neg, frac, -1074)),
        _ => Some((neg, (1u64 << 52) | frac, e - 1075)),
    }
}

// ───────────────────────────────── BigRat ─────────────────────────────────

/// Exact rational `num / den`, always reduced with `den > 0`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct BigRat {
    num: BigInt,
    den: BigInt,
}

impl Default for BigRat {
    fn default() -> Self {
        BigRat::zero()
    }
}

impl BigRat {
    /// `num / den`, reduced. `None` if `den == 0`.
    pub fn new(num: BigInt, den: BigInt) -> Option<BigRat> {
        if den.is_zero() {
            return None;
        }
        let (num, den) = if den.is_negative() { (num.negated(), den.negated()) } else { (num, den) };
        Some(BigRat::reduce(num, den))
    }
    fn reduce(num: BigInt, den: BigInt) -> BigRat {
        if num.is_zero() {
            return BigRat::zero();
        }
        if den == BigInt::one() {
            return BigRat { num, den };
        }
        // fast path for power-of-two factors
        let tz = core::cmp::min(num.trailing_zeros(), den.trailing_zeros());
        let (num, den) = if tz > 0 { (num.shr_trunc(tz), den.shr_trunc(tz)) } else { (num, den) };
        let g = BigInt::gcd(&num, &den);
        if g == BigInt::one() {
            BigRat { num, den }
        } else {
            BigRat {
                num: num.div_exact(&g).unwrap_or_default(),
                den: den.div_exact(&g).unwrap_or_else(BigInt::one),
            }
        }
    }
    pub fn zero() -> BigRat {
        BigRat { num: BigInt::zero(), den: BigInt::one() }
    }
    pub fn one() -> BigRat {
        BigRat::from_int(BigInt::one())
    }
    pub fn from_int(n: BigInt) -> BigRat {
        BigRat { num: n, den: BigInt::one() }
    }
    pub fn from_i64(v: i64) -> BigRat {
        BigRat::from_int(BigInt::from_i64(v))
    }
    /// `p / q`; `None` if `q == 0`.
    pub fn ratio(p: i64, q: i64) -> Option<BigRat> {
        BigRat::new(BigInt::from_i64(p), BigInt::from_i64(q))
    }
    /// `2^e`
    pub fn pow2(e: i64) -> BigRat {
        if e >= 0 {
            BigRat::from_int(BigInt::pow2(e as u64))
        } else {
            BigRat { num: BigInt::one(), den: BigInt::pow2(e.unsigned_abs()) }
        }
    }
    /// `2^a 3^b 5^d` exactly.
    pub fn pow235(a: i64, b: i64, d: i64) -> BigRat {
        let mut num = BigInt::one();
        let mut den = BigInt::one();
        let three = BigInt::from_u64(3);
        let five = BigInt::from_u64(5);
        if b >= 0 {
            num = num * three.pow(b as u32);
        } else {
            den = den * three.pow(b.unsigned_abs() as u32);
        }
        if d >= 0 {
            num = num * five.pow(d as u32);
        } else {
            den = den * five.pow(d.unsigned_abs() as u32);
        }
        if a >= 0 {
            num = num.shl_bits(a as u64);
        } else {
            den = den.shl_bits(a.unsigned_abs());
        }
        BigRat { num, den } // coprime by construction
    }
    /// `±n · 2^a 3^b 5^d` for `n > 0` coprime to 30 (a canonical Cold centre).
    /// Already reduced: `pow235` splits each prime to one side and `n` shares
    /// none of them, so no gcd is needed (the generic product needs two).
    pub(crate) fn scaled235(neg: bool, n: u128, a: i64, b: i64, d: i64) -> BigRat {
        let p = BigRat::pow235(a, b, d);
        let num = &BigInt::from_u128(n) * &p.num;
        BigRat { num: if neg { num.negated() } else { num }, den: p.den }
    }
    pub fn numer(&self) -> &BigInt {
        &self.num
    }
    pub fn denom(&self) -> &BigInt {
        &self.den
    }
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }
    pub fn is_negative(&self) -> bool {
        self.num.is_negative()
    }
    pub fn signum(&self) -> i32 {
        self.num.signum()
    }
    pub fn is_integer(&self) -> bool {
        self.den == BigInt::one()
    }
    pub fn abs(&self) -> BigRat {
        BigRat { num: self.num.abs(), den: self.den.clone() }
    }
    pub fn negated(&self) -> BigRat {
        BigRat { num: self.num.negated(), den: self.den.clone() }
    }

    fn add_impl(&self, o: &BigRat) -> BigRat {
        if self.is_zero() {
            return o.clone();
        }
        if o.is_zero() {
            return self.clone();
        }
        if self.den == o.den {
            return BigRat::reduce(&self.num + &o.num, self.den.clone());
        }
        let num = &self.num * &o.den + &o.num * &self.den;
        BigRat::reduce(num, &self.den * &o.den)
    }
    fn sub_impl(&self, o: &BigRat) -> BigRat {
        self.add_impl(&o.negated())
    }
    fn mul_impl(&self, o: &BigRat) -> BigRat {
        if self.is_zero() || o.is_zero() {
            return BigRat::zero();
        }
        let g1 = BigInt::gcd(&self.num, &o.den);
        let g2 = BigInt::gcd(&o.num, &self.den);
        let n1 = self.num.div_exact(&g1).unwrap_or_default();
        let d2 = o.den.div_exact(&g1).unwrap_or_default();
        let n2 = o.num.div_exact(&g2).unwrap_or_default();
        let d1 = self.den.div_exact(&g2).unwrap_or_default();
        BigRat { num: n1 * n2, den: d1 * d2 }
    }
    /// `self / o`; `None` if `o == 0`.
    pub fn checked_div(&self, o: &BigRat) -> Option<BigRat> {
        Some(self.mul_impl(&o.recip()?))
    }
    pub fn recip(&self) -> Option<BigRat> {
        if self.is_zero() {
            return None;
        }
        BigRat::new(self.den.clone(), self.num.clone())
    }
    /// `self * 2^e` exactly (cheap: only power-of-two bookkeeping).
    pub fn mul_pow2(&self, e: i64) -> BigRat {
        if self.is_zero() || e == 0 {
            return self.clone();
        }
        if e > 0 {
            let tz = core::cmp::min(self.den.trailing_zeros(), e as u64);
            BigRat {
                num: self.num.shl_bits(e as u64 - tz),
                den: self.den.shr_trunc(tz),
            }
        } else {
            let k = e.unsigned_abs();
            let tz = core::cmp::min(self.num.trailing_zeros(), k);
            BigRat {
                num: self.num.shr_trunc(tz),
                den: self.den.shl_bits(k - tz),
            }
        }
    }
    pub fn floor(&self) -> BigInt {
        self.num.div_floor(&self.den).unwrap_or_default()
    }
    pub fn ceil(&self) -> BigInt {
        self.num.div_ceil(&self.den).unwrap_or_default()
    }
    /// Round to nearest integer, ties to even.
    pub fn round_half_even(&self) -> BigInt {
        let f = self.floor();
        let frac = self.sub_impl(&BigRat::from_int(f.clone()));
        let twice = frac.mul_pow2(1);
        match twice.cmp(&BigRat::one()) {
            Ordering::Less => f,
            Ordering::Greater => f + BigInt::one(),
            Ordering::Equal => {
                if f.is_odd() {
                    f + BigInt::one()
                } else {
                    f
                }
            }
        }
    }
    /// `floor(log2 |self|)`; `None` for zero.
    pub fn floor_log2_abs(&self) -> Option<i64> {
        if self.is_zero() {
            return None;
        }
        let e = self.num.bit_length() as i64 - self.den.bit_length() as i64;
        // compare |num| with den * 2^e
        let n = self.num.abs();
        let ok = if e >= 0 { n >= self.den.shl_bits(e as u64) } else { n.shl_bits(e.unsigned_abs()) >= self.den };
        Some(if ok { e } else { e - 1 })
    }
    /// p-adic valuation for `p in {2,3,5}` (or any prime); `None` for zero.
    pub fn valuation(&self, p: u32) -> Option<i64> {
        if self.is_zero() {
            return None;
        }
        let (_, vn) = self.num.remove_factor(p);
        let (_, vd) = self.den.remove_factor(p);
        Some(vn as i64 - vd as i64)
    }
    pub fn min_of(a: &BigRat, b: &BigRat) -> BigRat {
        if a <= b {
            a.clone()
        } else {
            b.clone()
        }
    }
    pub fn max_of(a: &BigRat, b: &BigRat) -> BigRat {
        if a >= b {
            a.clone()
        } else {
            b.clone()
        }
    }

    /// Exact value of a finite binary64; `None` for NaN/Inf. `-0.0 -> 0`.
    pub fn from_f64(x: f64) -> Option<BigRat> {
        let (neg, m, q) = decompose_f64(x)?;
        let mut n = BigInt::from_u64(m);
        if neg {
            n = n.negated();
        }
        Some(BigRat::from_int(n).mul_pow2(q as i64))
    }

    /// Correctly rounded conversion to binary64 under `mode` (software, FPU-independent).
    pub fn to_f64(&self, mode: RoundingMode) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let neg = self.is_negative();
        let e = self.floor_log2_abs().unwrap_or(0);
        if e > 1100 {
            return overflow_result(neg, mode);
        }
        if e < -1200 {
            return round_scaled_to_f64(neg, 0, -1200, true, mode);
        }
        let k = 62 - e; // N = floor(|x| 2^k) has 63 bits
        let a = self.num.abs();
        let (q, r) = if k >= 0 {
            a.shl_bits(k as u64).div_rem_trunc(&self.den).unwrap_or_default()
        } else {
            a.div_rem_trunc(&self.den.shl_bits(k.unsigned_abs())).unwrap_or_default()
        };
        round_scaled_to_f64(neg, q.low_u64(), -k, !r.is_zero(), mode)
    }

    /// Parse a decimal literal: `[+-]digits[.digits][(e|E)[+-]digits]`.
    /// Exponent magnitude is limited to 100 000 (else `None`).
    ///
    /// The value `n / 10^k` is reduced by stripping only the factors 2 and 5
    /// from `n` (at most `k` each) instead of a general gcd with `10^k`
    /// (review M4(a)): the result is coprime by construction.
    pub fn from_decimal_str(s: &str) -> Option<BigRat> {
        parse_decimal_parts(s)?.to_rat()
    }
}

/// A syntactically valid decimal literal `±digits · 10^exp10`, before the
/// (possibly huge) power of ten is formed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecimalParts {
    pub negative: bool,
    /// `|digits|` (all mantissa digits, the decimal point removed)
    pub digits: BigInt,
    /// `|exp10| <= 100 000`
    pub exp10: i64,
}

impl DecimalParts {
    /// Exact reduced value.
    pub fn to_rat(&self) -> Option<BigRat> {
        if self.digits.is_zero() {
            return Some(BigRat::zero());
        }
        let sign = |n: BigInt| if self.negative { n.negated() } else { n };
        let k = self.exp10.unsigned_abs();
        if self.exp10 >= 0 {
            let p = BigInt::from_u64(10).pow(u32::try_from(k).ok()?);
            return Some(BigRat::from_int(sign(&self.digits * &p)));
        }
        let (n2, v2) = self.digits.remove_factor_upto(2, k);
        let (n5, v5) = n2.remove_factor_upto(5, k);
        // v2 < k ⇒ n5 is odd; v5 < k ⇒ 5 ∤ n5: num/den is already reduced
        let den = BigInt::from_u64(5).pow(u32::try_from(k - v5).ok()?).shl_bits(k - v2);
        Some(BigRat { num: sign(n5), den })
    }

    /// Bounds `lo <= log2|value| < hi` scaled by `10^9` (integer only, no
    /// power of ten formed). `None` for zero. Uses
    /// `3.321928094 < log2 10 < 3.321928095`.
    pub fn log2_bounds_e9(&self) -> Option<(i64, i64)> {
        if self.digits.is_zero() {
            return None;
        }
        const L10_LO: i64 = 3_321_928_094;
        const L10_HI: i64 = 3_321_928_095;
        let bl = self.digits.bit_length() as i64; // 2^(bl-1) <= digits < 2^bl
        let e = self.exp10;
        let (lo_f, hi_f) = if e >= 0 { (L10_LO, L10_HI) } else { (L10_HI, L10_LO) };
        Some(((bl - 1) * 1_000_000_000 + e * lo_f, bl * 1_000_000_000 + e * hi_f))
    }
}

/// Syntax check and split of a decimal literal (see [`BigRat::from_decimal_str`]).
pub fn parse_decimal_parts(s: &str) -> Option<DecimalParts> {
    let s = s.trim();
    let (neg, body) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let (mant, exp) = match body.find(['e', 'E']) {
        Some(i) => (&body[..i], Some(&body[i + 1..])),
        None => (body, None),
    };
    let (ip, fp) = match mant.find('.') {
        Some(i) => (&mant[..i], &mant[i + 1..]),
        None => (mant, ""),
    };
    if ip.is_empty() && fp.is_empty() {
        return None;
    }
    let mut n = BigInt::zero();
    let ten = BigInt::from_u64(10);
    for c in ip.bytes().chain(fp.bytes()) {
        if !c.is_ascii_digit() {
            return None;
        }
        n = n * &ten + BigInt::from_u64((c - b'0') as u64);
    }
    let mut x: i64 = 0;
    if let Some(es) = exp {
        let (eneg, ed) = match es.as_bytes().first()? {
            b'-' => (true, &es[1..]),
            b'+' => (false, &es[1..]),
            _ => (false, es),
        };
        if ed.is_empty() || ed.len() > 6 {
            return None;
        }
        for c in ed.bytes() {
            if !c.is_ascii_digit() {
                return None;
            }
            x = x * 10 + (c - b'0') as i64;
        }
        if eneg {
            x = -x;
        }
    }
    let e10 = x - fp.len() as i64;
    if e10.abs() > 100_000 {
        return None;
    }
    Some(DecimalParts { negative: neg, digits: n, exp10: e10 })
}

impl Ord for BigRat {
    fn cmp(&self, o: &BigRat) -> Ordering {
        if self.den == o.den {
            return self.num.cmp(&o.num);
        }
        let (sa, sb) = (self.signum(), o.signum());
        if sa != sb {
            return sa.cmp(&sb);
        }
        (&self.num * &o.den).cmp(&(&o.num * &self.den))
    }
}
impl PartialOrd for BigRat {
    fn partial_cmp(&self, o: &BigRat) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl fmt::Display for BigRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_integer() {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}
impl fmt::Debug for BigRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BigRat({})", self)
    }
}
forward_binop!(BigRat, Add, add, add_impl);
forward_binop!(BigRat, Sub, sub, sub_impl);
forward_binop!(BigRat, Mul, mul, mul_impl);
impl core::ops::Neg for BigRat {
    type Output = BigRat;
    fn neg(self) -> BigRat {
        self.negated()
    }
}
impl core::ops::Neg for &BigRat {
    type Output = BigRat;
    fn neg(self) -> BigRat {
        self.negated()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn division_roundtrip() {
        let a = BigInt::from_u64(3).pow(300) + BigInt::from_u64(12345);
        let b = BigInt::from_u64(7).pow(77) - BigInt::from_u64(1);
        let (q, r) = a.div_rem_trunc(&b).unwrap();
        assert_eq!(&q * &b + &r, a);
        assert!(r < b && !r.is_negative());
        let n = BigInt::from_i64(-7);
        assert_eq!(n.div_floor(&BigInt::from_i64(2)).unwrap(), BigInt::from_i64(-4));
        assert_eq!(n.div_ceil(&BigInt::from_i64(2)).unwrap(), BigInt::from_i64(-3));
        assert_eq!(n.shr_floor(1), BigInt::from_i64(-4));
    }

    #[test]
    fn rat_basics() {
        let a = BigRat::from_decimal_str("0.1").unwrap();
        assert_eq!(a, BigRat::ratio(1, 10).unwrap());
        assert_eq!(BigRat::from_decimal_str("-1.25e-3").unwrap(), BigRat::ratio(-1, 800).unwrap());
        assert_eq!(a.to_f64(RoundingMode::Rne), 0.1);
        assert!(a.to_f64(RoundingMode::Rd) < a.to_f64(RoundingMode::Ru));
        assert_eq!(BigRat::from_f64(0.1).unwrap().to_f64(RoundingMode::Rne), 0.1);
        let tiny = BigRat::pow2(-1074);
        assert_eq!(tiny.to_f64(RoundingMode::Rne), f64::from_bits(1));
        assert_eq!(BigRat::pow2(-1076).to_f64(RoundingMode::Ru), f64::from_bits(1));
        assert_eq!(BigRat::pow2(-1076).to_f64(RoundingMode::Rne), 0.0);
        assert_eq!(BigRat::pow2(1024).to_f64(RoundingMode::Rne), f64::INFINITY);
        assert_eq!(BigRat::pow2(1024).to_f64(RoundingMode::Rz), f64::MAX);
        assert_eq!(BigRat::ratio(1, 3).unwrap().floor_log2_abs(), Some(-2));
        assert_eq!(BigInt::from_u64(1 << 40).isqrt(), BigInt::from_u64(1 << 20));
    }

    /// Lehmer gcd against the reference Euclid on structured and
    /// pseudo-random operands (shared factors, Fibonacci worst cases,
    /// powers, very unequal sizes).
    #[test]
    fn lehmer_gcd_matches_euclid() {
        let mut seed = 0xDEAD_BEEF_CAFE_F00Du64;
        let mut rnd = |bits: u64| {
            let mut x = BigInt::zero();
            for _ in 0..bits.div_ceil(64) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                x = x.shl_bits(64) + BigInt::from_u64(seed);
            }
            x.shr_trunc(x.bit_length().saturating_sub(bits))
        };
        let mut pairs = Vec::new();
        for (ba, bb, bg) in [(200, 150, 64), (4000, 3900, 700), (130, 129, 1), (2000, 70, 30), (64, 64, 10), (5000, 5000, 2500)] {
            let g = rnd(bg) + BigInt::one();
            pairs.push((rnd(ba) * &g, rnd(bb) * &g));
        }
        // consecutive Fibonacci numbers: the worst case for Euclid (all quotients 1)
        let (mut f0, mut f1) = (BigInt::one(), BigInt::one());
        for _ in 0..3000 {
            let f2 = &f0 + &f1;
            f0 = core::mem::replace(&mut f1, f2);
        }
        pairs.push((f1.clone(), f0.clone()));
        pairs.push((BigInt::from_u64(3).pow(5000) * BigInt::from_u64(7), BigInt::from_u64(3).pow(3000) * BigInt::from_u64(5).pow(900)));
        pairs.push((BigInt::from_u64(10).pow(2000), BigInt::from_u64(6).pow(1500)));
        for (a, b) in &pairs {
            let g = BigInt::gcd(a, b);
            assert_eq!(g, BigInt::gcd_euclid(a, b), "gcd mismatch for {} / {} bits", a.bit_length(), b.bit_length());
            assert_eq!(g, BigInt::gcd(b, a));
            assert_eq!(BigInt::gcd(&a.negated(), b), g);
        }
        assert_eq!(BigInt::gcd(&f1, &f0), BigInt::one());
    }

    /// M4(a): the 2/5-stripping decimal parser agrees with the generic gcd path.
    #[test]
    fn decimal_parse_matches_gcd_reduction() {
        for s in ["0.1", "-1.25e-3", "12500e-7", "0e-500", "-0.000", "3.14159265358979323846e-40", "1e-300", "400000000e-12", "5e-1", "8e-3", "1000e2"] {
            let p = parse_decimal_parts(s).unwrap();
            let k = p.exp10.unsigned_abs() as u32;
            let n = if p.negative { p.digits.negated() } else { p.digits.clone() };
            let pow = BigInt::from_u64(10).pow(k);
            let generic = if p.exp10 >= 0 { BigRat::from_int(n * pow) } else { BigRat::new(n, pow).unwrap() };
            assert_eq!(BigRat::from_decimal_str(s).unwrap(), generic, "{s}");
        }
        assert!(BigRat::from_decimal_str("1e100001").is_none());
        assert!(BigRat::from_decimal_str("1.e").is_none());
        let (lo, hi) = parse_decimal_parts("1e-30000").unwrap().log2_bounds_e9().unwrap();
        // log2(1e-30000) = -99657.84…
        assert!(lo <= -99_657_842_000_000 && hi > -99_657_843_000_000 && hi < 0);
    }
}
