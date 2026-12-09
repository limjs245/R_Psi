//! Cold / Wire 표준 형식: ColdRecord(32B), RPS10 프레임(최대 4096B), CRC-32/ISO-HDLC
//! (spec §4.1, Rust spec §3).

use alloc::vec::Vec;

use crate::bigint::{BigInt, BigRat};
use crate::status::{DiagInfo, RPsiOutcome, RPsiStatus, ValueKind};

pub const EXP_LIMIT: i64 = 4096;
pub const N_LIMIT_BITS: u32 = 113;
pub const T_ZERO: i16 = -32768;
pub const T_MIN: i16 = -30000;
pub const T_MAX: i16 = 30000;
pub const RECORD_BYTES: usize = 32;
pub const FRAME_HEADER_BYTES: usize = 32;
pub const FRAME_MAX_BYTES: usize = 4096;
pub const FRAME_MAX_COUNT: u16 = 127;
pub const FRAME_MAGIC: [u8; 4] = *b"RPSX";
pub const FRAME_VERSION: u8 = 10;

/// 32-byte fixed record. Value = `B(c, r)` with
/// `c = (-1)^sign · n_abs · 2^a 3^b 5^d`, `r = h · 2^(t - 31)` (or `0` for `(t,h) = (-32768,0)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColdRecord {
    pub kind: ValueKind,
    pub sign: u8,
    pub a: i16,
    pub b: i16,
    pub d: i16,
    pub n_abs: u128,
    pub t: i16,
    pub h: u32,
}

impl ColdRecord {
    pub const fn zero() -> ColdRecord {
        ColdRecord { kind: ValueKind::Finite, sign: 0, a: 0, b: 0, d: 0, n_abs: 0, t: T_ZERO, h: 0 }
    }
    pub const fn empty() -> ColdRecord {
        ColdRecord { kind: ValueKind::Empty, sign: 0, a: 0, b: 0, d: 0, n_abs: 0, t: 0, h: 0 }
    }
    pub const fn entire() -> ColdRecord {
        ColdRecord { kind: ValueKind::Entire, sign: 0, a: 0, b: 0, d: 0, n_abs: 0, t: 0, h: 0 }
    }

    pub fn is_finite(&self) -> bool {
        self.kind == ValueKind::Finite
    }
    pub fn is_point(&self) -> bool {
        self.is_finite() && self.h == 0
    }
    pub fn is_zero_point(&self) -> bool {
        self.is_point() && self.n_abs == 0
    }

    /// Full invariant check of the Rust spec §3.1 table.
    pub fn is_canonical(&self) -> bool {
        match self.kind {
            ValueKind::Empty | ValueKind::Entire => {
                self.sign == 0 && self.a == 0 && self.b == 0 && self.d == 0 && self.n_abs == 0 && self.t == 0 && self.h == 0
            }
            ValueKind::Finite => {
                if self.sign > 1 {
                    return false;
                }
                for e in [self.a, self.b, self.d] {
                    if (e as i64).abs() > EXP_LIMIT {
                        return false;
                    }
                }
                if self.n_abs >> N_LIMIT_BITS != 0 {
                    return false;
                }
                if self.n_abs == 0 {
                    if self.sign != 0 || self.a != 0 || self.b != 0 || self.d != 0 {
                        return false;
                    }
                } else if self.n_abs.is_multiple_of(2) || self.n_abs.is_multiple_of(3) || self.n_abs.is_multiple_of(5) {
                    return false;
                }
                if self.t == T_ZERO {
                    self.h == 0
                } else {
                    (T_MIN..=T_MAX).contains(&self.t) && self.h >= (1u32 << 31)
                }
            }
        }
    }

    pub fn to_bytes(&self) -> [u8; 32] {
        let mut o = [0u8; 32];
        o[0] = self.kind as u8;
        if self.kind != ValueKind::Finite {
            return o;
        }
        o[1] = self.sign;
        o[2..4].copy_from_slice(&self.a.to_le_bytes());
        o[4..6].copy_from_slice(&self.b.to_le_bytes());
        o[6..8].copy_from_slice(&self.d.to_le_bytes());
        o[8..24].copy_from_slice(&self.n_abs.to_le_bytes());
        o[24..26].copy_from_slice(&self.t.to_le_bytes());
        o[26..30].copy_from_slice(&self.h.to_le_bytes());
        o
    }

    /// Strict decode: any non-canonical byte pattern is `InvalidInput`.
    pub fn from_bytes(bytes: &[u8; 32]) -> Result<ColdRecord, RPsiStatus> {
        let kind = match bytes[0] {
            0 => ValueKind::Finite,
            1 => ValueKind::Empty,
            2 => ValueKind::Entire,
            _ => return Err(RPsiStatus::InvalidInput),
        };
        if kind != ValueKind::Finite {
            return if bytes[1..].iter().all(|&x| x == 0) {
                Ok(if kind == ValueKind::Empty { ColdRecord::empty() } else { ColdRecord::entire() })
            } else {
                Err(RPsiStatus::InvalidInput)
            };
        }
        if bytes[30] != 0 || bytes[31] != 0 {
            return Err(RPsiStatus::InvalidInput);
        }
        let i16_at = |i: usize| i16::from_le_bytes([bytes[i], bytes[i + 1]]);
        let mut n = [0u8; 16];
        n.copy_from_slice(&bytes[8..24]);
        let r = ColdRecord {
            kind,
            sign: bytes[1],
            a: i16_at(2),
            b: i16_at(4),
            d: i16_at(6),
            n_abs: u128::from_le_bytes(n),
            t: i16_at(24),
            h: u32::from_le_bytes([bytes[26], bytes[27], bytes[28], bytes[29]]),
        };
        if r.is_canonical() {
            Ok(r)
        } else {
            Err(RPsiStatus::InvalidInput)
        }
    }

    /// Exact center (Finite only).
    pub fn center(&self) -> Option<BigRat> {
        if !self.is_finite() {
            return None;
        }
        if self.n_abs == 0 {
            return Some(BigRat::zero());
        }
        // canonical: n_abs coprime to 30, so the product needs no gcd
        Some(BigRat::scaled235(self.sign == 1, self.n_abs, self.a as i64, self.b as i64, self.d as i64))
    }

    /// Exact radius (Finite only).
    pub fn radius(&self) -> Option<BigRat> {
        if !self.is_finite() {
            return None;
        }
        if self.t == T_ZERO {
            return Some(BigRat::zero());
        }
        Some(BigRat::from_int(BigInt::from_u64(self.h as u64)).mul_pow2(self.t as i64 - 31))
    }

    /// Exact endpoints `(c - r, c + r)` (Finite only).
    pub fn endpoints(&self) -> Option<(BigRat, BigRat)> {
        let c = self.center()?;
        let r = self.radius()?;
        Some((&c - &r, &c + &r))
    }

    /// Exact point record if `c` lies in the {2,3,5}-rational format, else `None`.
    pub fn from_exact(c: &BigRat) -> Option<ColdRecord> {
        let (sign, n, a, b, d) = decompose_235(c)?;
        if !n.is_integer_one_den || n.n >> N_LIMIT_BITS != 0 {
            return None;
        }
        for e in [a, b, d] {
            if e.abs() > EXP_LIMIT {
                return None;
            }
        }
        if n.n == 0 {
            return Some(ColdRecord::zero());
        }
        Some(ColdRecord {
            kind: ValueKind::Finite,
            sign,
            a: a as i16,
            b: b as i16,
            d: d as i16,
            n_abs: n.n,
            t: T_ZERO,
            h: 0,
        })
    }
}

/// Coprime-to-30 residue of a rational.
pub struct Residue {
    /// numerator residue if it fits u128 (else `u128::MAX`)
    pub n: u128,
    /// true iff the denominator residue is 1
    pub is_integer_one_den: bool,
}

/// `c = (-1)^sign · (n_num / n_den) · 2^a 3^b 5^d` with `gcd(n_num n_den, 30) = 1`.
/// Returns `None` only for absurdly large inputs.
pub fn decompose_235(c: &BigRat) -> Option<(u8, Residue, i64, i64, i64)> {
    if c.is_zero() {
        return Some((0, Residue { n: 0, is_integer_one_den: true }, 0, 0, 0));
    }
    let sign = if c.is_negative() { 1 } else { 0 };
    let num = c.numer().abs();
    let den = c.denom().clone();
    let (num, a1) = num.remove_factor(2);
    let (num, b1) = num.remove_factor(3);
    let (num, d1) = num.remove_factor(5);
    let (den, a2) = den.remove_factor(2);
    let (den, b2) = den.remove_factor(3);
    let (den, d2) = den.remove_factor(5);
    let n = num.to_u128().unwrap_or(u128::MAX);
    Some((
        sign,
        Residue { n, is_integer_one_den: den == BigInt::one() },
        a1 as i64 - a2 as i64,
        b1 as i64 - b2 as i64,
        d1 as i64 - d2 as i64,
    ))
}

// ───────────────────────────── CRC-32/ISO-HDLC ─────────────────────────────

const fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}
static CRC_TABLE: [u32; 256] = crc_table();

/// Streaming CRC-32/ISO-HDLC (reflected poly `0xEDB88320`, init/xorout `0xFFFFFFFF`).
pub fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc = CRC_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}
pub fn crc32_iso_hdlc(data: &[u8]) -> u32 {
    crc32_update(0xFFFF_FFFF, data) ^ 0xFFFF_FFFF
}

// ───────────────────────────────── RPS10 frame ─────────────────────────────────

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameMode {
    /// 필수
    RawBall = 0,
    /// 선택 (payload layout not fixed by v10.0 → decoded as `Unsupported`)
    SubAnchorGray = 1,
    /// 선택 (payload layout not fixed by v10.0 → decoded as `Unsupported`)
    SymTile = 3,
}

/// Encode a Mode-0 frame. The encoder always emits `RawBall`: the optional Gray
/// mode falls back to Mode 0 automatically (v9.2 fix #7).
pub fn encode_frame(records: &[ColdRecord]) -> RPsiOutcome<Vec<u8>> {
    if records.len() > FRAME_MAX_COUNT as usize || records.iter().any(|r| !r.is_canonical()) {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    let payload_len = (records.len() * RECORD_BYTES) as u32;
    let mut out = Vec::with_capacity(FRAME_HEADER_BYTES + payload_len as usize);
    out.extend_from_slice(&FRAME_MAGIC);
    out.push(FRAME_VERSION);
    out.push(FrameMode::RawBall as u8);
    out.extend_from_slice(&(records.len() as u16).to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&[0u8; 4]); // CRC placeholder
    out.extend_from_slice(&[0u8; 16]); // reserved
    for r in records {
        out.extend_from_slice(&r.to_bytes());
    }
    let crc = crc32_update(crc32_update(0xFFFF_FFFF, &out[0..12]), &out[FRAME_HEADER_BYTES..]) ^ 0xFFFF_FFFF;
    out[12..16].copy_from_slice(&crc.to_le_bytes());
    RPsiOutcome::ok(out, DiagInfo::exact())
}

/// Atomic decode: header, exact total length, CRC and every record must pass
/// before anything is returned.
pub fn decode_frame(bytes: &[u8]) -> RPsiOutcome<Vec<ColdRecord>> {
    let bad = || RPsiOutcome::fail(RPsiStatus::InvalidInput);
    if bytes.len() < FRAME_HEADER_BYTES || bytes.len() > FRAME_MAX_BYTES {
        return bad();
    }
    if bytes[0..4] != FRAME_MAGIC || bytes[4] != FRAME_VERSION || bytes[16..32].iter().any(|&x| x != 0) {
        return bad();
    }
    let mode = bytes[5];
    let count = u16::from_le_bytes([bytes[6], bytes[7]]);
    let payload_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    // review L1: checked, so a 32-bit target cannot wrap `32 + payload_len` around
    if count > FRAME_MAX_COUNT || FRAME_HEADER_BYTES.checked_add(payload_len) != Some(bytes.len()) {
        return bad();
    }
    let calc = crc32_update(crc32_update(0xFFFF_FFFF, &bytes[0..12]), &bytes[FRAME_HEADER_BYTES..]) ^ 0xFFFF_FFFF;
    if calc != crc {
        return bad();
    }
    match mode {
        0 => {}
        1 | 3 => return RPsiOutcome::fail(RPsiStatus::Unsupported),
        _ => return bad(),
    }
    if payload_len != count as usize * RECORD_BYTES {
        return bad();
    }
    let mut out = Vec::with_capacity(count as usize);
    for chunk in bytes[FRAME_HEADER_BYTES..].as_chunks::<RECORD_BYTES>().0 {
        let mut rec = [0u8; 32];
        rec.copy_from_slice(chunk);
        match ColdRecord::from_bytes(&rec) {
            Ok(r) => out.push(r),
            Err(_) => return bad(),
        }
    }
    RPsiOutcome::ok(out, DiagInfo::exact())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review P2: the gcd-free `center()` equals the reduced generic product.
    #[test]
    fn center_matches_generic_product() {
        let mut s = 0xBB67_AE85_84CA_A73Bu64;
        for _ in 0..2000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let n = (s as u128 * 0x9E37_79B9_7F4A_7C15) >> (s % 120) | 1;
            if n.is_multiple_of(3) || n.is_multiple_of(5) || n >= 1u128 << 113 {
                continue;
            }
            let (a, b, d) = ((s % 8193) as i64 - 4096, ((s >> 13) % 8193) as i64 - 4096, ((s >> 26) % 8193) as i64 - 4096);
            let neg = s >> 63 == 1;
            let generic = BigRat::from_int(BigInt::from_u128(n)) * BigRat::pow235(a, b, d);
            let generic = if neg { generic.negated() } else { generic };
            assert_eq!(BigRat::scaled235(neg, n, a, b, d), generic);
        }
    }

    #[test]
    fn crc_check_value() {
        assert_eq!(crc32_iso_hdlc(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn record_roundtrip_and_rejections() {
        let r = ColdRecord::from_exact(&BigRat::ratio(-7, 10).unwrap()).unwrap();
        assert_eq!((r.sign, r.n_abs, r.a, r.b, r.d), (1, 7, -1, 0, -1));
        let b = r.to_bytes();
        assert_eq!(ColdRecord::from_bytes(&b).unwrap(), r);
        let mut bad = b;
        bad[30] = 1;
        assert!(ColdRecord::from_bytes(&bad).is_err());
        let mut even = b;
        even[8] = 14; // n = 14 is even
        assert!(ColdRecord::from_bytes(&even).is_err());
        assert!(ColdRecord::from_exact(&BigRat::ratio(1, 7).unwrap()).is_none());
    }
}
