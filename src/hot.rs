//! Hot / Compute 인메모리 형식: 64원소 AoSoA HotTensor, 생략 비트맵,
//! ExactPointView / CandidateView (spec §4.2, Rust spec §6).
//!
//! Value of element `i`: `B((h + lo)·φ, r)` where `φ = 3^b0 5^d0 > 0` is the
//! F_65 representative of `phase_idx` (`φ = 1` for pure binary64).
//!
//! **Radius unit invariant (spec §1.2).** Only the *center* is phase-scaled.
//! Every Hot radius — `HotScalar::r`, a decoded `r_f32` lane
//! ([`HotMetaBlock64::abs_radius_upper`]) and `sideband_r` — is an absolute error
//! bound in the same unit as the number itself, so no consumer ever multiplies a
//! radius by `φ`. Radius terms that involve a phase-scaled *center* (`|x|·r_y`,
//! TwoProd/TwoSum errors) are bounded with [`phi_up`]`(idx) >= φ`.
//!
//! **Memory.** The spec types `stream_b` as `Vec<Option<HotMetaBlock64>>`; an
//! inline `Option` would still occupy 456 B per pure block, contradicting the
//! "0 B" requirement, so the metadata is boxed. In addition `stream_b` and
//! `stream_c` are allocated lazily: while every block is pure they are empty
//! vectors, so an all-pure tensor carries exactly 0 B of side metadata.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtOrd};

use crate::acc::ExactIntAcc;
use crate::bigint::{decompose_f64, round_scaled_to_f64, BigRat};
use crate::cold::ColdRecord;
use crate::fpu_guard::{add_up, check_fpu_env, exp_of, is_nonneg_bits, is_zero_bits, is_zero_bits_f32, mul_up, two_prod_guarded, two_sum};
use crate::pack::pack;
use crate::phase::{
    fold_hot, fold_phase, phase_factor, phase_index, phi_up, LAZY_LIMIT, PHASE_COUNT, PHASE_EMPTY, PHASE_ENTIRE, PHASE_TABLE,
};
use crate::status::{DiagInfo, Provenance, RPsiOutcome, RPsiStatus, RoundingMode, ValueKind};
use crate::u9::{dot_into, U9Predictor, U9Stats};

pub const BLOCK: usize = 64;

#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq)]
pub struct HotMetaBlock64 {
    /// 256B: block-exponent-biased radius (never truncated to 0; `+inf` = sideband)
    pub r_f32: [f32; 64],
    /// 64B: 0..64 (F_65), 65..127 special states
    pub phase_idx: [u8; 64],
    /// 64B: high 4 bits Provenance, low 4 bits flags
    pub prov_flags: [u8; 64],
    /// common radius exponent bias. Policy: chosen from the first non-zero
    /// radius written into an all-zero block and kept while any lane is
    /// non-zero; radii more than ~2^±126 away from it are rounded **up** to the
    /// smallest normal lane or moved to `sideband_r` (never down).
    pub block_r_exp: i16,
    /// 1 iff some lane of the block holds the `+inf` sideband marker
    pub has_sideband: u8,
    /// number of `Empty` / `Entire` lanes (lets `dot` skip the special scan)
    pub special_count: u8,
    pub _pad: [u8; 4],
}

impl Default for HotMetaBlock64 {
    fn default() -> Self {
        HotMetaBlock64 {
            r_f32: [0.0; 64],
            phase_idx: [0; 64],
            prov_flags: [0; 64],
            block_r_exp: 0,
            has_sideband: 0,
            special_count: 0,
            _pad: [0; 4],
        }
    }
}

impl HotMetaBlock64 {
    /// Decoded **absolute** radius upper bound of lane `local`:
    /// `RU(r_f32[local] · 2^block_r_exp)`, or `None` when the lane is the `+inf`
    /// marker of a radius stored in `sideband_r`. Raw `r_f32` lanes are
    /// block-biased and must never be read as radii directly.
    pub fn abs_radius_upper(&self, local: usize) -> Option<f64> {
        let f = self.r_f32[local];
        if is_zero_bits_f32(f) {
            Some(0.0)
        } else if f.is_infinite() {
            None
        } else {
            Some(scale_f64_up(f as f64, self.block_r_exp as i64))
        }
    }
}

// ─────────────────────────────── HotScalar ───────────────────────────────

/// One hot element: `B((h + lo)·φ(phase), r)` — center phase-scaled, radius absolute.
///
/// Fields are crate-private so that every value is valid by construction
/// (finite `h`, `lo`, `r >= 0` and `phase < 65`, or a canonical `Empty` /
/// `Entire`): build values with [`HotScalar::new`], [`HotScalar::point`],
/// [`HotScalar::from_exact`], … and read them with the accessors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HotScalar {
    pub(crate) h: f64,
    /// optional Stream-C low residual (`s > 53` precision)
    pub(crate) lo: f64,
    /// absolute radius, same unit as the value (never phase-scaled)
    pub(crate) r: f64,
    pub(crate) phase: u8,
    pub(crate) prov: Provenance,
}

fn canon(x: f64) -> f64 {
    if is_zero_bits(x) {
        0.0
    } else {
        x
    }
}

/// `RU(x · 2^e)` for finite `x >= 0` (the sign bit is ignored).
pub fn scale_f64_up(x: f64, e: i64) -> f64 {
    // review P4: a normal input whose scaled exponent stays normal is scaled
    // exactly, so RU is the value itself: rewrite the exponent field
    // (integer bits only, so FTZ/DAZ cannot interfere)
    let bits = crate::fpu_guard::opaque_bits(x) & !(1u64 << 63);
    let be = (bits >> 52) as i64;
    if (1..=2046).contains(&be) && (-2046..=2046).contains(&e) && (1..=2046).contains(&(be + e)) {
        return f64::from_bits((bits & ((1u64 << 52) - 1)) | (((be + e) as u64) << 52));
    }
    scale_f64_up_general(x, e)
}

/// [`scale_f64_up`] by decomposition and directed rounding (any input).
fn scale_f64_up_general(x: f64, e: i64) -> f64 {
    match decompose_f64(x) {
        Some((_, m, q)) if m != 0 => round_scaled_to_f64(false, m, q as i64 + e, false, RoundingMode::Ru),
        _ => 0.0,
    }
}

impl HotScalar {
    /// Validating constructor. `phase` 0..=64 needs finite `h`, `lo` and a
    /// finite `r >= 0`; 65 / 66 give the canonical `Empty` / `Entire` (the
    /// numeric arguments are ignored); anything else is rejected.
    pub fn new(h: f64, lo: f64, r: f64, phase: u8, prov: Provenance) -> Option<HotScalar> {
        match phase {
            PHASE_EMPTY => Some(HotScalar::empty()),
            PHASE_ENTIRE => Some(HotScalar::entire()),
            _ => {
                let s = HotScalar { h: canon(h), lo: canon(lo), r, phase, prov };
                s.is_valid().then_some(s)
            }
        }
    }
    pub fn point(h: f64) -> Option<HotScalar> {
        if !h.is_finite() {
            return None;
        }
        Some(HotScalar { h: canon(h), lo: 0.0, r: 0.0, phase: 0, prov: Provenance::Exact })
    }
    /// High part of the center (phase units).
    pub fn h(&self) -> f64 {
        self.h
    }
    /// Stream-C low residual of the center (phase units).
    pub fn lo(&self) -> f64 {
        self.lo
    }
    /// Absolute radius (same unit as the value, never phase-scaled).
    pub fn radius(&self) -> f64 {
        self.r
    }
    /// F_65 phase index (0..=64), or 65 = `Empty`, 66 = `Entire`.
    pub fn phase(&self) -> u8 {
        self.phase
    }
    pub fn prov(&self) -> Provenance {
        self.prov
    }
    pub fn empty() -> HotScalar {
        HotScalar { h: 0.0, lo: 0.0, r: 0.0, phase: PHASE_EMPTY, prov: Provenance::Exact }
    }
    pub fn entire() -> HotScalar {
        HotScalar { h: 0.0, lo: 0.0, r: 0.0, phase: PHASE_ENTIRE, prov: Provenance::RangeWidened }
    }
    pub fn is_empty(&self) -> bool {
        self.phase == PHASE_EMPTY
    }
    pub fn is_entire(&self) -> bool {
        self.phase == PHASE_ENTIRE
    }
    pub fn is_finite(&self) -> bool {
        (self.phase as usize) < PHASE_COUNT
    }
    pub fn is_pure_point(&self) -> bool {
        self.phase == 0 && is_zero_bits(self.r) && is_zero_bits(self.lo)
    }
    pub fn is_exact_zero(&self) -> bool {
        self.is_finite() && is_zero_bits(self.h) && is_zero_bits(self.lo) && is_zero_bits(self.r)
    }
    /// Valid state: finite phase 0..=64 with finite `h`, `lo`, `r >= 0`, or
    /// one of the two special states.
    pub fn is_valid(&self) -> bool {
        match self.phase {
            0..=64 => self.h.is_finite() && self.lo.is_finite() && self.r.is_finite() && is_nonneg_bits(self.r),
            PHASE_EMPTY | PHASE_ENTIRE => true,
            _ => false,
        }
    }

    /// Exact `(center, radius)` (Finite only). The radius is already absolute.
    pub fn to_exact(&self) -> Option<(BigRat, BigRat)> {
        if !self.is_finite() {
            return None;
        }
        let phi = phase_factor(self.phase);
        let c = (BigRat::from_f64(self.h)? + BigRat::from_f64(self.lo)?) * &phi;
        let r = BigRat::from_f64(self.r)?;
        Some((c, r))
    }

    /// Hot → Cold (deterministic `pack`).
    pub fn to_cold(&self) -> RPsiOutcome<ColdRecord> {
        if self.is_empty() {
            return RPsiOutcome::ok(ColdRecord::empty(), DiagInfo::exact());
        }
        match self.to_exact() {
            None => RPsiOutcome::ok(ColdRecord::entire(), DiagInfo::new(Provenance::RangeWidened, false, 0)),
            Some((c, r)) => pack(&(&c - &r), &(&c + &r)),
        }
    }

    /// Exact ball → hot element in phase `phase` (`h + lo` double-double center,
    /// absolute residual error `|c - (h + lo)·φ|` rounded up into `r`).
    /// `None` if out of binary64 range.
    pub fn from_exact(c: &BigRat, r: &BigRat, phase: u8) -> Option<HotScalar> {
        Self::from_exact_impl(c, r, phase, true)
    }

    /// Like [`from_exact`](Self::from_exact) without a Stream-C residual
    /// (`lo = 0`): the whole center rounding error goes into the radius.
    pub fn from_exact_single(c: &BigRat, r: &BigRat, phase: u8) -> Option<HotScalar> {
        Self::from_exact_impl(c, r, phase, false)
    }

    fn from_exact_impl(c: &BigRat, r: &BigRat, phase: u8, keep_lo: bool) -> Option<HotScalar> {
        if (phase as usize) >= PHASE_COUNT || r.is_negative() {
            return None;
        }
        let phi = phase_factor(phase);
        let cc = c.checked_div(&phi)?;
        let h = cc.to_f64(RoundingMode::Rne);
        if !h.is_finite() {
            return None;
        }
        let rest = &cc - &BigRat::from_f64(h)?;
        let lo = if keep_lo { rest.to_f64(RoundingMode::Rne) } else { 0.0 };
        let err = (&rest - &BigRat::from_f64(lo)?).abs() * &phi; // absolute unit
        let rr = (r + &err).to_f64(RoundingMode::Ru);
        if !rr.is_finite() {
            return None;
        }
        let prov = if is_zero_bits(rr) { Provenance::Exact } else { Provenance::RoundingDominated };
        Some(HotScalar { h: canon(h), lo: canon(lo), r: rr, phase, prov })
    }

    /// Cold → Hot; phase chosen by folding the record's `(b, d)`.
    pub fn from_cold(rec: &ColdRecord) -> RPsiOutcome<HotScalar> {
        if !rec.is_canonical() {
            return RPsiOutcome::fail(RPsiStatus::InvalidInput);
        }
        match rec.kind {
            ValueKind::Empty => RPsiOutcome::ok(HotScalar::empty(), DiagInfo::exact()),
            ValueKind::Entire => RPsiOutcome::ok(HotScalar::entire(), DiagInfo::new(Provenance::RangeWidened, false, 0)),
            ValueKind::Finite => {
                let idx = fold_phase(rec.b as i64, rec.d as i64).idx;
                let (c, r) = (rec.center().unwrap_or_default(), rec.radius().unwrap_or_default());
                match HotScalar::from_exact(&c, &r, idx) {
                    Some(s) => {
                        let p = s.prov;
                        RPsiOutcome::ok(s, DiagInfo::new(p, is_zero_bits(s.r), 0))
                    }
                    None => RPsiOutcome::fail(RPsiStatus::Unsupported),
                }
            }
        }
    }

    fn exact_or_entire(c: &BigRat, r: &BigRat, phase: u8) -> HotScalar {
        HotScalar::from_exact(c, r, phase).unwrap_or_else(HotScalar::entire)
    }

    /// Ball product with lazy-phase fold to the representative.
    pub fn mul(&self, o: &HotScalar) -> HotScalar {
        // defence in depth: invalid states (impossible through the public API)
        // widen to Entire instead of indexing out of bounds
        if !self.is_valid() || !o.is_valid() {
            return HotScalar::entire();
        }
        if self.is_empty() || o.is_empty() {
            return HotScalar::empty();
        }
        if self.is_entire() || o.is_entire() {
            return if self.is_exact_zero() || o.is_exact_zero() { HotScalar::point(0.0).unwrap_or_else(HotScalar::empty) } else { HotScalar::entire() };
        }
        let (e1, e2) = match (PHASE_TABLE.get(self.phase as usize), PHASE_TABLE.get(o.phase as usize)) {
            (Some(&x), Some(&y)) => (x, y),
            _ => return HotScalar::entire(),
        };
        let (b, d) = (e1.b0 as i64 + e2.b0 as i64, e1.d0 as i64 + e2.d0 as i64);
        if is_zero_bits(self.lo) && is_zero_bits(o.lo) {
            if let Some((p, e)) = two_prod_guarded(self.h, o.h) {
                // absolute-unit bounds of the two centers |h·φ|
                let ax = mul_up(self.h.abs(), phi_up(self.phase));
                let ay = mul_up(o.h.abs(), phi_up(o.phase));
                // |x|·r_y + r_x·|y| + r_x·r_y  (all absolute)
                let r_in = add_up(add_up(mul_up(ax, o.r), mul_up(self.r, ay)), mul_up(self.r, o.r));
                let idx = phase_index(b, d);
                let rep = PHASE_TABLE[idx]; // phase_index < 65 by construction
                if rep.b0 as i64 == b && rep.d0 as i64 == d {
                    // exact product = (p + e)·φ(idx); the TwoProd error e is in phase units
                    let r = add_up(r_in, mul_up(e.abs(), phi_up(idx as u8)));
                    if r.is_finite() {
                        let prov = if is_zero_bits(r) { Provenance::Exact } else { Provenance::RoundingDominated };
                        return HotScalar { h: canon(p), lo: 0.0, r, phase: idx as u8, prov };
                    }
                } else if r_in.is_finite() {
                    // fold the exact center (p + e)·3^b 5^d; the radius stays absolute
                    if let Some((h2, r2, idx2)) = fold_hot(p, e, r_in, b, d) {
                        return HotScalar { h: canon(h2), lo: 0.0, r: r2, phase: idx2, prov: Provenance::FoldedPhase };
                    }
                }
            }
        }
        // exact fallback (Layer 1 semantics)
        match (self.to_exact(), o.to_exact()) {
            (Some((c1, r1)), Some((c2, r2))) => {
                let c = &c1 * &c2;
                let r = c1.abs() * &r2 + &r1 * c2.abs() + &r1 * &r2;
                HotScalar::exact_or_entire(&c, &r, fold_phase(b, d).idx)
            }
            _ => HotScalar::entire(),
        }
    }

    /// Ball sum. Same-phase operands use TwoSum; otherwise exact fallback.
    pub fn add(&self, o: &HotScalar) -> HotScalar {
        if !self.is_valid() || !o.is_valid() {
            return HotScalar::entire();
        }
        if self.is_empty() || o.is_empty() {
            return HotScalar::empty();
        }
        if self.is_entire() || o.is_entire() {
            return HotScalar::entire();
        }
        if self.phase == o.phase && is_zero_bits(self.lo) && is_zero_bits(o.lo) && check_fpu_env() {
            let (s, e) = two_sum(self.h, o.h);
            if s.is_finite() {
                // the TwoSum error e is in phase units → absolute via phi_up
                let r = add_up(add_up(self.r, o.r), mul_up(e.abs(), phi_up(self.phase)));
                if r.is_finite() {
                    let prov = if is_zero_bits(r) { Provenance::Exact } else { Provenance::RoundingDominated };
                    return HotScalar { h: canon(s), lo: 0.0, r, phase: self.phase, prov };
                }
            }
        }
        match (self.to_exact(), o.to_exact()) {
            (Some((c1, r1)), Some((c2, r2))) => HotScalar::exact_or_entire(&(c1 + c2), &(r1 + r2), self.phase),
            _ => HotScalar::entire(),
        }
    }

    pub fn neg(&self) -> HotScalar {
        let mut s = *self;
        if s.is_finite() {
            s.h = canon(-s.h);
            s.lo = canon(-s.lo);
        }
        s
    }
}

/// Lazy-exponent product chain: `(b, d)` are deferred and folded immediately
/// once they leave `[-64, 64]` (v9.1 fix #8: no silent i8 overflow).
///
/// Value: `B(h·3^b 5^d, r)` with an **absolute** radius `r`. `phi_hi >= 3^b 5^d`
/// is maintained incrementally (one upward product per step, reset exactly on
/// every fold) to bound the radius terms that involve the phase-scaled center.
///
/// Fields are crate-private: `phi_hi >= 3^b 5^d` is a soundness invariant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HotLazy {
    pub(crate) h: f64,
    /// absolute radius
    pub(crate) r: f64,
    pub(crate) b: i32,
    pub(crate) d: i32,
    /// upward bound of the deferred phase factor `3^b 5^d`
    pub(crate) phi_hi: f64,
    pub(crate) folded: bool,
    pub(crate) entire: bool,
}

impl HotLazy {
    /// Start a chain from a finite hot value. A Stream-C residual `lo` is
    /// absorbed into the absolute radius, `r' = RU(r + |lo|·φ_up)` (sound; only
    /// the `s > 53` precision of the residual is given up). `None` for
    /// `Empty` / `Entire` / invalid values.
    pub fn from_scalar(s: &HotScalar) -> Option<HotLazy> {
        if !s.is_valid() || !s.is_finite() {
            return None;
        }
        let e = *PHASE_TABLE.get(s.phase as usize)?;
        let phi = phi_up(s.phase);
        // add_up / mul_up are FPU-state independent, so this is sound anywhere
        let r = if is_zero_bits(s.lo) { s.r } else { add_up(s.r, mul_up(s.lo.abs(), phi)) };
        if !r.is_finite() {
            return None;
        }
        Some(HotLazy { h: s.h, r, b: e.b0 as i32, d: e.d0 as i32, phi_hi: phi, folded: false, entire: false })
    }
    /// The chain widened to `Entire` (overflow, invalid operand, …).
    pub fn is_entire(&self) -> bool {
        self.entire
    }
    /// At least one Diophantine fold happened.
    pub fn is_folded(&self) -> bool {
        self.folded
    }
    /// Deferred phase exponents `(b, d)` (always within `±LAZY_LIMIT`).
    pub fn deferred_exponents(&self) -> (i32, i32) {
        (self.b, self.d)
    }
    pub fn mul_assign(&mut self, o: &HotScalar) {
        if self.entire {
            return;
        }
        let ol = match HotLazy::from_scalar(o) {
            Some(x) => x,
            None => {
                self.entire = true;
                return;
            }
        };
        let (b, d) = (self.b + ol.b, self.d + ol.d);
        if check_fpu_env() {
            let (p, e) = match two_prod_guarded(self.h, ol.h) {
                Some(t) => t,
                None => {
                    // exact product then RN; |error| rounded up (phase units)
                    let ex = BigRat::from_f64(self.h).unwrap_or_default() * BigRat::from_f64(ol.h).unwrap_or_default();
                    let p = ex.to_f64(RoundingMode::Rne);
                    let err = (&ex - &BigRat::from_f64(p).unwrap_or_default()).abs().to_f64(RoundingMode::Ru);
                    (p, err)
                }
            };
            let phi = mul_up(self.phi_hi, ol.phi_hi);
            let ax = mul_up(self.h.abs(), self.phi_hi);
            let ay = mul_up(ol.h.abs(), ol.phi_hi);
            let r = add_up(add_up(mul_up(ax, ol.r), mul_up(self.r, ay)), add_up(mul_up(self.r, ol.r), mul_up(e.abs(), phi)));
            *self = HotLazy { h: p, r, b, d, phi_hi: phi, folded: self.folded, entire: false };
        } else {
            // directed-rounding helpers are unsound under FTZ/DAZ: exact Layer-1 step
            self.exact_step(&ol, b, d);
        }
        if self.entire || !self.h.is_finite() || !self.r.is_finite() || !self.phi_hi.is_finite() {
            self.entire = true;
            return;
        }
        if self.b.abs() > LAZY_LIMIT || self.d.abs() > LAZY_LIMIT {
            self.fold_now();
        }
    }
    /// Exact product step (BigRat), used when the FPU environment check fails.
    fn exact_step(&mut self, ol: &HotLazy, b: i32, d: i32) {
        let parts = (BigRat::from_f64(self.h), BigRat::from_f64(self.r), BigRat::from_f64(ol.h), BigRat::from_f64(ol.r));
        let (h1, r1, h2, r2) = match parts {
            (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
            _ => {
                self.entire = true;
                return;
            }
        };
        let c1 = h1 * BigRat::pow235(0, self.b as i64, self.d as i64);
        let c2 = h2 * BigRat::pow235(0, ol.b as i64, ol.d as i64);
        let c = &c1 * &c2;
        let r = c1.abs() * &r2 + &r1 * c2.abs() + &r1 * &r2;
        let s = BigRat::pow235(0, b as i64, d as i64);
        let q = match c.checked_div(&s) {
            Some(q) => q,
            None => {
                self.entire = true;
                return;
            }
        };
        let h = q.to_f64(RoundingMode::Rne);
        let err = match BigRat::from_f64(h) {
            Some(hb) => (q - hb).abs() * &s,
            None => {
                self.entire = true;
                return;
            }
        };
        let rr = (r + err).to_f64(RoundingMode::Ru);
        let phi = s.to_f64(RoundingMode::Ru);
        let ok = h.is_finite() && rr.is_finite() && phi.is_finite();
        *self = HotLazy { h, r: rr, b, d, phi_hi: phi, folded: self.folded, entire: !ok };
    }
    fn fold_now(&mut self) {
        match fold_hot(self.h, 0.0, self.r, self.b as i64, self.d as i64) {
            Some((h, r, idx)) => {
                let e = PHASE_TABLE[idx as usize];
                *self = HotLazy { h, r, b: e.b0 as i32, d: e.d0 as i32, phi_hi: phi_up(idx), folded: true, entire: false };
            }
            None => self.entire = true,
        }
    }
    pub fn finish(mut self) -> HotScalar {
        if self.entire {
            return HotScalar::entire();
        }
        let idx = phase_index(self.b as i64, self.d as i64);
        let rep = PHASE_TABLE[idx];
        if rep.b0 as i32 != self.b || rep.d0 as i32 != self.d {
            self.fold_now();
            if self.entire {
                return HotScalar::entire();
            }
        }
        let prov = if self.folded { Provenance::FoldedPhase } else if is_zero_bits(self.r) { Provenance::Exact } else { Provenance::RoundingDominated };
        HotScalar { h: canon(self.h), lo: 0.0, r: self.r, phase: phase_index(self.b as i64, self.d as i64) as u8, prov }
    }
}

// ─────────────────────────────── HotTensor ───────────────────────────────

/// 64-element AoSoA hot tensor.
///
/// All storage is crate-private: the elision bitmap, the per-block metadata,
/// the sideband and Stream C must stay mutually consistent (a pure bit set over
/// a block with radii would silently drop them from `dot`), so they are only
/// changed through [`set`](Self::set) / [`compact`](Self::compact) and read
/// through accessors.
pub struct HotTensor {
    pub(crate) len: usize,
    /// always contiguous (8 B/element)
    pub(crate) stream_a: Vec<f64>,
    /// 1 bit = whole 64-element block is pure binary64 points
    pub(crate) pure_f64_bitmap: Vec<u64>,
    /// Lazily allocated: empty (0 B) while every block is pure; otherwise one
    /// entry per block, pure blocks `None` (a null pointer, no metadata).
    pub(crate) stream_b: Vec<Option<Box<HotMetaBlock64>>>,
    /// absolute radii not representable in `r_f32`: `(index, t, H)`, `r <= H·2^(t-31)`
    pub(crate) sideband_r: Vec<(usize, i16, u32)>,
    /// per block, sorted sparse low residuals `l` (`s > 53`); lazily allocated
    /// together with `stream_b`
    pub(crate) stream_c: Vec<Vec<(u8, f64)>>,
    /// view-safety generation number
    pub(crate) epoch: AtomicU64,
}

impl HotTensor {
    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Stream A: the `h` centers, contiguous (read-only).
    pub fn stream_a(&self) -> &[f64] {
        &self.stream_a
    }
    /// Number of radii stored in the sideband.
    pub fn sideband_len(&self) -> usize {
        self.sideband_r.len()
    }
    /// Current view-safety generation (bumped by every mutation).
    pub fn epoch(&self) -> u64 {
        self.epoch.load(AtOrd::Acquire)
    }
    pub fn zeros(len: usize) -> HotTensor {
        let nb = len.div_ceil(BLOCK);
        HotTensor {
            len,
            stream_a: vec![0.0; len],
            pure_f64_bitmap: vec![u64::MAX; nb.div_ceil(64)],
            stream_b: Vec::new(),
            sideband_r: Vec::new(),
            stream_c: Vec::new(),
            epoch: AtomicU64::new(0),
        }
    }

    /// Metadata of block `blk` (`None` for a pure block or unallocated streams).
    fn meta(&self, blk: usize) -> Option<&HotMetaBlock64> {
        self.stream_b.get(blk).and_then(|m| m.as_deref())
    }
    /// Stream-C residuals of block `blk` (empty when unallocated).
    fn residuals(&self, blk: usize) -> &[(u8, f64)] {
        self.stream_c.get(blk).map_or(&[][..], |v| v.as_slice())
    }
    /// Allocate `stream_b` / `stream_c` on the first non-pure write.
    fn ensure_side_streams(&mut self) {
        let nb = self.num_blocks();
        if self.stream_b.len() != nb {
            self.stream_b.resize_with(nb, || None);
        }
        if self.stream_c.len() != nb {
            self.stream_c.resize_with(nb, Vec::new);
        }
    }

    /// Ingest binary64 points (NaN/Inf → `InvalidInput`, `-0.0 → +0.0`).
    pub fn from_f64(xs: &[f64]) -> RPsiOutcome<HotTensor> {
        if xs.iter().any(|x| !x.is_finite()) {
            return RPsiOutcome::fail(RPsiStatus::InvalidInput);
        }
        let mut t = HotTensor::zeros(xs.len());
        for (d, &s) in t.stream_a.iter_mut().zip(xs) {
            *d = canon(s);
        }
        RPsiOutcome::ok(t, DiagInfo::exact())
    }

    pub fn num_blocks(&self) -> usize {
        self.len.div_ceil(BLOCK)
    }
    /// Whether block `blk` is elided (pure binary64 points); `None` out of range.
    pub fn is_pure_block(&self, blk: usize) -> Option<bool> {
        (blk < self.num_blocks()).then(|| self.pure_bit(blk))
    }
    fn pure_bit(&self, blk: usize) -> bool {
        (self.pure_f64_bitmap[blk / 64] >> (blk % 64)) & 1 == 1
    }
    fn set_pure_bit(&mut self, blk: usize, pure: bool) {
        if pure {
            self.pure_f64_bitmap[blk / 64] |= 1u64 << (blk % 64);
        } else {
            self.pure_f64_bitmap[blk / 64] &= !(1u64 << (blk % 64));
        }
    }

    /// Heap bytes held by Stream B (pointer table + boxed blocks), Stream C and
    /// the sideband, by capacity. Exactly 0 for an all-pure tensor.
    pub fn meta_bytes(&self) -> usize {
        use core::mem::size_of;
        let b = self.stream_b.capacity() * size_of::<Option<Box<HotMetaBlock64>>>()
            + self.stream_b.iter().filter(|m| m.is_some()).count() * size_of::<HotMetaBlock64>();
        let c = self.stream_c.capacity() * size_of::<Vec<(u8, f64)>>()
            + self.stream_c.iter().map(|v| v.capacity() * size_of::<(u8, f64)>()).sum::<usize>();
        b + c + self.sideband_r.capacity() * size_of::<(usize, i16, u32)>()
    }

    /// Absolute radius upper bound of element `i` (`+inf` for `Entire`, `0` for
    /// `Empty` and pure points). Same value as `get(i).r`; never phase-scaled.
    pub fn abs_radius_upper(&self, i: usize) -> Option<f64> {
        self.get(i).map(|s| if s.is_entire() { f64::INFINITY } else { s.r })
    }

    fn sideband_lookup(&self, i: usize) -> Option<(i16, u32)> {
        self.sideband_r.binary_search_by_key(&i, |e| e.0).ok().map(|k| (self.sideband_r[k].1, self.sideband_r[k].2))
    }
    fn sideband_remove(&mut self, i: usize) {
        if let Ok(k) = self.sideband_r.binary_search_by_key(&i, |e| e.0) {
            self.sideband_r.remove(k);
        }
    }

    pub fn get(&self, i: usize) -> Option<HotScalar> {
        if i >= self.len {
            return None;
        }
        let (blk, local) = (i / BLOCK, i % BLOCK);
        let h = self.stream_a[i];
        let meta = match self.meta(blk) {
            None => return HotScalar::point(h),
            Some(m) => m,
        };
        let phase = meta.phase_idx[local];
        if phase == PHASE_EMPTY {
            return Some(HotScalar::empty());
        }
        if phase == PHASE_ENTIRE {
            return Some(HotScalar::entire());
        }
        let r = match meta.abs_radius_upper(local) {
            Some(r) => r,
            None => {
                let (t, hh) = self.sideband_lookup(i)?;
                round_scaled_to_f64(false, hh as u64, t as i64 - 31, false, RoundingMode::Ru)
            }
        };
        let res = self.residuals(blk);
        let lo = match res.binary_search_by_key(&(local as u8), |e| e.0) {
            Ok(k) => res[k].1,
            Err(_) => 0.0,
        };
        let prov = Provenance::from_u8(meta.prov_flags[local] >> 4).unwrap_or(Provenance::Exact);
        Some(HotScalar { h, lo, r, phase, prov })
    }

    /// Store an element. Radii (absolute) are only ever rounded **up**: a tiny
    /// positive radius becomes at least the smallest *normal* `f32` lane (a
    /// subnormal lane could be read back as 0 under DAZ), a huge one goes to
    /// `sideband_r`; it is never cut to 0.
    pub fn set(&mut self, i: usize, s: HotScalar) -> RPsiStatus {
        if i >= self.len || !s.is_valid() {
            return RPsiStatus::InvalidInput;
        }
        *self.epoch.get_mut() += 1;
        let (blk, local) = (i / BLOCK, i % BLOCK);
        self.stream_a[i] = if s.is_finite() { canon(s.h) } else { 0.0 };
        if s.is_pure_point() && self.meta(blk).is_none() {
            return RPsiStatus::Ok;
        }
        self.ensure_side_streams();
        if self.stream_b[blk].is_none() {
            self.stream_b[blk] = Some(Box::default());
            self.set_pure_bit(blk, false);
        }
        self.sideband_remove(i);
        // Stream C residual
        let sc = &mut self.stream_c[blk];
        match sc.binary_search_by_key(&(local as u8), |e| e.0) {
            Ok(k) if !is_zero_bits(s.lo) && s.is_finite() => sc[k].1 = s.lo,
            Ok(k) => {
                sc.remove(k);
            }
            Err(k) if !is_zero_bits(s.lo) && s.is_finite() => sc.insert(k, (local as u8, s.lo)),
            Err(_) => {}
        }
        let mut side: Option<(usize, i16, u32)> = None;
        if let Some(meta) = self.stream_b[blk].as_deref_mut() {
            let special = |p: u8| p == PHASE_EMPTY || p == PHASE_ENTIRE;
            let was = special(meta.phase_idx[local]);
            let now = special(s.phase);
            if was && !now {
                meta.special_count -= 1;
            } else if now && !was {
                meta.special_count += 1;
            }
            meta.phase_idx[local] = s.phase;
            meta.prov_flags[local] = (s.prov as u8) << 4;
            meta.r_f32[local] = 0.0;
            if s.is_finite() && !is_zero_bits(s.r) {
                if meta.r_f32.iter().all(|&x| is_zero_bits_f32(x)) {
                    meta.block_r_exp = exp_of(s.r).clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16;
                }
                let x = scale_f64_up(s.r, -(meta.block_r_exp as i64));
                let mut f = x as f32;
                if (f as f64) < x {
                    f = f.next_up();
                }
                if f.is_finite() {
                    meta.r_f32[local] = f.max(f32::MIN_POSITIVE); // round tiny radii up, never to 0
                } else {
                    meta.r_f32[local] = f32::INFINITY;
                    meta.has_sideband = 1;
                    let (_, m, _) = decompose_f64(s.r).unwrap_or((false, 0, 0));
                    let bl = 64 - m.leading_zeros() as i64;
                    let mut t = exp_of(s.r) as i64;
                    let mut hh: u64 = if bl <= 32 { m << (32 - bl) } else { (m >> (bl - 32)) + u64::from(m & ((1u64 << (bl - 32)) - 1) != 0) };
                    if hh >= 1u64 << 32 {
                        hh = 1 << 31;
                        t += 1;
                    }
                    side = Some((i, t as i16, hh as u32));
                }
            }
            // a lane may have just left the sideband: keep the flag exact
            meta.has_sideband = u8::from(meta.r_f32.iter().any(|f| f.is_infinite()));
        }
        if let Some(e) = side {
            let k = self.sideband_r.binary_search_by_key(&e.0, |x| x.0).unwrap_or_else(|k| k);
            self.sideband_r.insert(k, e);
        }
        RPsiStatus::Ok
    }

    /// Re-elide blocks that became pure again; once every block is pure the
    /// side streams are released entirely (back to 0 B).
    pub fn compact(&mut self) {
        for blk in 0..self.stream_b.len() {
            let pure = match &self.stream_b[blk] {
                None => continue,
                Some(m) => m.r_f32.iter().all(|&x| is_zero_bits_f32(x)) && m.phase_idx.iter().all(|&p| p == 0) && self.residuals(blk).is_empty(),
            };
            if pure {
                self.stream_b[blk] = None;
                if let Some(c) = self.stream_c.get_mut(blk) {
                    *c = Vec::new();
                }
                self.set_pure_bit(blk, true);
                *self.epoch.get_mut() += 1;
            }
        }
        if self.stream_b.iter().all(|m| m.is_none()) && self.stream_c.iter().all(|v| v.is_empty()) {
            self.stream_b = Vec::new();
            self.stream_c = Vec::new();
        }
        if self.sideband_r.is_empty() {
            self.sideband_r = Vec::new();
        }
    }

    /// Zero-copy borrow, only if every element is an exact, finite, `+0`-canonical point.
    pub fn exact_point_view(&self) -> Option<ExactPointView<'_>> {
        let all_pure = (0..self.num_blocks()).all(|b| self.pure_bit(b));
        let clean = self.stream_a.iter().all(|x| x.is_finite() && x.to_bits() != (1u64 << 63));
        if all_pure && clean && self.stream_c.iter().all(|v| v.is_empty()) {
            Some(ExactPointView { data: &self.stream_a })
        } else {
            None
        }
    }

    /// Borrow centers for candidate computation (synchronous use).
    pub fn candidate_view(&self) -> CandidateView<'_> {
        CandidateView { tensor: self, epoch: self.epoch.load(AtOrd::Acquire) }
    }

    /// Asynchronous-device borrow (GPU / DMA).
    ///
    /// The returned [`AsyncBorrow`] holds the tensor **exclusively**, so it can
    /// be neither read nor mutated until the borrow ends. It ends either through
    /// [`AsyncBorrow::wait`] with the matching, completed [`FenceToken`], or by
    /// being dropped — and `Drop` spin-waits until the fence is signalled, so a
    /// device can never observe a tensor that changes under it.
    pub fn begin_async(&mut self) -> (AsyncBorrow<'_>, FenceToken) {
        let id = NEXT_FENCE_ID.fetch_add(1, AtOrd::Relaxed);
        let done = Arc::new(AtomicBool::new(false));
        let token = FenceToken { id, done: Arc::clone(&done) };
        (AsyncBorrow { tensor: self, id, done, released: false }, token)
    }

    fn block_has_empty(&self, blk: usize) -> bool {
        match self.meta(blk) {
            Some(m) if m.special_count > 0 => {
                let lo = blk * BLOCK;
                let n = (self.len - lo).min(BLOCK);
                m.phase_idx[..n].contains(&PHASE_EMPTY)
            }
            _ => false,
        }
    }

    /// Certified dot product of two hot tensors (Layer 0.5 / 1 pipeline).
    pub fn dot(&self, other: &HotTensor) -> RPsiOutcome<ColdRecord> {
        if self.len != other.len {
            return RPsiOutcome::fail(RPsiStatus::InvalidInput);
        }
        // only blocks with special lanes (counted in `set`) need a scan
        let any_empty = |t: &HotTensor| (0..t.num_blocks()).any(|b| t.block_has_empty(b));
        if any_empty(self) || any_empty(other) {
            return RPsiOutcome::ok(ColdRecord::empty(), DiagInfo::exact());
        }
        let mut acc = ExactIntAcc::new();
        // cross-phase products `x·y·3^B 5^D` (|B|, |D| <= 8), one exact
        // accumulator per combined phase: no per-element BigRat arithmetic
        let mut cross: Vec<(i8, i8, ExactIntAcc)> = Vec::new();
        let mut radius = 0.0f64;
        let mut pred = U9Predictor::default();
        let mut stats = U9Stats::default();
        for blk in 0..self.num_blocks() {
            let lo = blk * BLOCK;
            let hi = (lo + BLOCK).min(self.len);
            if self.pure_bit(blk) && other.pure_bit(blk) {
                if let Err(s) = dot_into(&mut acc, &self.stream_a[lo..hi], &other.stream_a[lo..hi], &mut pred, &mut stats) {
                    return RPsiOutcome::fail(s);
                }
                continue;
            }
            for i in lo..hi {
                let (a, b) = match (self.get(i), other.get(i)) {
                    (Some(a), Some(b)) => (a, b),
                    _ => return RPsiOutcome::fail(RPsiStatus::InvalidInput),
                };
                if a.is_entire() || b.is_entire() {
                    if a.is_exact_zero() || b.is_exact_zero() {
                        continue;
                    }
                    return RPsiOutcome::ok(ColdRecord::entire(), DiagInfo::new(Provenance::RangeWidened, false, 0));
                }
                let pure_pair = is_zero_bits(a.lo) && is_zero_bits(b.lo);
                let res = if pure_pair && a.phase == 0 && b.phase == 0 {
                    // plain binary64 product: no 136-bit phase promotion
                    acc.add_product(a.h, b.h)
                } else if pure_pair && b.phase == 0 {
                    acc.add_product_phase(a.h, a.phase, b.h)
                } else if pure_pair && a.phase == 0 {
                    acc.add_product_phase(b.h, b.phase, a.h)
                } else {
                    let (pa, pb) = (PHASE_TABLE[a.phase as usize], PHASE_TABLE[b.phase as usize]);
                    let key = (pa.b0 + pb.b0, pa.d0 + pb.d0);
                    let slot = match cross.iter().position(|e| (e.0, e.1) == key) {
                        Some(k) => k,
                        None => {
                            cross.push((key.0, key.1, ExactIntAcc::new()));
                            cross.len() - 1
                        }
                    };
                    let x = &mut cross[slot].2;
                    // (ha + la)(hb + lb): four exact binary64 products
                    [(a.h, b.h), (a.h, b.lo), (a.lo, b.h), (a.lo, b.lo)]
                        .iter()
                        .filter(|(p, q)| !is_zero_bits(*p) && !is_zero_bits(*q))
                        .try_for_each(|&(p, q)| x.add_product(p, q))
                };
                if let Err(s) = res {
                    return RPsiOutcome::fail(s);
                }
                if !is_zero_bits(a.r) || !is_zero_bits(b.r) {
                    // |c_a|·r_b + r_a·|c_b| + r_a·r_b with upward f64 bounds of the
                    // centers' magnitudes (FPU-state independent helpers)
                    let ca = mul_up(add_up(a.h.abs(), a.lo.abs()), phi_up(a.phase));
                    let cb = mul_up(add_up(b.h.abs(), b.lo.abs()), phi_up(b.phase));
                    let rad = add_up(add_up(mul_up(ca, b.r), mul_up(a.r, cb)), mul_up(a.r, b.r));
                    radius = add_up(radius, rad);
                }
            }
        }
        let mut c = acc.value();
        for (bb, dd, x) in &cross {
            c = c + x.value() * BigRat::pow235(0, *bb as i64, *dd as i64);
        }
        match BigRat::from_f64(radius) {
            Some(r) => pack(&(&c - &r), &(&c + &r)),
            None => RPsiOutcome::ok(ColdRecord::entire(), DiagInfo::new(Provenance::RangeWidened, false, 0)),
        }
    }
}

static NEXT_FENCE_ID: AtomicU64 = AtomicU64::new(1);

/// Completion token of one [`AsyncBorrow`]. The device side calls
/// [`signal`](Self::signal) when it no longer reads the borrowed memory.
#[derive(Debug)]
pub struct FenceToken {
    id: u64,
    done: Arc<AtomicBool>,
}
impl FenceToken {
    pub fn signal(&self) {
        self.done.store(true, AtOrd::Release);
    }
    pub fn is_complete(&self) -> bool {
        self.done.load(AtOrd::Acquire)
    }
    /// Unique id; only the token created together with a borrow releases it.
    pub fn id(&self) -> u64 {
        self.id
    }
}

/// Exclusive asynchronous borrow of a [`HotTensor`]'s centers (Stream A).
///
/// Pinning is enforced by ownership: the tensor is borrowed `&mut` for the
/// whole lifetime of this value, and dropping it without a successful
/// [`wait`](Self::wait) blocks (spin-waits) until the fence is signalled.
#[must_use = "an AsyncBorrow must be released with wait() after the device signalled its FenceToken"]
pub struct AsyncBorrow<'a> {
    tensor: &'a mut HotTensor,
    id: u64,
    done: Arc<AtomicBool>,
    released: bool,
}
impl<'a> AsyncBorrow<'a> {
    /// Centers to hand to the device.
    pub fn as_slice(&self) -> &[f64] {
        &self.tensor.stream_a
    }
    /// Raw pointer for DMA; valid until this borrow is released.
    pub fn as_ptr(&self) -> *const f64 {
        self.tensor.stream_a.as_ptr()
    }
    pub fn len(&self) -> usize {
        self.tensor.len
    }
    pub fn is_empty(&self) -> bool {
        self.tensor.len == 0
    }
    pub fn fence_id(&self) -> u64 {
        self.id
    }
    /// Release the borrow. Refused (the borrow is handed back) unless `token`
    /// is this borrow's own token and has been signalled.
    pub fn wait(mut self, token: &FenceToken) -> Result<(), AsyncBorrow<'a>> {
        if token.id == self.id && token.is_complete() {
            self.released = true;
            Ok(())
        } else {
            Err(self)
        }
    }
    /// Certify a device candidate against the pinned tensor (see
    /// [`CandidateView::certify_dot`]).
    pub fn certify_dot(&self, other: &[f64], h: f64) -> RPsiOutcome<HotScalar> {
        self.tensor.candidate_view().certify_dot(other, h)
    }
}
impl Drop for AsyncBorrow<'_> {
    fn drop(&mut self) {
        if !self.released {
            // the device may still be reading: never let the tensor go early
            while !self.done.load(AtOrd::Acquire) {
                core::hint::spin_loop();
            }
        }
    }
}

/// Zero-copy view of exact binary64 points.
pub struct ExactPointView<'a> {
    data: &'a [f64],
}
impl<'a> ExactPointView<'a> {
    pub fn as_slice(&self) -> &'a [f64] {
        self.data
    }
}
impl core::ops::Deref for ExactPointView<'_> {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        self.data
    }
}

/// Synchronous shared borrow of hot centers for candidate computation (the
/// tensor cannot change while it lives). Asynchronous devices use
/// [`HotTensor::begin_async`] instead. Candidates `H` returned by any untrusted
/// engine must pass `isfinite(H)` and a Layer 0/1 verifier.
pub struct CandidateView<'a> {
    tensor: &'a HotTensor,
    epoch: u64,
}
impl<'a> CandidateView<'a> {
    pub fn as_slice(&self) -> &'a [f64] {
        &self.tensor.stream_a
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    /// Certify a candidate `H ≈ Σ x_i · other_i`: returns `B(H, r)` with
    /// `r >= |exact - H|` (plus the input-radius enclosure).
    pub fn certify_dot(&self, other: &[f64], h: f64) -> RPsiOutcome<HotScalar> {
        if !h.is_finite() || other.len() != self.tensor.len {
            return RPsiOutcome::fail(RPsiStatus::InvalidInput);
        }
        if self.tensor.epoch.load(AtOrd::Acquire) != self.epoch {
            return RPsiOutcome::fail(RPsiStatus::InvalidInput);
        }
        let ot = match HotTensor::from_f64(other).value {
            Some(t) => t,
            None => return RPsiOutcome::fail(RPsiStatus::InvalidInput),
        };
        let ball = self.tensor.dot(&ot);
        let rec = match ball.value {
            Some(r) => r,
            None => return ball.cast_err(),
        };
        let (lo, hi) = match rec.endpoints() {
            Some(e) => e,
            None => return RPsiOutcome::ok(HotScalar::entire(), DiagInfo::new(Provenance::RangeWidened, false, 0)),
        };
        let hb = BigRat::from_f64(h).unwrap_or_default();
        let r = BigRat::max_of(&(&hb - &lo), &(&hi - &hb)).to_f64(RoundingMode::Ru);
        let prov = if is_zero_bits(r) { Provenance::Exact } else { Provenance::RoundingDominated };
        RPsiOutcome::ok(HotScalar { h: canon(h), lo: 0.0, r, phase: 0, prov }, DiagInfo::new(prov, is_zero_bits(r), 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review P4: the exponent-rewrite shortcut of `scale_f64_up` returns
    /// what directed rounding of the decomposed value returns, at and around
    /// every exponent boundary.
    #[test]
    fn scale_shortcut_matches_general_rounding() {
        let mants = [0u64, 1, 0x8_0000_0000_0000, 0xF_FFFF_FFFF_FFFF, 0x1234_5678_9ABC];
        for be in [0u64, 1, 2, 3, 52, 53, 54, 1022, 1023, 1024, 2000, 2044, 2045, 2046] {
            for &m in &mants {
                for sign in [0u64, 1u64 << 63] {
                    let x = f64::from_bits(sign | (be << 52) | m);
                    for e in [-2100i64, -2047, -2046, -2045, -1100, -1075, -1074, -1023, -1022, -60, -1, 0, 1, 60, 1022, 1023, 2045, 2046, 2047, 2100] {
                        let got = scale_f64_up(x, e);
                        let want = scale_f64_up_general(x, e);
                        assert_eq!(got.to_bits(), want.to_bits(), "x = {x:e} ({be}, {m:#x}), e = {e}");
                    }
                }
            }
        }
    }

    #[test]
    fn pure_tensor_has_zero_overhead_and_view() {
        let xs: Vec<f64> = (0..200).map(|i| i as f64 * 0.5 - 7.0).collect();
        let mut t = HotTensor::from_f64(&xs).value.unwrap();
        assert_eq!(t.meta_bytes(), 0);
        assert!(t.exact_point_view().is_some());
        let s = HotScalar { h: 1.0, lo: 0.0, r: 1e-300, phase: 0, prov: Provenance::InputDominated };
        assert_eq!(t.set(70, s), RPsiStatus::Ok);
        assert!(t.exact_point_view().is_none());
        assert!(t.get(70).unwrap().r >= 1e-300);
        // a radius far below the block bias is rounded up, never to 0
        let tiny = HotScalar { r: 1e-320, ..s };
        t.set(71, tiny);
        assert!(t.get(71).unwrap().r >= 1e-320);
        // a radius far above the block bias goes to the sideband
        let huge = HotScalar { r: 1e200, ..s };
        t.set(72, huge);
        assert!(t.get(72).unwrap().r >= 1e200);
        assert_eq!(t.sideband_r.len(), 1);
        for i in 70..73 {
            t.set(i, HotScalar::point(1.0).unwrap());
        }
        t.compact();
        assert_eq!(t.meta_bytes(), 0);
    }

    #[test]
    fn side_streams_are_lazy_and_tiny_lanes_round_up() {
        let mut t = HotTensor::from_f64(&[1.0; 300]).value.unwrap();
        assert_eq!((t.stream_b.capacity(), t.stream_c.capacity(), t.meta_bytes()), (0, 0, 0));
        let s = HotScalar { h: 1.0, lo: 0.0, r: 1.0, phase: 0, prov: Provenance::InputDominated };
        assert_eq!(t.set(130, s), RPsiStatus::Ok); // block 2, block_r_exp = 0
        assert_eq!(t.set(131, HotScalar { r: 1e-300, ..s }), RPsiStatus::Ok);
        let lane = t.stream_b[2].as_deref().unwrap().r_f32[131 % BLOCK];
        assert!(lane >= f32::MIN_POSITIVE, "tiny radius must round up to a normal f32 lane");
        assert!(t.abs_radius_upper(131).unwrap() >= 1e-300);
        assert!(t.meta_bytes() > 0);
        t.set(130, HotScalar::point(1.0).unwrap());
        t.set(131, HotScalar::point(1.0).unwrap());
        t.compact();
        assert_eq!((t.stream_b.capacity(), t.stream_c.capacity(), t.meta_bytes()), (0, 0, 0));
        assert!(t.exact_point_view().is_some());
    }

    fn ball_contains(outer: &HotScalar, c: &BigRat, r: &BigRat) -> bool {
        let (oc, orad) = outer.to_exact().unwrap();
        &(oc - c).abs() + r <= orad
    }

    #[test]
    fn radii_are_absolute_units() {
        // the representative with the largest factor φ = 3^3 5^4 = 16875
        let idx = (0..PHASE_COUNT as u8).max_by_key(|&i| PHASE_TABLE[i as usize].int_mul).unwrap();
        let phi = phase_factor(idx);
        assert_eq!(phi, BigRat::from_i64(16_875));
        let c = &phi * &BigRat::ratio(3, 2).unwrap();
        let r = phi.mul_pow2(-20);
        let s = HotScalar::from_exact(&c, &r, idx).unwrap();
        assert_eq!(s.h, 1.5);
        // the stored radius is the absolute one (16875·2^-20), not r/φ = 2^-20
        assert!(BigRat::from_f64(s.r).unwrap() >= r);
        assert!(s.r < 2.0 * 16_875.0 / 1_048_576.0);
        // tensor round trip keeps the absolute radius
        let mut t = HotTensor::zeros(4);
        assert_eq!(t.set(1, s), RPsiStatus::Ok);
        assert!(ball_contains(&t.get(1).unwrap(), &c, &r));
        // Hot → Cold encloses the same absolute ball
        let (lo, hi) = s.to_cold().value.unwrap().endpoints().unwrap();
        assert!(lo <= &c - &r && &c + &r <= hi);
    }

    #[test]
    fn cross_phase_mul_add_enclose_exact_balls() {
        let phases: Vec<u8> =
            [(0i64, 0i64), (1, 0), (0, 1), (-3, 2), (4, -4), (2, 3)].iter().map(|&(b, d)| phase_index(b, d) as u8).collect();
        let vals = [
            (BigRat::ratio(7, 3).unwrap(), BigRat::pow2(-30)),
            (BigRat::ratio(-11, 25).unwrap(), BigRat::zero()),
            (BigRat::ratio(1_000_003, 9).unwrap(), BigRat::pow2(-12)),
        ];
        for &p1 in &phases {
            for &p2 in &phases {
                for (c1, r1) in &vals {
                    for (c2, r2) in &vals {
                        let x = HotScalar::from_exact_single(c1, r1, p1).unwrap();
                        let y = HotScalar::from_exact_single(c2, r2, p2).unwrap();
                        assert!(ball_contains(&x, c1, r1) && ball_contains(&y, c2, r2));
                        let (xc, xr) = x.to_exact().unwrap();
                        let (yc, yr) = y.to_exact().unwrap();
                        let pc = &xc * &yc;
                        let pr = xc.abs() * &yr + &xr * yc.abs() + &xr * &yr;
                        let z = x.mul(&y);
                        assert!(z.is_finite() && ball_contains(&z, &pc, &pr), "mul phases {p1},{p2}");
                        // tight: no φ-sized (up to 50625×) radius blow-up
                        let tight = &pr.mul_pow2(1) + &pc.abs().mul_pow2(-40);
                        assert!(BigRat::from_f64(z.r).unwrap() <= tight, "mul radius loose, phases {p1},{p2}");
                        let z = x.add(&y);
                        assert!(ball_contains(&z, &(&xc + &yc), &(&xr + &yr)), "add phases {p1},{p2}");
                    }
                }
            }
        }
    }

    #[test]
    fn lazy_chain_with_radii_encloses_exact() {
        let x = HotScalar::from_exact_single(&BigRat::ratio(5, 3).unwrap(), &BigRat::pow2(-40), phase_index(-1, 1) as u8).unwrap();
        let (xc, xr) = x.to_exact().unwrap();
        let mut lz = HotLazy::from_scalar(&x).unwrap();
        let (mut c, mut r) = (xc.clone(), xr.clone());
        for _ in 0..80 {
            lz.mul_assign(&x);
            r = c.abs() * &xr + &r * xc.abs() + &r * &xr;
            c = &c * &xc;
        }
        assert!(lz.folded, "exponent window must have forced a fold");
        let s = lz.finish();
        assert!(s.is_finite() && ball_contains(&s, &c, &r));
    }

    #[test]
    fn neg_zero_is_canonicalised() {
        let t = HotTensor::from_f64(&[-0.0, 1.0]).value.unwrap();
        assert_eq!(t.exact_point_view().unwrap()[0].to_bits(), 0);
    }

    #[test]
    fn lazy_fold_forced_beyond_64() {
        let three = HotScalar::from_exact(&BigRat::from_i64(3), &BigRat::zero(), phase_index(1, 0) as u8).unwrap();
        assert_eq!(three.h, 1.0);
        let mut lz = HotLazy::from_scalar(&three).unwrap();
        for _ in 0..99 {
            lz.mul_assign(&three);
        }
        assert!(lz.b.abs() <= LAZY_LIMIT);
        let s = lz.finish();
        let (c, r) = s.to_exact().unwrap();
        let exact = BigRat::pow235(0, 100, 0);
        assert!((exact - c).abs() <= r);
    }

    #[test]
    fn candidate_view_rejects_nan_and_certifies() {
        let mut t = HotTensor::from_f64(&[0.1, 0.2, 0.3]).value.unwrap();
        let exact = BigRat::from_f64(0.1).unwrap() + BigRat::from_f64(0.2).unwrap() + BigRat::from_f64(0.3).unwrap();
        {
            let v = t.candidate_view();
            assert_eq!(v.certify_dot(&[1.0, 1.0, 1.0], f64::NAN).status, RPsiStatus::InvalidInput);
            let c = v.certify_dot(&[1.0, 1.0, 1.0], 0.6).value.unwrap();
            assert!((&exact - &BigRat::from_f64(0.6).unwrap()).abs() <= BigRat::from_f64(c.r).unwrap());
        }
        let mut other = HotTensor::from_f64(&[1.0]).value.unwrap();
        let (b2, f2) = other.begin_async();
        let (borrow, fence) = t.begin_async();
        assert_eq!(borrow.as_slice(), &[0.1, 0.2, 0.3]);
        assert!(borrow.certify_dot(&[1.0, 1.0, 1.0], 0.6).is_ok());
        f2.signal();
        // a foreign token never releases this borrow, nor does an unsignalled one
        let borrow = borrow.wait(&f2).unwrap_err();
        let borrow = borrow.wait(&fence).unwrap_err();
        fence.signal();
        assert!(borrow.wait(&fence).is_ok());
        assert!(b2.wait(&f2).is_ok());
        assert_eq!(t.set(0, HotScalar::point(5.0).unwrap()), RPsiStatus::Ok); // mutable again
    }

    #[cfg(feature = "std")]
    #[test]
    fn async_borrow_drop_waits_for_the_fence() {
        let mut t = HotTensor::from_f64(&[1.0, 2.0]).value.unwrap();
        let (borrow, fence) = t.begin_async();
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(20));
                fence.signal();
            });
            drop(borrow); // must block until the device thread signalled
            assert!(fence.is_complete());
        });
    }

    #[test]
    fn invalid_states_are_rejected_without_panics() {
        assert!(HotScalar::new(1.0, 0.0, 0.0, 100, Provenance::Exact).is_none());
        assert!(HotScalar::new(1.0, 0.0, -1.0, 0, Provenance::Exact).is_none());
        assert!(HotScalar::new(f64::NAN, 0.0, 0.0, 0, Provenance::Exact).is_none());
        assert!(HotScalar::new(9.0, 9.0, 9.0, PHASE_ENTIRE, Provenance::Exact).unwrap().is_entire());
        let ok = HotScalar::new(-0.0, 0.0, 0.5, 3, Provenance::InputDominated).unwrap();
        assert_eq!((ok.h().to_bits(), ok.radius(), ok.phase()), (0, 0.5, 3));
        // even a forged invalid value (crate-internal only) cannot panic
        let bad = HotScalar { h: 1.0, lo: 0.0, r: 0.0, phase: 100, prov: Provenance::Exact };
        let two = HotScalar::point(2.0).unwrap();
        assert!(bad.mul(&two).is_entire() && two.mul(&bad).is_entire());
        assert!(bad.add(&two).is_entire());
        assert!(HotLazy::from_scalar(&bad).is_none());
        let mut t = HotTensor::zeros(2);
        assert_eq!(t.set(0, bad), RPsiStatus::InvalidInput);
        assert_eq!(t.is_pure_block(0), Some(true));
        assert_eq!(t.is_pure_block(1), None);
    }

    #[test]
    fn lazy_chain_absorbs_stream_c_residual() {
        // 1 + 2^-60 needs a Stream-C residual; the lazy chain must stay finite
        let c = BigRat::one() + BigRat::pow2(-60);
        let s = HotScalar::from_exact(&c, &BigRat::zero(), 0).unwrap();
        assert!(s.lo() != 0.0);
        let mut lz = HotLazy::from_scalar(&HotScalar::point(3.0).unwrap()).unwrap();
        lz.mul_assign(&s);
        assert!(!lz.is_entire());
        let out = lz.finish();
        let exact = BigRat::from_i64(3) * &c;
        assert!(out.is_finite() && ball_contains(&out, &exact, &BigRat::zero()));
        // also through a non-trivial phase
        let p = phase_index(2, -1) as u8;
        let s2 = HotScalar::from_exact(&(BigRat::ratio(7, 3).unwrap() + BigRat::pow2(-70)), &BigRat::pow2(-90), p).unwrap();
        let (c2, r2) = s2.to_exact().unwrap();
        let lz2 = HotLazy::from_scalar(&s2).unwrap();
        assert!(ball_contains(&lz2.finish(), &c2, &r2));
    }

    #[test]
    fn dot_mixed_phases_and_residuals_is_exact() {
        // elements with Stream-C residuals and non-zero phases on both sides
        // radius-0 elements given directly as (h, lo, phase): the dot product is
        // then an exact point, independent of any input rounding
        let p1 = phase_index(1, 0) as u8;
        let p2 = phase_index(0, -2) as u8;
        let p3 = phase_index(-2, -1) as u8;
        let xs = [(0.75, 2f64.powi(-80), p1), (-11.0, 0.0, p2), (13.0, 2f64.powi(-75), p3), (5.0, 0.0, 0)];
        let ys = [(1.5, -(2f64.powi(-70)), p2), (0.375, 0.0, p3), (-7.0, 2f64.powi(-66), p1), (0.25, 2f64.powi(-90), p3)];
        let mut x = HotTensor::zeros(xs.len());
        let mut y = HotTensor::zeros(xs.len());
        let mut exact = BigRat::zero();
        for i in 0..xs.len() {
            let a = HotScalar::new(xs[i].0, xs[i].1, 0.0, xs[i].2, Provenance::Exact).unwrap();
            let b = HotScalar::new(ys[i].0, ys[i].1, 0.0, ys[i].2, Provenance::Exact).unwrap();
            exact = exact + a.to_exact().unwrap().0 * b.to_exact().unwrap().0;
            assert_eq!(x.set(i, a), RPsiStatus::Ok);
            assert_eq!(y.set(i, b), RPsiStatus::Ok);
        }
        let ball = x.dot(&y).value.unwrap();
        // the accumulated sum is exact, so the result is the pack of the exact point
        assert_eq!(ball, pack(&exact, &exact).value.unwrap());
        // an Empty lane is found through the special counter
        x.set(2, HotScalar::empty());
        assert_eq!(x.dot(&y).value.unwrap().kind, ValueKind::Empty);
        x.set(2, HotScalar::point(1.0).unwrap());
        assert_eq!(x.dot(&y).value.unwrap().kind, ValueKind::Finite);
    }
}
