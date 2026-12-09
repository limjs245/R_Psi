//! 결정론적 `pack(L, U)` — 순수 정수 3-후보군 탐색 (spec §3.2, Rust spec §5).
//!
//! **Theorem 1.** For exact rational endpoints `L <= U` the returned ball satisfies
//! `c - r <= L <= U <= c + r`, because `r >= z = max(c - L, U - c)` in every branch.
//! Only integer arithmetic is used, so results are bit-identical on every CPU.
//!
//! ### Implementation note (candidate C, lower range)
//! The spec's candidate C centres `|m| / 3^b 5^d` on `2^clamp4096(e_mag)`. For
//! `e_mag < -4096` this lands at `2^-4096`, where `a = floor(log2) - 112` would be
//! `-4208` and is clamped, losing all 113 bits (e.g. `m = 1/(5^2000 + 1)` of test T2
//! would come back as `0`). Candidate C is therefore evaluated as specified **and**
//! once more against the window that keeps `a` in range,
//! `e in [-4096 + 112 + 2, 4096 + 112 - 2]`. Adding candidates never weakens the
//! lexicographic choice, so all spec guarantees are preserved.
//!
//! ### Cost (review M4(b), M4(d), L16)
//! The result is **bit-identical** to the direct transcription of the spec
//! (kept as `pack_reference` in the tests), but computed without gcds:
//! * every representable centre satisfies `|c| < 2^20212`
//!   (`n < 2^113`, `2^4096 3^4096 5^4096 < 2^20099`), so an endpoint with
//!   `|·| >= 2^(T_MAX+2)` forces `z > 2^(T_MAX+1)`: `Entire`, whatever `c`;
//! * endpoints all below `2^T_MIN` (and not both 0) force the zero centre
//!   (any non-zero centre is `>= 2^-20100` away) and `t = T_MIN`;
//! * within one phase `(b, d)` all 13 candidates share `g = 2^a 3^b 5^d`, so
//!   the key `(dist, |c|)` reduces to `(|P - jQ|, j)` with
//!   `|m|/g = P/Q` as an unreduced integer fraction; across phases the
//!   distances `|P - jQ| / (D·gd)` share `D` and are compared by
//!   cross-multiplication (equal keys mean equal values, hence the same
//!   canonical record);
//! * `z`, the radius code and the diagnostics use unreduced fractions.

use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::bigint::{BigInt, BigRat};
use crate::cold::{ColdRecord, EXP_LIMIT, T_MAX, T_MIN, T_ZERO};
use crate::status::{flags, DiagInfo, Provenance, RPsiOutcome, RPsiStatus, ValueKind};

pub const L5: i64 = 2_321_928_095;
pub const L3: i64 = 1_584_962_501;
pub const SL: i64 = 1_000_000_000;
/// Default relative precision target (bits) used for `DiagInfo::precision_met`.
pub const DEFAULT_REL_BITS: u32 = 53;
const N_MAX: u128 = (1u128 << 113) - 1;
/// `|x| >= 2^ENTIRE_LOG2` at an endpoint ⇒ `pack` returns `Entire`.
pub(crate) const ENTIRE_LOG2: i64 = T_MAX as i64 + 2;

pub fn clamp4096(z: i64) -> i64 {
    z.clamp(-EXP_LIMIT, EXP_LIMIT)
}

/// `round(n / d)` with ties to even, `d > 0`.
pub fn div_round_i64(n: i64, d: i64) -> i64 {
    let (n, d) = (n as i128, d as i128);
    let q = n.div_euclid(d);
    let r = n.rem_euclid(d);
    let q = match (2 * r).cmp(&d) {
        Ordering::Less => q,
        Ordering::Greater => q + 1,
        Ordering::Equal => {
            if q % 2 == 0 {
                q
            } else {
                q + 1
            }
        }
    };
    q as i64
}

/// Candidate-C phase for an excess binary magnitude `delta` (pure integer).
fn phase_c(delta: i64) -> (i64, i64) {
    let d_star = clamp4096(div_round_i64(delta * SL, L5));
    let b_star = clamp4096(div_round_i64(delta * SL - d_star * L5, L3));
    (b_star, d_star)
}

/// Normalise `sign · j · 2^a 3^b 5^d` into a record, if representable.
pub(crate) fn normalise(sign: u8, mut j: u128, mut a: i64, mut b: i64, mut d: i64) -> Option<ColdRecord> {
    if j == 0 {
        return Some(ColdRecord::zero());
    }
    let tz = j.trailing_zeros();
    j >>= tz;
    a += tz as i64;
    while j.is_multiple_of(3) {
        j /= 3;
        b += 1;
    }
    while j.is_multiple_of(5) {
        j /= 5;
        d += 1;
    }
    if a.abs() > EXP_LIMIT || b.abs() > EXP_LIMIT || d.abs() > EXP_LIMIT || j > N_MAX {
        return None;
    }
    Some(ColdRecord {
        kind: ValueKind::Finite,
        sign,
        a: a as i16,
        b: b as i16,
        d: d as i16,
        n_abs: j,
        t: T_ZERO,
        h: 0,
    })
}

// ───────────────────────── unreduced integer fractions ─────────────────────────

/// `floor(log2(n / d))` for `n, d > 0` (value based: reduction is irrelevant).
fn floor_log2_frac(n: &BigInt, d: &BigInt) -> i64 {
    let e = n.bit_length() as i64 - d.bit_length() as i64;
    let ok = if e >= 0 { *n >= d.shl_bits(e as u64) } else { n.shl_bits(e.unsigned_abs()) >= *d };
    if ok {
        e
    } else {
        e - 1
    }
}

/// `x - y` as an unreduced fraction `(num, den > 0)`.
fn frac_sub(x: &BigRat, y: &BigRat) -> (BigInt, BigInt) {
    let (xn, xd, yn, yd) = (x.numer(), x.denom(), y.numer(), y.denom());
    if xd == yd {
        (xn - yn, xd.clone())
    } else {
        (xn * yd - yn * xd, xd * yd)
    }
}

/// `a/b <=> c/d` for positive denominators.
fn frac_cmp(a: &BigInt, b: &BigInt, c: &BigInt, d: &BigInt) -> Ordering {
    if b == d {
        a.cmp(c)
    } else {
        (a * d).cmp(&(c * b))
    }
}

/// `3^max(b,0) 5^max(d,0)` and `3^max(-b,0) 5^max(-d,0)`.
fn pow35_parts(b: i64, d: i64) -> (BigInt, BigInt) {
    let p3 = BigInt::from_u64(3).pow(b.unsigned_abs() as u32);
    let p5 = BigInt::from_u64(5).pow(d.unsigned_abs() as u32);
    let (mut sn, mut sd) = (BigInt::one(), BigInt::one());
    if b >= 0 {
        sn = sn * p3;
    } else {
        sd = sd * p3;
    }
    if d >= 0 {
        sn = sn * p5;
    } else {
        sd = sd * p5;
    }
    (sn, sd)
}

/// Best candidate of one phase: `dist = r / (D·gd)`, `|c| = j·gn / gd`.
struct PhaseBest {
    r: BigInt,
    gn: BigInt,
    gd: BigInt,
    j: u128,
    rec: ColdRecord,
}

impl PhaseBest {
    /// Lexicographic `(dist, |c|)`; the sign is common to all candidates.
    fn key_cmp(&self, o: &PhaseBest) -> Ordering {
        frac_cmp(&self.r, &self.gd, &o.r, &o.gd).then_with(|| {
            let lhs = BigInt::from_u128(self.j) * &self.gn;
            let rhs = BigInt::from_u128(o.j) * &o.gn;
            frac_cmp(&lhs, &self.gd, &rhs, &o.gd)
        })
    }
}

/// The 13 neighbours `j in [k-6, k+6]` of phase `(b, d)`, reduced to the best
/// representable one by the integer key `(|P - jQ|, j)`.
fn phase_best(nn: &BigInt, dd: &BigInt, sign: u8, b: i64, d: i64) -> Option<PhaseBest> {
    phase_best_impl(nn, dd, sign, b, d, true)
}

/// [`phase_best`]; `closed_form = false` forces the explicit window scan.
fn phase_best_impl(nn: &BigInt, dd: &BigInt, sign: u8, b: i64, d: i64, closed_form: bool) -> Option<PhaseBest> {
    let (sn, sd) = pow35_parts(b, d);
    // q = |m| / 3^b 5^d
    let fl = floor_log2_frac(&(nn * &sd), &(dd * &sn));
    let a = clamp4096(fl - 112);
    let (gn, gd) = if a >= 0 { (sn.shl_bits(a as u64), sd) } else { (sn, sd.shl_bits(a.unsigned_abs())) };
    // ratio = |m| / g = P / Q
    let p = nn * &gd;
    let q = dd * &gn;
    let (f, rem) = p.div_rem_trunc(&q)?;
    let kb = match rem.shl_bits(1).cmp(&q) {
        Ordering::Less => f.clone(),
        Ordering::Greater => &f + &BigInt::one(),
        Ordering::Equal if f.is_odd() => &f + &BigInt::one(),
        Ordering::Equal => f.clone(),
    };
    let n_max = BigInt::from_u128(N_MAX);
    let k: u128 = if kb > n_max { N_MAX } else { kb.to_u128().unwrap_or(0) };
    let lo = core::cmp::max(1, k.saturating_sub(6));
    let hi = core::cmp::min(N_MAX, k.saturating_add(6));
    if closed_form && a <= EXP_LIMIT - 112 && b <= EXP_LIMIT - 71 && d <= EXP_LIMIT - 48 {
        // Closed form of the scan below (review P2). Every j in [1, N_MAX]
        // normalises here: j < 2^113 has at most 112 factors 2, 71 factors 3
        // and 48 factors 5, and a, b, d >= -4096 already. The key |P - jQ| is
        // V-shaped in j with slope ±Q, so the scan's winner (smallest key,
        // ties → smaller j) is the nearest integer to P/Q with ties down,
        // i.e. f or f + 1, clamped to the window (strictly monotone outside).
        let jb = if rem.shl_bits(1) > q { f + BigInt::one() } else { f };
        let jstar = if jb > n_max { N_MAX + 1 } else { jb.to_u128().unwrap_or(0) };
        let j = jstar.clamp(lo, hi);
        let rec = normalise(sign, j, a, b, d)?;
        let r = (&p - &(&q * &BigInt::from_u128(j))).abs();
        return Some(PhaseBest { r, gn, gd, j, rec });
    }
    let mut rj = &p - &(&q * &BigInt::from_u128(lo)); // P - jQ
    let mut best: Option<(BigInt, u128, ColdRecord)> = None;
    let mut j = lo;
    while j <= hi {
        if let Some(rec) = normalise(sign, j, a, b, d) {
            let r = rj.abs();
            // ascending j: strict `<` keeps the smaller |c| on distance ties
            if best.as_ref().is_none_or(|(br, _, _)| r < *br) {
                best = Some((r, j, rec));
            }
        }
        rj = rj - &q;
        j += 1;
    }
    best.map(|(r, j, rec)| PhaseBest { r, gn, gd, j, rec })
}

/// The candidate phases A, B, C (and the window-corrected C) of `m`.
fn candidate_phases(m: &BigRat) -> Vec<(i64, i64)> {
    let mut phases: Vec<(i64, i64)> = Vec::with_capacity(5);
    let push = |p: (i64, i64), v: &mut Vec<(i64, i64)>| {
        if !v.contains(&p) {
            v.push(p);
        }
    };
    push((0, 0), &mut phases); // A
    let v3 = m.valuation(3).unwrap_or(0);
    let v5 = m.valuation(5).unwrap_or(0);
    push((clamp4096(v3), clamp4096(v5)), &mut phases); // B
    let e_mag = m.floor_log2_abs().unwrap_or(0);
    if e_mag != clamp4096(e_mag) {
        push(phase_c(e_mag - clamp4096(e_mag)), &mut phases); // C (spec)
        if e_mag.abs() > 16_003 {
            let x = if e_mag > 0 { EXP_LIMIT } else { -EXP_LIMIT };
            push((x, x), &mut phases);
        }
    }
    let (wlo, whi) = (-EXP_LIMIT + 112 + 2, EXP_LIMIT + 112 - 2);
    if e_mag < wlo || e_mag > whi {
        push(phase_c(e_mag - e_mag.clamp(wlo, whi)), &mut phases); // C (window-corrected)
    }
    phases
}

/// Step 2: deterministic best representable centre for a non-representable `m != 0`.
pub fn choose_center(m: &BigRat) -> (ColdRecord, BigRat) {
    let sign = if m.is_negative() { 1u8 } else { 0u8 };
    let nn = m.numer().abs();
    let dd = m.denom().clone();
    // the zero candidate: dist = |m| = N / D
    let mut best = PhaseBest { r: nn.clone(), gn: BigInt::one(), gd: BigInt::one(), j: 0, rec: ColdRecord::zero() };
    for (b, d) in candidate_phases(m) {
        if let Some(c) = phase_best(&nn, &dd, sign, b, d) {
            if c.key_cmp(&best) == Ordering::Less {
                best = c;
            }
        }
    }
    let c = best.rec.center().unwrap_or_default();
    (best.rec, c)
}

/// Step 3 on an unreduced fraction `z = zn / zd >= 0`: outward radius encoding
/// `(t, H, floored)`. `None` ⇒ `t > 30000` (Entire).
fn encode_radius_frac(zn: &BigInt, zd: &BigInt) -> Option<(i16, u32, bool)> {
    if zn.is_zero() {
        return Some((T_ZERO, 0, false));
    }
    let t = floor_log2_frac(zn, zd);
    if t < T_MIN as i64 {
        return Some((T_MIN, 1u32 << 31, true));
    }
    if t > T_MAX as i64 {
        return None;
    }
    // H = ceil(z · 2^(31 - t)) in (2^31, 2^32]
    let hq = if t <= 31 { zn.shl_bits((31 - t) as u64).div_ceil(zd) } else { zn.div_ceil(&zd.shl_bits((t - 31) as u64)) };
    let mut h = hq.and_then(|x| x.to_u64()).unwrap_or(u64::MAX);
    let mut t = t;
    if h >= (1u64 << 32) {
        t += 1;
        h = 1 << 31;
    }
    if t > T_MAX as i64 {
        return None;
    }
    Some((t as i16, h as u32, false))
}

/// Step 3: outward radius encoding `(t, H, floored)`. `None` ⇒ `t > 30000` (Entire).
pub fn encode_radius(z: &BigRat) -> Option<(i16, u32, bool)> {
    encode_radius_frac(&z.numer().abs(), z.denom())
}

/// Relative precision predicate (Rust spec §2.1): `r == 0`, or `|c| > r` and
/// `2^s r <= |c| - r`. For `r > 0` this is `r (2^s + 1) <= |c|`, decided by
/// one cross-multiplication.
pub fn rel_precision_met(c: &BigRat, r: &BigRat, s: u32) -> bool {
    if r.is_zero() {
        return true;
    }
    if r.is_negative() {
        let ac = c.abs();
        return ac > *r && r.mul_pow2(s as i64) <= &ac - r;
    }
    let lhs = (r.numer() * &(BigInt::pow2(s as u64) + BigInt::one())) * c.denom();
    let rhs = c.numer().abs() * r.denom();
    lhs <= rhs
}

fn entire_overflow() -> RPsiOutcome<ColdRecord> {
    RPsiOutcome::ok(ColdRecord::entire(), DiagInfo::new(Provenance::RangeWidened, false, flags::OVERFLOW | flags::INEXACT))
}

/// Result for `0 < max(|L|, |U|) < 2^T_MIN`: zero centre, `r = 2^T_MIN`.
fn tiny_ball(l: &BigRat, u: &BigRat) -> RPsiOutcome<ColdRecord> {
    let mut rec = ColdRecord::zero();
    rec.t = T_MIN;
    rec.h = 1u32 << 31;
    // InputDominated iff the half width w satisfies w > 0 and 2w >= r = 2^T_MIN
    let input = l != u && {
        let (wn, wd) = frac_sub(u, l);
        frac_cmp(&wn, &wd, &BigInt::one(), &BigInt::pow2(T_MIN.unsigned_abs() as u64)) != Ordering::Less
    };
    let prov = if input { Provenance::InputDominated } else { Provenance::RoundingDominated };
    RPsiOutcome::ok(rec, DiagInfo::new(prov, false, flags::INEXACT | flags::UNDERFLOW))
}

/// `pack(L, U)` for a decimal literal whose magnitude bounds alone decide the
/// result (`2^lo_e9/1e9 <= |x| < 2^hi_e9/1e9`); `None` when the exact value is
/// needed. Bit-identical to `pack(x, x)` (review M4(d)).
pub(crate) fn pack_by_magnitude_e9(lo_e9: i64, hi_e9: i64) -> Option<RPsiOutcome<ColdRecord>> {
    if lo_e9 >= ENTIRE_LOG2 * 1_000_000_000 {
        return Some(entire_overflow());
    }
    if hi_e9 <= T_MIN as i64 * 1_000_000_000 {
        let x = BigRat::zero();
        return Some(tiny_ball(&x, &x)); // a point: RoundingDominated
    }
    None
}

/// `pack(L, U)`: smallest-key representable ball enclosing `[L, U]`.
pub fn pack(l: &BigRat, u: &BigRat) -> RPsiOutcome<ColdRecord> {
    if l > u {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    // magnitude shortcuts (see module docs); `None` < `Some` for zero endpoints
    if let Some(e) = core::cmp::max(l.floor_log2_abs(), u.floor_log2_abs()) {
        if e >= ENTIRE_LOG2 {
            return entire_overflow();
        }
        if e < T_MIN as i64 {
            return tiny_ball(l, u);
        }
    }
    let m = if l == u { l.clone() } else { (l + u).mul_pow2(-1) };
    let (mut rec, c) = match ColdRecord::from_exact(&m) {
        Some(r) => (r, m),
        None => choose_center(&m),
    };
    // z = max(c - L, U - c), unreduced (for L = U it is |c - L|: one
    // difference instead of two plus a cross-multiplied comparison)
    let (zn, zd) = if l == u {
        let (an, ad) = frac_sub(&c, l);
        (an.abs(), ad)
    } else {
        let (an, ad) = frac_sub(&c, l);
        let (bn, bd) = frac_sub(u, &c);
        if frac_cmp(&an, &ad, &bn, &bd) != Ordering::Less {
            (an, ad)
        } else {
            (bn, bd)
        }
    };
    match encode_radius_frac(&zn, &zd) {
        None => entire_overflow(),
        Some((t, h, under)) => {
            rec.t = t;
            rec.h = h;
            let mut diag = DiagInfo::exact();
            if h != 0 {
                let r = rec.radius().unwrap_or_default();
                diag.flags |= flags::INEXACT;
                if under {
                    diag.flags |= flags::UNDERFLOW;
                }
                // half width w: InputDominated iff w > 0 and w >= r - w, i.e. U - L >= r
                let input = l != u && {
                    let (wn, wd) = frac_sub(u, l);
                    frac_cmp(&wn, &wd, r.numer(), r.denom()) != Ordering::Less
                };
                diag.provenance = if input { Provenance::InputDominated } else { Provenance::RoundingDominated };
                diag.precision_met = rel_precision_met(&c, &r, DEFAULT_REL_BITS);
            }
            RPsiOutcome::ok(rec, diag)
        }
    }
}

/// `pack(x, x)`.
pub fn pack_point(x: &BigRat) -> RPsiOutcome<ColdRecord> {
    pack(x, x)
}

#[cfg(test)]
pub(crate) mod reference {
    //! Direct transcription of the spec (the pre-M4 implementation): every
    //! candidate as a reduced `BigRat`. Kept to prove bit-identity.
    use super::*;

    struct Cand {
        dist: BigRat,
        absc: BigRat,
        c: BigRat,
        rec: ColdRecord,
    }

    impl Cand {
        fn key_cmp(&self, o: &Cand) -> Ordering {
            self.dist.cmp(&o.dist).then_with(|| self.absc.cmp(&o.absc)).then_with(|| self.c.cmp(&o.c))
        }
    }

    fn phase_candidates(m: &BigRat, b: i64, d: i64, out: &mut Vec<Cand>) {
        let sign = if m.is_negative() { 1u8 } else { 0u8 };
        let am = m.abs();
        let s = BigRat::pow235(0, b, d);
        let Some(q) = am.checked_div(&s) else { return };
        let Some(fl) = q.floor_log2_abs() else { return };
        let a = clamp4096(fl - 112);
        let g = s.mul_pow2(a);
        let ratio = q.mul_pow2(-a);
        let kb = ratio.round_half_even();
        let k: u128 = if kb > BigInt::from_u128(N_MAX) { N_MAX } else { kb.to_u128().unwrap_or(0) };
        let lo = core::cmp::max(1, k.saturating_sub(6));
        let hi = core::cmp::min(N_MAX, k.saturating_add(6));
        let mut j = lo;
        while j <= hi {
            if let Some(rec) = normalise(sign, j, a, b, d) {
                let jr = BigRat::from_int(BigInt::from_u128(j));
                let dist = (&ratio - &jr).abs() * &g;
                let absc = &jr * &g;
                let c = if sign == 1 { absc.negated() } else { absc.clone() };
                out.push(Cand { dist, absc, c, rec });
            }
            j += 1;
        }
    }

    pub(crate) fn choose_center_reference(m: &BigRat) -> (ColdRecord, BigRat) {
        let mut cands: Vec<Cand> = Vec::new();
        cands.push(Cand { dist: m.abs(), absc: BigRat::zero(), c: BigRat::zero(), rec: ColdRecord::zero() });
        for (b, d) in candidate_phases(m) {
            phase_candidates(m, b, d, &mut cands);
        }
        let mut best = 0;
        for i in 1..cands.len() {
            if cands[i].key_cmp(&cands[best]) == Ordering::Less {
                best = i;
            }
        }
        let c = cands.swap_remove(best);
        (c.rec, c.c)
    }

    fn encode_radius_reference(z: &BigRat) -> Option<(i16, u32, bool)> {
        if z.is_zero() {
            return Some((T_ZERO, 0, false));
        }
        let t = z.floor_log2_abs().unwrap_or(0);
        if t < T_MIN as i64 {
            return Some((T_MIN, 1u32 << 31, true));
        }
        let hq = z.mul_pow2(31 - t).ceil();
        let mut h = hq.to_u64().unwrap_or(u64::MAX);
        let mut t = t;
        if h >= (1u64 << 32) {
            t += 1;
            h = 1 << 31;
        }
        if t > T_MAX as i64 {
            return None;
        }
        Some((t as i16, h as u32, false))
    }

    pub(crate) fn pack_reference(l: &BigRat, u: &BigRat) -> RPsiOutcome<ColdRecord> {
        if l > u {
            return RPsiOutcome::fail(RPsiStatus::InvalidInput);
        }
        let m = (l + u).mul_pow2(-1);
        let (mut rec, c) = match ColdRecord::from_exact(&m) {
            Some(r) => (r, m.clone()),
            None => choose_center_reference(&m),
        };
        let z = BigRat::max_of(&(&c - l), &(u - &c));
        match encode_radius_reference(&z) {
            None => entire_overflow(),
            Some((t, h, under)) => {
                rec.t = t;
                rec.h = h;
                let mut diag = DiagInfo::exact();
                if h != 0 {
                    let r = rec.radius().unwrap_or_default();
                    let half_width = (u - l).mul_pow2(-1);
                    diag.flags |= flags::INEXACT;
                    if under {
                        diag.flags |= flags::UNDERFLOW;
                    }
                    diag.provenance = if !half_width.is_zero() && half_width >= &r - &half_width {
                        Provenance::InputDominated
                    } else {
                        Provenance::RoundingDominated
                    };
                    let ac = c.abs();
                    diag.precision_met = ac > r && r.mul_pow2(DEFAULT_REL_BITS as i64) <= &ac - &r;
                }
                RPsiOutcome::ok(rec, diag)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::reference::{choose_center_reference, pack_reference};
    use super::*;

    /// Review P2: the closed form of the 13-candidate window picks the
    /// candidate the explicit scan picks (same key, same tie rule).
    #[test]
    fn phase_window_closed_form_matches_scan() {
        let mut s = 0x6A09_E667_F3BC_C909u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut checked = 0;
        for round in 0..3000u32 {
            let nb = 1 + next() % 300;
            let db = 1 + next() % 200;
            let words = |bits: u64, r: &mut dyn FnMut() -> u64| -> BigInt {
                let mut v = BigInt::zero();
                for _ in 0..bits.div_ceil(64) {
                    v = v.shl_bits(64) + BigInt::from_u64(r());
                }
                v.shr_trunc(64 * bits.div_ceil(64) - bits) + BigInt::one()
            };
            let nn = words(nb, &mut next);
            // exact halves and integers exercise the tie rule
            let dd = match round % 5 {
                0 => BigInt::from_u64(2),
                1 => BigInt::one(),
                _ => words(db, &mut next),
            };
            let (b, d) = ((next() % 21) as i64 - 10, (next() % 21) as i64 - 10);
            let sign = (round & 1) as u8;
            let fast = phase_best_impl(&nn, &dd, sign, b, d, true);
            let scan = phase_best_impl(&nn, &dd, sign, b, d, false);
            match (fast, scan) {
                (Some(f), Some(c)) => {
                    assert_eq!((f.j, f.rec, &f.r, &f.gn, &f.gd), (c.j, c.rec, &c.r, &c.gn, &c.gd), "round {round}");
                    checked += 1;
                }
                (f, c) => assert_eq!(f.is_some(), c.is_some(), "round {round}"),
            }
        }
        assert!(checked > 2000);
    }

    #[test]
    fn exact_and_inexact() {
        let x = BigRat::ratio(3, 10).unwrap();
        let o = pack_point(&x);
        assert_eq!(o.value.unwrap(), ColdRecord::from_exact(&x).unwrap());
        let s = BigRat::ratio(1, 7).unwrap();
        let r = pack_point(&s).value.unwrap();
        let (lo, hi) = r.endpoints().unwrap();
        assert!(lo <= s && s <= hi && r.h != 0);
        assert!(pack(&BigRat::one(), &BigRat::zero()).status == RPsiStatus::InvalidInput);
    }

    #[test]
    fn huge_radius_is_entire() {
        let big = BigRat::pow2(30_005);
        let o = pack(&big.negated(), &big);
        assert_eq!(o.value.unwrap().kind, ValueKind::Entire);
        assert_eq!(o.diag.provenance, Provenance::RangeWidened);
    }

    /// Deterministic stream of awkward rationals: {2,3,5}-heavy, huge, tiny,
    /// near-representable, near the magnitude shortcut thresholds.
    fn sample(seed: &mut u64) -> BigRat {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        };
        let num = BigInt::from_u128(((next() as u128) << 64 | next() as u128) >> (next() % 120)) + BigInt::one();
        let den = BigInt::from_u64((next() >> (next() % 60)) | 1);
        let a = (next() % 40_000) as i64 - 20_000;
        let b = (next() % 6_000) as i64 - 3_000;
        let d = (next() % 6_000) as i64 - 3_000;
        let scale = match next() % 6 {
            0 => BigRat::pow235(a, b, d),
            1 => BigRat::pow235(a / 4, 0, 0),
            2 => BigRat::pow2(if next() % 2 == 0 { T_MAX as i64 + (next() % 5) as i64 - 2 } else { T_MIN as i64 + (next() % 5) as i64 - 3 }),
            3 => BigRat::pow235(0, b, -b),
            _ => BigRat::one(),
        };
        let x = BigRat::new(num, den).unwrap() * scale;
        if next() % 3 == 0 {
            x.negated()
        } else {
            x
        }
    }

    #[test]
    fn integer_pack_is_bit_identical_to_reference() {
        let mut seed = 0x0123_4567_89AB_CDEFu64;
        // the reference path is the old BigRat implementation: ~0.3 s per case
        // unoptimised, so debug builds sample fewer cases (release runs all)
        let rounds = if cfg!(debug_assertions) { 25 } else { 300 };
        for i in 0..rounds {
            let x = sample(&mut seed);
            let y = sample(&mut seed);
            let (l, u) = if x <= y { (x, y) } else { (y, x) };
            for (lo, hi) in [(&l, &l), (&l, &u)] {
                let new = pack(lo, hi);
                let old = pack_reference(lo, hi);
                assert_eq!((new.status, new.value, new.diag), (old.status, old.value, old.diag), "case {i}: [{lo:?}, {hi:?}]");
            }
            if !l.is_zero() && ColdRecord::from_exact(&l).is_none() {
                assert_eq!(choose_center(&l), choose_center_reference(&l), "centre {i}");
            }
        }
        // spec probes: 1/7, 1/3 ± ε, T2 extremes, shortcut boundaries
        let probes = [
            BigRat::ratio(1, 7).unwrap(),
            BigRat::ratio(1, 3).unwrap() + BigRat::pow2(-500),
            BigRat::one().checked_div(&BigRat::from_int(BigInt::from_u64(5).pow(2000) + BigInt::one())).unwrap(),
            BigRat::pow2(ENTIRE_LOG2) - BigRat::one(),
            BigRat::pow2(ENTIRE_LOG2),
            BigRat::pow2(T_MIN as i64),
            BigRat::pow2(T_MIN as i64) - BigRat::pow2(T_MIN as i64 - 40),
            BigRat::pow235(0, 4096, 4096) * BigRat::ratio(7, 11).unwrap(),
        ];
        for p in &probes {
            for (lo, hi) in [(p.negated(), p.clone()), (p.clone(), p.clone()), (BigRat::zero(), p.clone())] {
                let new = pack(&lo, &hi);
                let old = pack_reference(&lo, &hi);
                assert_eq!((new.status, new.value, new.diag), (old.status, old.value, old.diag), "probe {p:?}");
            }
        }
    }
}
