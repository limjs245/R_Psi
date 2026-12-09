//! 사칙연산, sqrt, 초월함수, ComplexBall, collapse() (spec §5.1, §6.1–6.2).
//!
//! Cold-profile ball arithmetic: every operation computes the **exact** rational
//! interval image of its inputs and closes it with the deterministic `pack`, so
//! results are bit-identical on every machine.
//!
//! Special-value priority: format check → `Empty` propagation → division / sqrt
//! domain check (`DomainError` / `PartialDomain`) → `Entire` propagation
//! (`Entire * 0 = 0`).

pub mod transc;

use alloc::vec::Vec;

use crate::acc::{collapse_interval, ExactIntAcc};
use crate::bigint::BigRat;
use crate::cold::ColdRecord;
use crate::pack::{pack, rel_precision_met};
use crate::status::{flags, Collapse, DiagInfo, Provenance, RPsiOutcome, RPsiStatus, RoundingMode, TriBool, ValueKind};
use crate::u9::{dot_into, U9Predictor, U9Stats};

type Out = RPsiOutcome<ColdRecord>;

fn ok_special(rec: ColdRecord) -> Out {
    let d = match rec.kind {
        ValueKind::Entire => DiagInfo::new(Provenance::RangeWidened, false, 0),
        _ => DiagInfo::exact(),
    };
    RPsiOutcome::ok(rec, d)
}

fn domain(status: RPsiStatus, extra: u8) -> Out {
    RPsiOutcome::err(status, DiagInfo::new(Provenance::Exact, false, flags::INVALID | extra))
}

// ───────────────────────────── constructors ─────────────────────────────

/// Exact ball of a finite binary64 (NaN/Inf → `InvalidInput`).
pub fn from_f64(x: f64) -> Out {
    match BigRat::from_f64(x) {
        Some(r) => pack(&r, &r),
        None => RPsiOutcome::fail(RPsiStatus::InvalidInput),
    }
}

/// Exact (or tightest enclosing) ball of a rational.
pub fn from_rat(x: &BigRat) -> Out {
    pack(x, x)
}

/// `decimal("0.1")`, `decimal("1e16")`, ...
///
/// Literals whose magnitude alone decides the result (`|x| >= 2^30002` →
/// `Entire`, `0 < |x| < 2^-30000` → zero centre with `r = 2^-30000`) are
/// classified from `(digits, exp10)` without forming `10^|exp10|` (review
/// M4(d)); the outcome is bit-identical to `pack(x, x)`.
pub fn decimal(s: &str) -> Out {
    let Some(parts) = crate::bigint::parse_decimal_parts(s) else {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    };
    if let Some((lo, hi)) = parts.log2_bounds_e9() {
        if let Some(o) = crate::pack::pack_by_magnitude_e9(lo, hi) {
            return o;
        }
    }
    match parts.to_rat() {
        Some(r) => pack(&r, &r),
        None => RPsiOutcome::fail(RPsiStatus::InvalidInput),
    }
}

/// `ratio(p, q) = p / q` (`q == 0` → `DomainError`).
pub fn ratio(p: i64, q: i64) -> Out {
    match BigRat::ratio(p, q) {
        Some(r) => pack(&r, &r),
        None => domain(RPsiStatus::DomainError, flags::DIV_BY_ZERO),
    }
}

/// Ball from an exact interval `[lo, hi]`.
pub fn interval(lo: &BigRat, hi: &BigRat) -> Out {
    pack(lo, hi)
}

// ───────────────────────────── predicates ─────────────────────────────

// Predicates and observations check `is_canonical()` on entry like every
// arithmetic operation (review L13). They have no status channel, so a
// non-canonical record yields the least informative answer: `false` for the
// precision predicates, `Unknown` for the three-valued tests and `Entire`
// ("no information") for `collapse`. For canonical Finite records
// `endpoints()` is always `Some`.

/// Absolute target: `r <= tau` (`false` for a non-canonical record).
pub fn precision_met_abs(x: &ColdRecord, tau: &BigRat) -> bool {
    if !x.is_canonical() {
        return false;
    }
    match x.radius() {
        Some(r) => r <= *tau,
        None => false,
    }
}

/// Relative target: `r == 0`, or `|c| > r` and `2^s r <= |c| - r`
/// (`false` for a non-canonical record).
pub fn precision_met_rel(x: &ColdRecord, s: u32) -> bool {
    if !x.is_canonical() {
        return false;
    }
    match (x.center(), x.radius()) {
        (Some(c), Some(r)) => rel_precision_met(&c, &r, s),
        _ => false,
    }
}

/// Three-valued `a < b` (`Unknown` for a non-canonical operand).
pub fn cmp_lt(a: &ColdRecord, b: &ColdRecord) -> TriBool {
    if !a.is_canonical() || !b.is_canonical() {
        return TriBool::Unknown;
    }
    if a.kind == ValueKind::Empty || b.kind == ValueKind::Empty {
        return TriBool::EmptyInput;
    }
    match (a.endpoints(), b.endpoints()) {
        (Some((_, ah)), Some((bl, _))) if ah < bl => TriBool::True,
        (Some((al, _)), Some((_, bh))) if al >= bh => TriBool::False,
        _ => TriBool::Unknown,
    }
}

/// Three-valued membership `x ∈ B` (`Unknown` for a non-canonical record).
pub fn contains(b: &ColdRecord, x: &BigRat) -> TriBool {
    if !b.is_canonical() {
        return TriBool::Unknown;
    }
    match b.kind {
        ValueKind::Empty => TriBool::EmptyInput,
        ValueKind::Entire => TriBool::True,
        ValueKind::Finite => match b.endpoints() {
            Some((lo, hi)) if lo <= *x && *x <= hi => TriBool::True,
            Some(_) => TriBool::False,
            None => TriBool::Unknown,
        },
    }
}

/// Non-destructive observation of an immutable snapshot (`Entire`, i.e. no
/// information, for a non-canonical record).
pub fn collapse(x: &ColdRecord, mode: RoundingMode) -> Collapse {
    if !x.is_canonical() {
        return Collapse::Entire;
    }
    match x.kind {
        ValueKind::Empty => Collapse::Empty,
        ValueKind::Entire => Collapse::Entire,
        ValueKind::Finite => match x.endpoints() {
            Some((lo, hi)) => collapse_interval(&lo, &hi, mode),
            None => Collapse::Entire,
        },
    }
}

// ───────────────────────────── arithmetic ─────────────────────────────

fn check2(a: &ColdRecord, b: &ColdRecord) -> Option<Out> {
    if !a.is_canonical() || !b.is_canonical() {
        return Some(RPsiOutcome::fail(RPsiStatus::InvalidInput));
    }
    if a.kind == ValueKind::Empty || b.kind == ValueKind::Empty {
        return Some(ok_special(ColdRecord::empty()));
    }
    None
}

fn finish(out: Out, a: &ColdRecord, b: &ColdRecord, cancel_check: bool) -> Out {
    let mut out = out;
    if let Some(v) = &out.value {
        if v.h != 0 && cancel_check && (a.h != 0 || b.h != 0) {
            // result magnitude far below operand magnitudes → cancellation dominated
            if let (Some(c), Some(ca), Some(cb)) = (v.center(), a.center(), b.center()) {
                let scale = ca.abs() + cb.abs();
                if c.abs().mul_pow2(10) < scale {
                    out.diag.provenance = Provenance::CancellationDominated;
                }
            }
        }
    }
    out
}

pub fn neg(a: &ColdRecord) -> Out {
    if !a.is_canonical() {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    let mut r = *a;
    if r.is_finite() && r.n_abs != 0 {
        r.sign ^= 1;
    }
    let d = if r.h == 0 { DiagInfo::exact() } else { DiagInfo::new(Provenance::InputDominated, precision_met_rel(&r, 53), 0) };
    RPsiOutcome::ok(r, d)
}

// ─────────────────────── exact point fast paths (review P2) ───────────────────────

/// Finite point (radius 0)?
fn is_point_rec(x: &ColdRecord) -> bool {
    x.kind == ValueKind::Finite && x.t == crate::cold::T_ZERO
}

/// `3^e` / `5^e` / `2^e` scale factor in `u128`, `None` on overflow.
fn scale235(da: i64, db: i64, dd: i64) -> Option<u128> {
    let p2 = 1u128.checked_shl(u32::try_from(da).ok()?).filter(|_| da < 128)?;
    let p3 = 3u128.checked_pow(u32::try_from(db).ok()?)?;
    let p5 = 5u128.checked_pow(u32::try_from(dd).ok()?)?;
    p2.checked_mul(p3)?.checked_mul(p5)
}

/// `x ± y` of two canonical finite points in `u128`, as the exact canonical
/// record, when the exact sum is representable; `None` otherwise.
///
/// Bit-identity with the general path: there the endpoints are both the
/// exact sum `s`, and a representable `s` lies in `[2^-20099, 2^20212)`, so
/// `pack(s, s)` takes no magnitude shortcut, finds `s` by `from_exact` and
/// encodes radius 0 with `DiagInfo::exact()`; the canonical form
/// (`gcd(n, 30) = 1`) is unique, so `normalise` builds the same record, and
/// `finish` leaves radius-0 results alone.
fn add_points(x: &ColdRecord, y: &ColdRecord, negate_y: bool) -> Option<Out> {
    let ysign = y.sign ^ negate_y as u8;
    if y.n_abs == 0 {
        return Some(RPsiOutcome::ok(*x, DiagInfo::exact()));
    }
    if x.n_abs == 0 {
        let mut r = *y;
        r.sign = ysign;
        return Some(RPsiOutcome::ok(r, DiagInfo::exact()));
    }
    let (a0, b0, d0) = (x.a.min(y.a) as i64, x.b.min(y.b) as i64, x.d.min(y.d) as i64);
    let m1 = x.n_abs.checked_mul(scale235(x.a as i64 - a0, x.b as i64 - b0, x.d as i64 - d0)?)?;
    let m2 = y.n_abs.checked_mul(scale235(y.a as i64 - a0, y.b as i64 - b0, y.d as i64 - d0)?)?;
    let (sign, mag) = if x.sign == ysign {
        (x.sign, m1.checked_add(m2)?)
    } else if m1 >= m2 {
        (x.sign, m1 - m2)
    } else {
        (ysign, m2 - m1)
    };
    let rec = crate::pack::normalise(sign, mag, a0, b0, d0)?;
    Some(RPsiOutcome::ok(rec, DiagInfo::exact()))
}

/// `x · y` of two canonical finite points in `u128` (same argument as
/// [`add_points`]; the general path is `pack(p, p)` of the exact product).
fn mul_points(x: &ColdRecord, y: &ColdRecord) -> Option<Out> {
    if x.n_abs == 0 || y.n_abs == 0 {
        return Some(RPsiOutcome::ok(ColdRecord::zero(), DiagInfo::exact()));
    }
    let n = x.n_abs.checked_mul(y.n_abs)?;
    let (a, b, d) = (x.a as i64 + y.a as i64, x.b as i64 + y.b as i64, x.d as i64 + y.d as i64);
    let rec = crate::pack::normalise(x.sign ^ y.sign, n, a, b, d)?;
    Some(RPsiOutcome::ok(rec, DiagInfo::exact()))
}

pub fn add(a: &ColdRecord, b: &ColdRecord) -> Out {
    if let Some(o) = check2(a, b) {
        return o;
    }
    if a.kind == ValueKind::Entire || b.kind == ValueKind::Entire {
        return ok_special(ColdRecord::entire());
    }
    if is_point_rec(a) && is_point_rec(b) {
        if let Some(o) = add_points(a, b, false) {
            return o;
        }
    }
    let (al, ah) = a.endpoints().unwrap_or_default();
    let (bl, bh) = b.endpoints().unwrap_or_default();
    finish(pack(&(al + bl), &(ah + bh)), a, b, true)
}

pub fn sub(a: &ColdRecord, b: &ColdRecord) -> Out {
    if let Some(o) = check2(a, b) {
        return o;
    }
    if a.kind == ValueKind::Entire || b.kind == ValueKind::Entire {
        return ok_special(ColdRecord::entire());
    }
    if is_point_rec(a) && is_point_rec(b) {
        if let Some(o) = add_points(a, b, true) {
            return o;
        }
    }
    let (al, ah) = a.endpoints().unwrap_or_default();
    let (bl, bh) = b.endpoints().unwrap_or_default();
    finish(pack(&(al - bh), &(ah - bl)), a, b, true)
}

fn hull4(p: [BigRat; 4]) -> (BigRat, BigRat) {
    let mut lo = p[0].clone();
    let mut hi = p[0].clone();
    for x in p.iter().skip(1) {
        if *x < lo {
            lo = x.clone();
        }
        if *x > hi {
            hi = x.clone();
        }
    }
    (lo, hi)
}

pub fn mul(a: &ColdRecord, b: &ColdRecord) -> Out {
    if let Some(o) = check2(a, b) {
        return o;
    }
    if a.kind == ValueKind::Entire || b.kind == ValueKind::Entire {
        return if a.is_zero_point() || b.is_zero_point() {
            ok_special(ColdRecord::zero())
        } else {
            ok_special(ColdRecord::entire())
        };
    }
    if is_point_rec(a) && is_point_rec(b) {
        if let Some(o) = mul_points(a, b) {
            return o;
        }
    }
    let (al, ah) = a.endpoints().unwrap_or_default();
    let (bl, bh) = b.endpoints().unwrap_or_default();
    let (lo, hi) = hull4([&al * &bl, &al * &bh, &ah * &bl, &ah * &bh]);
    pack(&lo, &hi)
}

pub fn div(a: &ColdRecord, b: &ColdRecord) -> Out {
    if let Some(o) = check2(a, b) {
        return o;
    }
    if b.is_zero_point() {
        return domain(RPsiStatus::DomainError, flags::DIV_BY_ZERO);
    }
    if b.kind == ValueKind::Entire {
        return domain(RPsiStatus::PartialDomain, flags::DIV_BY_ZERO);
    }
    let (bl, bh) = b.endpoints().unwrap_or_default();
    if bl.signum() <= 0 && bh.signum() >= 0 {
        return domain(RPsiStatus::PartialDomain, flags::DIV_BY_ZERO);
    }
    if a.kind == ValueKind::Entire {
        return ok_special(ColdRecord::entire());
    }
    let (al, ah) = a.endpoints().unwrap_or_default();
    let (ibl, ibh) = (bh.recip().unwrap_or_default(), bl.recip().unwrap_or_default());
    let (lo, hi) = hull4([&al * &ibl, &al * &ibh, &ah * &ibl, &ah * &ibh]);
    pack(&lo, &hi)
}

pub fn abs(a: &ColdRecord) -> Out {
    if !a.is_canonical() {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    match a.kind {
        ValueKind::Empty => ok_special(ColdRecord::empty()),
        ValueKind::Entire => RPsiOutcome::ok(ColdRecord::entire(), DiagInfo::new(Provenance::RangeWidened, false, 0)),
        ValueKind::Finite => {
            let (l, h) = a.endpoints().unwrap_or_default();
            if l.signum() >= 0 {
                pack(&l, &h)
            } else if h.signum() <= 0 {
                pack(&h.negated(), &l.negated())
            } else {
                pack(&BigRat::zero(), &BigRat::max_of(&l.negated(), &h))
            }
        }
    }
}

/// `sqrt(X)`: `u < 0 → DomainError`, `l < 0 <= u → PartialDomain`,
/// `l >= 0 → [⌊√l⌋, ⌈√u⌉]` (outward-rounded at 140 bits, exact for squares).
pub fn sqrt(a: &ColdRecord) -> Out {
    if !a.is_canonical() {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    match a.kind {
        ValueKind::Empty => ok_special(ColdRecord::empty()),
        ValueKind::Entire => domain(RPsiStatus::PartialDomain, 0),
        ValueKind::Finite => {
            let (l, u) = a.endpoints().unwrap_or_default();
            if u.is_negative() {
                return domain(RPsiStatus::DomainError, 0);
            }
            if l.is_negative() {
                return domain(RPsiStatus::PartialDomain, 0);
            }
            let (lo, _) = transc::sqrt_bounds(&l, 140);
            let (_, hi) = transc::sqrt_bounds(&u, 140);
            pack(&lo, &hi)
        }
    }
}

fn unary_monotone(a: &ColdRecord, f: impl Fn(&BigRat, &BigRat) -> Option<(BigRat, BigRat)>) -> Out {
    let (l, u) = a.endpoints().unwrap_or_default();
    match f(&l, &u) {
        Some((lo, hi)) => pack(&lo, &hi),
        None => RPsiOutcome::ok(ColdRecord::entire(), DiagInfo::new(Provenance::RangeWidened, false, flags::OVERFLOW)),
    }
}

/// `exp(X)` via monotone endpoint evaluation with rigorous tail bounds.
pub fn exp(a: &ColdRecord) -> Out {
    if !a.is_canonical() {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    match a.kind {
        ValueKind::Empty => ok_special(ColdRecord::empty()),
        ValueKind::Entire => {
            // exp(R) = (0, inf): no finite ball
            RPsiOutcome::ok(ColdRecord::entire(), DiagInfo::new(Provenance::RangeWidened, false, 0))
        }
        // increasing: only the lower bound at l and the upper bound at u are needed
        ValueKind::Finite => unary_monotone(a, |l, u| Some((transc::exp_bound(l, false)?, transc::exp_bound(u, true)?))),
    }
}

/// `ln(X)`: `u <= 0 → DomainError`, `l <= 0 < u → PartialDomain`.
pub fn ln(a: &ColdRecord) -> Out {
    if !a.is_canonical() {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    match a.kind {
        ValueKind::Empty => ok_special(ColdRecord::empty()),
        ValueKind::Entire => domain(RPsiStatus::PartialDomain, 0),
        ValueKind::Finite => {
            let (l, u) = a.endpoints().unwrap_or_default();
            if u.signum() <= 0 {
                return domain(RPsiStatus::DomainError, if u.is_zero() { flags::DIV_BY_ZERO } else { 0 });
            }
            if l.signum() <= 0 {
                return domain(RPsiStatus::PartialDomain, 0);
            }
            pack(&transc::ln_bound(&l, false), &transc::ln_bound(&u, true))
        }
    }
}

fn trig(a: &ColdRecord, is_cos: bool) -> Out {
    if !a.is_canonical() {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    match a.kind {
        ValueKind::Empty => ok_special(ColdRecord::empty()),
        ValueKind::Entire => {
            let mut o = pack(&BigRat::from_i64(-1), &BigRat::one());
            o.diag.provenance = Provenance::RangeWidened;
            o
        }
        ValueKind::Finite => {
            let (l, u) = a.endpoints().unwrap_or_default();
            let (lo, hi, widened) = transc::trig_interval(&l, &u, is_cos);
            let mut o = pack(&lo, &hi);
            if widened {
                o.diag.provenance = Provenance::RangeWidened;
            }
            o
        }
    }
}

/// `sin(X)`: π/2 reduction + quadrant extremum inclusion + Taylor tail bounds.
pub fn sin(a: &ColdRecord) -> Out {
    trig(a, false)
}

/// `cos(X)`.
pub fn cos(a: &ColdRecord) -> Out {
    trig(a, true)
}

// ───────────────────────────── dot product ─────────────────────────────

/// Exact certified dot product of binary64 vectors (Layer 0.5 + Layer 1).
pub fn dot_f64(a: &[f64], b: &[f64]) -> Out {
    if a.len() != b.len() || a.iter().chain(b.iter()).any(|x| !x.is_finite()) {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    let mut acc = ExactIntAcc::new();
    let mut pred = U9Predictor::default();
    let mut stats = U9Stats::default();
    if let Err(s) = dot_into(&mut acc, a, b, &mut pred, &mut stats) {
        return RPsiOutcome::fail(s);
    }
    let v = acc.value();
    let mut o = pack(&v, &v);
    if o.diag.provenance == Provenance::RoundingDominated && cancellation_dominated(a, b, &v) {
        o.diag.provenance = Provenance::CancellationDominated;
    }
    o
}

/// Provenance label of [`dot_f64`]: `|v|·2^10 < S = Σ|x_i y_i|`, decided
/// exactly (the label must not depend on the machine).
///
/// Review P1: the exact `S` costs a second Layer-1 pass (~8 ns/term), so a
/// plain binary64 sum `ŝ` of `|x_i|·|y_i|` decides first. Under RNE without
/// FTZ/DAZ (checked) the standard bound for `N` non-negative terms gives
/// `|ŝ - S| <= γ_N·S + N·2^-1074` (`γ_N = N u / (1 - N u)`; the second term
/// covers products that underflow). For `N < 2^20`, `2 γ_N < 2^-20`, hence
/// `(ŝ - N·2^-1074)(1 - 2^-20) <= S <= (ŝ + N·2^-1074)(1 + 2^-20)`, both bounds
/// evaluated exactly. Only when `|v|·2^10` falls between them (or the guard
/// fails, or `ŝ` overflowed) is `S` computed exactly, so the label is the
/// same as with the exact pass alone.
fn cancellation_dominated(a: &[f64], b: &[f64], v: &BigRat) -> bool {
    let t = v.abs().mul_pow2(10);
    let n = a.len();
    if n < (1 << 20) && crate::fpu_guard::check_fpu_env() {
        let s = a.iter().zip(b).fold(0.0f64, |s, (x, y)| s + x.abs() * y.abs());
        if s.is_finite() {
            // `s >= 2^-994` makes `N·2^-1074 <= s·2^-60`, so the interval is
            // inside `[s(1 - 2^-19), s(1 + 2^-19)]` and the exponents alone
            // decide whenever they differ by at least 2
            if let (Some(et), true) = (t.floor_log2_abs(), s >= f64::from_bits(29 << 52)) {
                // (29 << 52 is the bit pattern of 2^-994)
                let es = crate::fpu_guard::exp_of(s) as i64; // s in [2^es, 2^(es+1))
                if et >= es + 2 {
                    return false; // t >= 2^(es+2) > s(1 + 2^-19)
                }
                if et + 2 <= es {
                    return true; // t < 2^(es-1) < s(1 - 2^-19)
                }
            }
            if let Some(sr) = BigRat::from_f64(s) {
                let eta = BigRat::from_i64(n as i64).mul_pow2(-1074);
                let eps = BigRat::pow2(-20);
                let lo = &(&sr - &eta) * &(&BigRat::one() - &eps);
                let hi = &(&sr + &eta) * &(&BigRat::one() + &eps);
                if t < lo {
                    return true;
                }
                if t >= hi {
                    return false;
                }
            }
        }
    }
    let mut abs_acc = ExactIntAcc::new();
    let ok = a.iter().zip(b).all(|(x, y)| abs_acc.add_product(x.abs(), y.abs()).is_ok());
    ok && t < abs_acc.value()
}

// ───────────────────────────── complex balls ─────────────────────────────

/// Rectangular complex ball `(B_re, B_im)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexBall {
    pub re: ColdRecord,
    pub im: ColdRecord,
}

fn chain(steps: &mut Vec<DiagInfo>, o: Out) -> Result<ColdRecord, RPsiStatus> {
    steps.push(o.diag);
    o.value.ok_or(o.status)
}

fn merge_diag(steps: &[DiagInfo]) -> DiagInfo {
    let mut d = DiagInfo::exact();
    for s in steps {
        d.flags |= s.flags;
        d.provenance = d.provenance.max(s.provenance);
        d.precision_met &= s.precision_met;
    }
    d
}

impl ComplexBall {
    pub fn new(re: ColdRecord, im: ColdRecord) -> ComplexBall {
        ComplexBall { re, im }
    }
    pub fn add(&self, o: &ComplexBall) -> RPsiOutcome<ComplexBall> {
        let mut st = Vec::new();
        let r = (|| Ok(ComplexBall { re: chain(&mut st, add(&self.re, &o.re))?, im: chain(&mut st, add(&self.im, &o.im))? }))();
        match r {
            Ok(v) => RPsiOutcome::ok(v, merge_diag(&st)),
            Err(s) => RPsiOutcome::err(s, merge_diag(&st)),
        }
    }
    /// Direct product `re = ac - bd`, `im = ad + bc` from **exact** interval
    /// endpoints, one `pack` per component (review M3, errata E9).
    ///
    /// Every variable occurs once in each component, so for rectangular inputs
    /// this is the exact hull of the real and imaginary parts (optimal width),
    /// while the 3-multiplication form below loses the `cb`/`bc` dependency
    /// and can be twice as wide (`[0.5,1.5]+i[0.5,1.5]` squared: real part
    /// `[-2, 2]` here vs `[-4, 4]`). It also needs 2 `pack`s instead of 8.
    /// Special values follow the real operations: any `Empty` component gives
    /// `Empty` parts, `Entire · 0 = 0`, otherwise `Entire` absorbs.
    pub fn mul(&self, o: &ComplexBall) -> RPsiOutcome<ComplexBall> {
        let parts = [&self.re, &self.im, &o.re, &o.im];
        if parts.iter().any(|p| !p.is_canonical()) {
            return RPsiOutcome::fail(RPsiStatus::InvalidInput);
        }
        if parts.iter().any(|p| p.kind == ValueKind::Empty) {
            return RPsiOutcome::ok(ComplexBall { re: ColdRecord::empty(), im: ColdRecord::empty() }, DiagInfo::exact());
        }
        // exact interval product; `None` = Entire
        let imul = |x: &ColdRecord, y: &ColdRecord| -> Option<(BigRat, BigRat)> {
            if x.is_zero_point() || y.is_zero_point() {
                return Some((BigRat::zero(), BigRat::zero()));
            }
            let (xl, xh) = x.endpoints()?;
            let (yl, yh) = y.endpoints()?;
            Some(hull4([&xl * &yl, &xl * &yh, &xh * &yl, &xh * &yh]))
        };
        let (a, b, c, d) = (&self.re, &self.im, &o.re, &o.im);
        let re = match (imul(a, c), imul(b, d)) {
            (Some((acl, ach)), Some((bdl, bdh))) => pack(&(acl - bdh), &(ach - bdl)),
            _ => ok_special(ColdRecord::entire()),
        };
        let im = match (imul(a, d), imul(b, c)) {
            (Some((adl, adh)), Some((bcl, bch))) => pack(&(adl + bcl), &(adh + bch)),
            _ => ok_special(ColdRecord::entire()),
        };
        let diag = merge_diag(&[re.diag, im.diag]);
        match (re.value, im.value) {
            (Some(re), Some(im)) => RPsiOutcome::ok(ComplexBall { re, im }, diag),
            _ => RPsiOutcome::err(if re.status != RPsiStatus::Ok { re.status } else { im.status }, diag),
        }
    }

    /// 3-multiplication Gauss–Karatsuba product (the form named by spec (S)
    /// §6 item 2, kept for reference and for Hot-path cost models):
    /// `k1 = c(a+b)`, `k2 = a(d-c)`, `k3 = b(c+d)`, `re = k1 - k3`, `im = k1 + k2`.
    /// Sound but up to 2× wider than [`mul`](Self::mul) on the Cold layer.
    pub fn mul_karatsuba(&self, o: &ComplexBall) -> RPsiOutcome<ComplexBall> {
        let (a, b, c, d) = (&self.re, &self.im, &o.re, &o.im);
        let mut st = Vec::new();
        let r = (|| {
            let apb = chain(&mut st, add(a, b))?;
            let dmc = chain(&mut st, sub(d, c))?;
            let cpd = chain(&mut st, add(c, d))?;
            let k1 = chain(&mut st, mul(c, &apb))?;
            let k2 = chain(&mut st, mul(a, &dmc))?;
            let k3 = chain(&mut st, mul(b, &cpd))?;
            Ok(ComplexBall { re: chain(&mut st, sub(&k1, &k3))?, im: chain(&mut st, add(&k1, &k2))? })
        })();
        match r {
            Ok(v) => RPsiOutcome::ok(v, merge_diag(&st)),
            Err(s) => RPsiOutcome::err(s, merge_diag(&st)),
        }
    }
    /// Rectangle → enclosing disk.
    pub fn to_disk(&self) -> RPsiOutcome<DiskBall> {
        match (self.re.center(), self.re.radius(), self.im.center(), self.im.radius()) {
            (Some(cr), Some(rr), Some(ci), Some(ri)) => {
                let r = transc::hypot_up(&rr, &ri);
                RPsiOutcome::ok(DiskBall { c_re: cr, c_im: ci, r }, DiagInfo::new(Provenance::InputDominated, false, 0))
            }
            _ => RPsiOutcome::fail(RPsiStatus::Unsupported),
        }
    }
}

/// Rotation-invariant disk form `{z : |z - (c_re + i c_im)| <= r}`.
#[derive(Clone, Debug, PartialEq)]
pub struct DiskBall {
    pub c_re: BigRat,
    pub c_im: BigRat,
    pub r: BigRat,
}

impl DiskBall {
    /// Exact disk product with rigorous radius `|c1| r2 + r1 |c2| + r1 r2`,
    /// then centre normalisation into the Cold format (displacement → radius).
    pub fn mul(&self, o: &DiskBall) -> RPsiOutcome<DiskBall> {
        let cr = &self.c_re * &o.c_re - &self.c_im * &o.c_im;
        let ci = &self.c_re * &o.c_im + &self.c_im * &o.c_re;
        let m1 = transc::hypot_up(&self.c_re, &self.c_im);
        let m2 = transc::hypot_up(&o.c_re, &o.c_im);
        let r = &m1 * &o.r + &self.r * &m2 + &self.r * &o.r;
        DiskBall { c_re: cr, c_im: ci, r }.normalize()
    }
    pub fn add(&self, o: &DiskBall) -> RPsiOutcome<DiskBall> {
        DiskBall { c_re: &self.c_re + &o.c_re, c_im: &self.c_im + &o.c_im, r: &self.r + &o.r }.normalize()
    }
    /// Snap the centre to Cold-representable values; displacement added to `r`.
    ///
    /// If a centre coordinate lies beyond the Cold range (its `pack` is
    /// `Entire`, `|c| >= ~2^30000`), no Cold-representable centre exists: the
    /// result is `ResourceLimit` with `RangeWidened | OVERFLOW` and no value
    /// (review L14; previously `Ok` with the un-normalised disk).
    pub fn normalize(self) -> RPsiOutcome<DiskBall> {
        let pr = pack(&self.c_re, &self.c_re);
        let pi = pack(&self.c_im, &self.c_im);
        match (pr.value.and_then(|v| v.center()), pi.value.and_then(|v| v.center())) {
            (Some(nr), Some(ni)) => {
                let dx = (&self.c_re - &nr).abs();
                let dy = (&self.c_im - &ni).abs();
                let r = transc::round_up_bits(&(self.r + transc::hypot_up(&dx, &dy)), 64);
                let prov = if r.is_zero() { Provenance::Exact } else { Provenance::RoundingDominated };
                RPsiOutcome::ok(DiskBall { c_re: nr, c_im: ni, r }, DiagInfo::new(prov, false, 0))
            }
            _ => RPsiOutcome::err(RPsiStatus::ResourceLimit, DiagInfo::new(Provenance::RangeWidened, false, flags::OVERFLOW)),
        }
    }
    /// Disk → enclosing rectangle.
    pub fn to_rect(&self) -> RPsiOutcome<ComplexBall> {
        let re = pack(&(&self.c_re - &self.r), &(&self.c_re + &self.r));
        let im = pack(&(&self.c_im - &self.r), &(&self.c_im + &self.r));
        match (re.value, im.value) {
            (Some(a), Some(b)) => RPsiOutcome::ok(ComplexBall { re: a, im: b }, merge_diag(&[re.diag, im.diag])),
            _ => RPsiOutcome::fail(RPsiStatus::ResourceLimit),
        }
    }
    pub fn contains(&self, re: &BigRat, im: &BigRat) -> bool {
        let dx = re - &self.c_re;
        let dy = im - &self.c_im;
        &dx * &dx + &dy * &dy <= &self.r * &self.r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bigint::BigInt;

    fn next(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// Random canonical point: `±n·2^a 3^b 5^d`, `n` up to 113 bits, small or
    /// extreme exponents, sometimes zero.
    fn point(s: &mut u64) -> ColdRecord {
        loop {
            let r = next(s);
            if r.is_multiple_of(23) {
                return ColdRecord::zero();
            }
            let bits = 1 + next(s) % 113;
            let n = ((next(s) as u128) << 64 | next(s) as u128) >> (128 - bits) | 1;
            let pick = |s: &mut u64, lim: i64| -> i64 {
                match next(s) % 6 {
                    0 => lim - (next(s) % 8) as i64,
                    1 => -lim + (next(s) % 8) as i64,
                    _ => (next(s) % 41) as i64 - 20,
                }
            };
            let (a, b, d) = (pick(s, 4096), pick(s, 4096), pick(s, 4096));
            let v = BigRat::from_int(BigInt::from_u128(n)) * BigRat::pow235(a, b, d);
            let v = if r & 1 == 1 { v.negated() } else { v };
            if let Some(rec) = ColdRecord::from_exact(&v) {
                return rec;
            }
        }
    }

    /// Review P2: the exact point paths of `add`, `sub`, `mul` give the very
    /// outcome of the general `pack` route (record, status, diagnostics).
    #[test]
    fn point_fast_paths_match_general_route() {
        let mut seed = 0x5DEE_CE66_D1CE_4E5Bu64;
        let mut fast = [0usize; 3];
        for i in 0..3000 {
            let x = point(&mut seed);
            // half the pairs share the scale of `x` (many exact sums)
            let y = if i % 2 == 0 {
                let mut y = point(&mut seed);
                if y.n_abs != 0 && x.n_abs != 0 {
                    (y.a, y.b, y.d) = (x.a, x.b, x.d);
                }
                y
            } else {
                point(&mut seed)
            };
            let (cx, cy) = (x.center().unwrap(), y.center().unwrap());
            let s = &cx + &cy;
            assert_eq!(add(&x, &y), finish(pack(&s, &s), &x, &y, true), "add {x:?} {y:?}");
            let d = &cx - &cy;
            assert_eq!(sub(&x, &y), finish(pack(&d, &d), &x, &y, true), "sub {x:?} {y:?}");
            let p = &cx * &cy;
            assert_eq!(mul(&x, &y), pack(&p, &p), "mul {x:?} {y:?}");
            fast[0] += add_points(&x, &y, false).is_some() as usize;
            fast[1] += add_points(&x, &y, true).is_some() as usize;
            fast[2] += mul_points(&x, &y).is_some() as usize;
        }
        assert!(fast.iter().all(|&c| c > 300), "fast paths taken: {fast:?}");
    }

    /// Review P1: the binary64 pre-check of the dot-product label agrees with
    /// the exact comparison `|v|·2^10 < Σ|x_i y_i|`, near the threshold too.
    #[test]
    fn dot_label_precheck_matches_exact_rule() {
        let exact = |a: &[f64], b: &[f64]| -> bool {
            let mut v = BigRat::zero();
            let mut s = BigRat::zero();
            for (x, y) in a.iter().zip(b) {
                let p = BigRat::from_f64(*x).unwrap() * BigRat::from_f64(*y).unwrap();
                s = s + p.abs();
                v = v + p;
            }
            v.abs().mul_pow2(10) < s
        };
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        for round in 0..600u32 {
            let n = 2 + (round % 9) as usize;
            let a: Vec<f64> = (0..n).map(|_| (next(&mut seed) % 2001) as f64 - 1000.0).collect();
            let mut b: Vec<f64> = (0..n).map(|_| (next(&mut seed) % 2001) as f64 - 1000.0).collect();
            // tune the last product so |v|·2^10 lands at, just below or just
            // above Σ|x y| (the band the binary64 bound cannot decide)
            let (head_v, head_s) = a[..n - 1].iter().zip(&b).fold((0.0, 0.0), |(v, s), (x, y)| (v + x * y, s + (x * y).abs()));
            if a[n - 1] != 0.0 && round % 2 == 0 {
                let target = (head_s / 1023.0).round() + (round % 5) as f64 - 2.0;
                b[n - 1] = (target - head_v) / a[n - 1];
            }
            // scale everything into the subnormal range sometimes
            let scale = if round % 3 == 0 { f64::from_bits(1 << 40) } else { 1.0 };
            let a: Vec<f64> = a.iter().map(|x| x * scale).collect();
            let v = {
                let mut acc = ExactIntAcc::new();
                for (x, y) in a.iter().zip(&b) {
                    acc.add_product(*x, *y).unwrap();
                }
                acc.value()
            };
            assert_eq!(cancellation_dominated(&a, &b, &v), exact(&a, &b), "round {round}: {a:?} {b:?}");
        }
    }
}
