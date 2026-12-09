//! 상위 수치 솔버: Krawczyk 선형계 검증, 희소 SPD 인증, `OpTicks` 예산 (spec §6.3).
//!
//! * **Krawczyk.** With an approximate inverse `Y`, if `q >= ||I - YA||_∞` and
//!   `q < 1`, then `A` is non-singular and `||x* - x̃||_∞ <= ||Y(b - Ax̃)||_∞ / (1 - q)`.
//!   `I - YA` and `b - Ax̃` are evaluated **exactly** (Layer 1); only the final
//!   norms are rounded upward. Failure returns `Inconclusive` with a structured
//!   `(q_bound, residual_norm, suggested_bits)` diagnostic.
//! * **SPD** (Rump-style a-posteriori Cholesky). Input is a symmetric ball
//!   matrix `[C - R, C + R]` (`R = 0` for a point matrix). `α` is proposed from
//!   Gershgorin + inverse/power iteration in `f64` (heuristic only). A floating
//!   envelope-sparse Cholesky `C - βI ≈ LLᵀ` is formed and the residual
//!   `E = (C - βI) - LLᵀ` is computed **exactly** (Layer 1). For every symmetric
//!   `A` with `|A - C| <= R`, Weyl's inequality gives
//!   `λ_min(A - αI) >= λ_min(LLᵀ) + λ_min(E) + (β - α) - ρ(A - C)
//!                 >= 0 - ||E||_∞ + (β - α) - ||R||_∞`,
//!   using `|λ(E)| <= ||E||_∞` (`E` symmetric) and `ρ(Δ) <= ρ(R) <= ||R||_∞` for
//!   `|Δ| <= R` (Perron–Frobenius). Hence `||E||_∞ + ||R||_∞ < β - α` certifies
//!   `λ_min(A) > α`. Soundness conditions, all enforced in code:
//!   1. *Symmetry*: `C` and `R` are stored as lower triangles and mirrored, and
//!      each off-diagonal `E_ij` is computed once and charged to both rows `i`
//!      and `j`, so `E` is exactly symmetric.
//!   2. *Upward norms*: every `|E_ij|` is exact, then rounded up; row sums and
//!      `||R||_∞` use upward addition (after the FPU environment check), and the
//!      final test `||E|| + ||R|| < β - α` is decided in exact rationals.
//!   3. *Ball input*: `||R||_∞` is subtracted (see above), and the Gershgorin
//!      shortcut uses `c_ii - r_ii - Σ_j (|c_ij| + r_ij)` rounded down.
//!
//!   (A naive interval LDLᵀ was rejected: its pivot widths grow geometrically.)
//! * **OpTicks.** Word-weighted deterministic cost `words(a)·words(b)`.

use alloc::vec;
use alloc::vec::Vec;

use crate::acc::{small_dot_abs_up, ExactIntAcc};
use crate::bigint::{BigInt, BigRat};
use crate::fpu_guard::{add_up, check_fpu_env, mul_up, up};
use crate::status::{DiagInfo, Provenance, RPsiOutcome, RPsiStatus};

// ─────────────────────────────── OpTicks ───────────────────────────────

/// Deterministic logical-cost budget (100 % reproducible stop point).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpTicks {
    pub budget: u64,
    pub used: u64,
}

impl OpTicks {
    pub fn new(budget: u64) -> OpTicks {
        OpTicks { budget, used: 0 }
    }
    pub fn words(x: &BigInt) -> u64 {
        core::cmp::max(1, x.bit_length().div_ceil(64))
    }
    /// Charge `words(a) * words(b)`; `Err(ResourceLimit)` once exhausted.
    pub fn charge(&mut self, a: &BigInt, b: &BigInt) -> Result<(), RPsiStatus> {
        self.charge_raw(Self::words(a).saturating_mul(Self::words(b)))
    }
    pub fn charge_raw(&mut self, cost: u64) -> Result<(), RPsiStatus> {
        self.used = self.used.saturating_add(cost);
        if self.used > self.budget {
            Err(RPsiStatus::ResourceLimit)
        } else {
            Ok(())
        }
    }
    pub fn exhausted(&self) -> bool {
        self.used > self.budget
    }
}

// ─────────────────────────────── Krawczyk ───────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KrawczykDiag {
    /// rigorous upper bound of `||I - YA||_∞`
    pub q_bound: f64,
    /// rigorous upper bound of `||b - Ax̃||_∞`
    pub residual_norm: f64,
    /// suggested working precision for a retry
    pub suggested_bits: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LinearEnclosure {
    pub x: Vec<f64>,
    /// common componentwise radius `d >= ||x* - x̃||_∞`
    pub radius: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KrawczykResult {
    pub outcome: RPsiOutcome<LinearEnclosure>,
    pub diag: KrawczykDiag,
}

fn approx_inverse(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for c in 0..n {
        let piv = (c..n).max_by(|&x, &y| m[x * n + c].abs().partial_cmp(&m[y * n + c].abs()).unwrap_or(core::cmp::Ordering::Equal))?;
        if m[piv * n + c] == 0.0 || !m[piv * n + c].is_finite() {
            return None;
        }
        for k in 0..n {
            m.swap(c * n + k, piv * n + k);
            inv.swap(c * n + k, piv * n + k);
        }
        let p = m[c * n + c];
        for k in 0..n {
            m[c * n + k] /= p;
            inv[c * n + k] /= p;
        }
        for r in 0..n {
            if r != c {
                let f = m[r * n + c];
                if f != 0.0 {
                    for k in 0..n {
                        m[r * n + k] -= f * m[c * n + k];
                        inv[r * n + k] -= f * inv[c * n + k];
                    }
                }
            }
        }
    }
    if inv.iter().all(|x| x.is_finite()) {
        Some(inv)
    } else {
        None
    }
}

/// Verified enclosure of the solution of `A x = b` (`A` row-major `n × n`).
pub fn krawczyk_solve(a: &[f64], n: usize, b: &[f64]) -> KrawczykResult {
    let bad_diag = KrawczykDiag { q_bound: f64::INFINITY, residual_norm: f64::INFINITY, suggested_bits: 0 };
    if n == 0 || a.len() != n * n || b.len() != n || a.iter().chain(b).any(|x| !x.is_finite()) {
        return KrawczykResult { outcome: RPsiOutcome::fail(RPsiStatus::InvalidInput), diag: bad_diag };
    }
    // the upward helpers (`add_up`, `mul_up`) are only sound under RNE without FTZ/DAZ
    if !check_fpu_env() {
        return KrawczykResult { outcome: RPsiOutcome::fail(RPsiStatus::Unsupported), diag: bad_diag };
    }
    let y = match approx_inverse(a, n) {
        Some(y) => y,
        None => {
            return KrawczykResult {
                outcome: RPsiOutcome::fail(RPsiStatus::Inconclusive),
                diag: KrawczykDiag { suggested_bits: 106, ..bad_diag },
            }
        }
    };
    let mut x = vec![0.0; n];
    for i in 0..n {
        x[i] = (0..n).fold(0.0, |s, j| s + y[i * n + j] * b[j]);
    }
    let fail = |s: RPsiStatus| KrawczykResult { outcome: RPsiOutcome::fail(s), diag: bad_diag };
    // exact residual r = b - A x̃  → |r_i| rounded up
    // one accumulator, reset per entry; |·| rounded up straight from the limbs
    // (review M5: no per-entry BigInt/BigRat conversion)
    let mut acc = ExactIntAcc::new();
    let mut rabs = vec![0.0; n];
    for i in 0..n {
        // review P5: short sums of nearby products take the 256-bit window
        // (bit-identical: same exact value, same rounding core)
        if let Some(v) = small_dot_abs_up(&[b[i]], n, |j| (-a[i * n + j], x[j])) {
            rabs[i] = v;
            continue;
        }
        acc.reset();
        if acc.add_f64(b[i]).is_err() {
            return fail(RPsiStatus::InvalidInput);
        }
        for j in 0..n {
            if acc.add_product(-a[i * n + j], x[j]).is_err() {
                return fail(RPsiStatus::ResourceLimit);
            }
        }
        rabs[i] = acc.abs_to_f64_up();
    }
    let residual_norm = rabs.iter().fold(0.0f64, |m, &v| m.max(v));
    // h >= ||Y r||_∞
    let mut h = 0.0f64;
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s = add_up(s, mul_up(y[i * n + j].abs(), rabs[j]));
        }
        h = h.max(s);
    }
    // q >= ||I - YA||_∞ (entries exact)
    let mut q = 0.0f64;
    for i in 0..n {
        let mut row = 0.0;
        for k in 0..n {
            let adds: &[f64] = if i == k { &[1.0] } else { &[] };
            if let Some(v) = small_dot_abs_up(adds, n, |j| (-y[i * n + j], a[j * n + k])) {
                row = add_up(row, v);
                continue;
            }
            acc.reset();
            if i == k && acc.add_f64(1.0).is_err() {
                return fail(RPsiStatus::ResourceLimit);
            }
            for j in 0..n {
                if acc.add_product(-y[i * n + j], a[j * n + k]).is_err() {
                    return fail(RPsiStatus::ResourceLimit);
                }
            }
            row = add_up(row, acc.abs_to_f64_up());
        }
        q = q.max(row);
    }
    // need cond·2^-s < 1/2 with q ≈ cond·2^-53  →  s >= 53 + ceil(log2 q) + 1
    let suggested_bits = if q < 0.5 { 53 } else if q.is_finite() { 53 + 2 + (crate::fpu_guard::exp_of(q).max(-1) + 1) as u32 } else { 2 * 53 };
    let diag = KrawczykDiag { q_bound: q, residual_norm, suggested_bits };
    if !(q < 1.0) {
        return KrawczykResult { outcome: RPsiOutcome::err(RPsiStatus::Inconclusive, DiagInfo::new(Provenance::Exact, false, 0)), diag };
    }
    let den = (1.0 - q).next_down();
    let d = if den > 0.0 { up(h / den) } else { f64::INFINITY };
    if !d.is_finite() {
        return KrawczykResult { outcome: RPsiOutcome::err(RPsiStatus::Inconclusive, DiagInfo::none()), diag };
    }
    let prov = if d == 0.0 { Provenance::Exact } else { Provenance::RoundingDominated };
    KrawczykResult { outcome: RPsiOutcome::ok(LinearEnclosure { x, radius: d }, DiagInfo::new(prov, true, 0)), diag }
}

// ─────────────────────────────── sparse SPD ───────────────────────────────

/// Symmetric sparse matrix stored as its lower triangle `(i, j, v)` with `i >= j`.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseSym {
    pub n: usize,
    pub lower: Vec<(usize, usize, f64)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpdCertificate {
    /// certified: `λ_min(A) > alpha` for every `A` in the input ball matrix
    pub alpha: f64,
    /// f64 estimate of `λ_min` of the center used for the proposal (heuristic)
    pub estimate: f64,
    /// Gershgorin lower bound over the whole ball matrix (rounded down)
    pub gershgorin_lower: f64,
    /// upward bound of `||R||_∞` (0 for a point matrix)
    pub radius_norm: f64,
    /// upward bound of the exact Cholesky residual `||E||_∞`
    /// (0 when the Gershgorin bound alone certified)
    pub residual_norm: f64,
}

pub const SPD_MAX_N: usize = 2048;

/// Validated lower triangle sorted by `(i, j)` with duplicates merged.
/// `nonneg` additionally demands `v >= 0` (radius matrices). Conflicting
/// duplicates are rejected because symmetry could no longer be guaranteed.
fn sorted_lower(a: &SparseSym, nonneg: bool) -> Option<Vec<(usize, usize, f64)>> {
    let n = a.n;
    if a.lower.iter().any(|&(i, j, v)| i >= n || j > i || !v.is_finite() || (nonneg && !(v >= 0.0))) {
        return None;
    }
    let mut e = a.lower.clone();
    e.sort_by_key(|&(i, j, _)| (i, j)); // stable: deterministic survivor
    let mut out: Vec<(usize, usize, f64)> = Vec::with_capacity(e.len());
    for t in e {
        match out.last() {
            Some(&(i, j, v)) if (i, j) == (t.0, t.1) => {
                if v != t.2 {
                    return None;
                }
            }
            _ => out.push(t),
        }
    }
    Some(out)
}

/// Lower triangle in envelope (profile) storage: row `i` holds columns
/// `start[i]..=i`. Cholesky fill-in stays inside the envelope, so `L` uses the
/// same layout (review M5: `O(profile)` memory instead of several dense `n²`
/// arrays — a dense `n = 2048` input needs 17 MB per array instead of 34 MB,
/// a banded one only `O(n·bandwidth)`).
struct Profile {
    start: Vec<usize>,
    off: Vec<usize>,
    val: Vec<f64>,
}

impl Profile {
    fn from_sorted(n: usize, entries: &[(usize, usize, f64)]) -> Option<Profile> {
        let mut start: Vec<usize> = (0..n).collect();
        for &(i, j, v) in entries {
            if v != 0.0 && j < start[i] {
                start[i] = j;
            }
        }
        let mut off = Vec::with_capacity(n + 1);
        let mut total = 0usize;
        for i in 0..n {
            off.push(total);
            total = total.checked_add(i - start[i] + 1)?;
        }
        off.push(total);
        let mut p = Profile { start, off, val: vec![0.0; total] };
        for &(i, j, v) in entries {
            if j >= p.start[i] {
                let k = p.idx(i, j);
                p.val[k] = v;
            }
        }
        Some(p)
    }
    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        self.off[i] + (j - self.start[i])
    }
    #[inline]
    fn get(&self, i: usize, j: usize) -> f64 {
        if j < self.start[i] {
            0.0
        } else {
            self.val[self.idx(i, j)]
        }
    }
    fn row(&self, i: usize) -> &[f64] {
        &self.val[self.off[i]..self.off[i + 1]]
    }
    /// `y = C x` for the symmetric matrix whose lower triangle this is.
    fn sym_matvec(&self, x: &[f64]) -> Vec<f64> {
        let n = self.start.len();
        let mut y = vec![0.0; n];
        for i in 0..n {
            let s = self.start[i];
            let row = self.row(i);
            let mut acc = row[i - s] * x[i];
            for (k, &v) in row[..i - s].iter().enumerate() {
                acc += v * x[s + k];
                y[s + k] += v * x[i];
            }
            y[i] += acc;
        }
        y
    }
    /// Floating envelope Cholesky `C - shift·I ≈ LLᵀ` (heuristic factor, the
    /// proof only uses its exact residual). `None` on a non-positive pivot.
    fn cholesky(&self, shift: f64) -> Option<Profile> {
        let n = self.start.len();
        let mut l = Profile { start: self.start.clone(), off: self.off.clone(), val: vec![0.0; self.val.len()] };
        for i in 0..n {
            let si = l.start[i];
            for j in si..=i {
                let sj = l.start[j];
                let lo = si.max(sj);
                let mut t = self.get(i, j);
                if i == j {
                    t -= shift;
                }
                for k in lo..j {
                    t -= l.val[l.idx(i, k)] * l.val[l.idx(j, k)];
                }
                if i == j {
                    if !(t > 0.0) || !t.is_finite() {
                        return None;
                    }
                    let d = t.sqrt_approx();
                    let k = l.idx(i, i);
                    l.val[k] = d;
                } else {
                    let k = l.idx(i, j);
                    l.val[k] = t / l.val[l.idx(j, j)];
                }
            }
        }
        Some(l)
    }
    /// Solve `LLᵀ w = v` with this profile as `L`.
    fn chol_solve(&self, v: &[f64]) -> Vec<f64> {
        let n = self.start.len();
        let mut y = v.to_vec();
        for i in 0..n {
            let s = self.start[i];
            let row = self.row(i);
            let mut t = y[i];
            for (k, &l) in row[..i - s].iter().enumerate() {
                t -= l * y[s + k];
            }
            y[i] = t / row[i - s];
        }
        for i in (0..n).rev() {
            let s = self.start[i];
            let row = self.row(i);
            let w = y[i] / row[i - s];
            y[i] = w;
            for (k, &l) in row[..i - s].iter().enumerate() {
                y[s + k] -= l * w;
            }
        }
        y
    }
}

/// Certify `λ_min(A) > α` for a symmetric point matrix (α proposed
/// automatically when `None`).
pub fn certify_spd(a: &SparseSym, alpha: Option<f64>) -> RPsiOutcome<SpdCertificate> {
    certify_spd_ball(a, &SparseSym { n: a.n, lower: Vec::new() }, alpha)
}

/// Certify `λ_min(A) > α` for **every** symmetric `A` with `|A - C| <= R`
/// entrywise (`center = C`, `radius = R >= 0`, both lower triangles).
pub fn certify_spd_ball(center: &SparseSym, radius: &SparseSym, alpha: Option<f64>) -> RPsiOutcome<SpdCertificate> {
    let n = center.n;
    if n == 0 || radius.n != n {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    if n > SPD_MAX_N {
        return RPsiOutcome::fail(RPsiStatus::ResourceLimit);
    }
    let (ce, re) = match (sorted_lower(center, false), sorted_lower(radius, true)) {
        (Some(c), Some(r)) => (c, r),
        _ => return RPsiOutcome::fail(RPsiStatus::InvalidInput),
    };
    let Some(m) = Profile::from_sorted(n, &ce) else {
        return RPsiOutcome::fail(RPsiStatus::ResourceLimit);
    };
    // input errors first (as in `krawczyk_solve`), so that they read the same
    // on every platform; the float tests above can only misjudge under
    // FTZ/DAZ, and that environment is refused right here
    if !check_fpu_env() {
        return RPsiOutcome::fail(RPsiStatus::Unsupported);
    }
    // ||R||_∞ (upward) and Gershgorin bounds valid for every A in the ball,
    // accumulated straight from the entry lists (each off-diagonal entry
    // charged to both of its rows)
    let mut rrow = vec![0.0f64; n];
    let mut off = vec![0.0f64; n];
    let mut rdiag = vec![0.0f64; n];
    for &(i, j, v) in &re {
        rrow[i] = add_up(rrow[i], v);
        if i == j {
            rdiag[i] = v;
        } else {
            rrow[j] = add_up(rrow[j], v);
            off[i] = add_up(off[i], v);
            off[j] = add_up(off[j], v);
        }
    }
    for &(i, j, v) in &ce {
        if i != j {
            off[i] = add_up(off[i], v.abs());
            off[j] = add_up(off[j], v.abs());
        }
    }
    let rnorm = rrow.iter().fold(0.0f64, |a, &b| a.max(b));
    let mut g_lo = f64::INFINITY;
    let mut g_hi = f64::NEG_INFINITY;
    for i in 0..n {
        let cii = m.get(i, i);
        g_lo = g_lo.min((cii - add_up(off[i], rdiag[i])).next_down());
        g_hi = g_hi.max(cii + rdiag[i] + off[i]); // heuristic shift only
    }
    if !rnorm.is_finite() {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    // λ_min proposal (heuristic only — never part of the proof): inverse
    // iteration with the envelope Cholesky of C - σI, first σ = 0, then σ just
    // below the Gershgorin bound (C - σI is then positive definite with a
    // margin far above the factorisation error); power iteration on σI - C as
    // the last resort. This replaces the dense O(n³) Gauss–Jordan inverse
    // (review M5): one or two O(profile·bandwidth) factorisations plus O(profile)
    // triangular solves per step.
    let rayleigh = |op: &dyn Fn(&[f64]) -> Vec<f64>, iters: usize| -> f64 {
        let mut v: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64 * 0.01).collect();
        let mut rho = 0.0;
        for _ in 0..iters {
            let nv = v.iter().fold(0.0, |s, x| s + x * x).sqrt_approx();
            if nv == 0.0 || !nv.is_finite() {
                break;
            }
            v.iter_mut().for_each(|x| *x /= nv);
            let w = op(&v);
            let r = v.iter().zip(&w).fold(0.0, |s, (a, b)| s + a * b);
            let converged = (r - rho).abs() <= 1e-13 * r.abs();
            rho = r;
            v = w;
            if converged {
                break;
            }
        }
        rho
    };
    let scale = g_lo.abs().max(g_hi.abs()).max(f64::MIN_POSITIVE);
    let shifted = g_lo - scale * (1.0 / (1u64 << 20) as f64); // 2^-20 (no_std: no powi)
    let inverse_estimate = |sigma: f64| -> Option<f64> {
        let l = m.cholesky(sigma)?;
        let rho = rayleigh(&|x| l.chol_solve(x), 300);
        (rho > 0.0 && rho.is_finite()).then(|| sigma + 1.0 / rho)
    };
    let estimate = match inverse_estimate(0.0).or_else(|| if shifted.is_finite() { inverse_estimate(shifted) } else { None }) {
        Some(e) => e,
        None => {
            let sigma = g_hi.max(0.0) + 1.0;
            let mu_est = rayleigh(&|x| m.sym_matvec(x).iter().zip(x).map(|(ax, xi)| sigma * xi - ax).collect(), 3000);
            sigma - mu_est
        }
    };
    // heuristic lower estimate for the whole ball set
    let est_set = estimate - rnorm;
    let alpha = alpha.unwrap_or_else(|| if g_lo > 0.0 { g_lo.max(est_set - 0.5 * est_set.abs()) } else { est_set - 0.5 * est_set.abs() });
    if !alpha.is_finite() {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    let certified = |residual_norm: f64| {
        RPsiOutcome::ok(
            SpdCertificate { alpha, estimate, gershgorin_lower: g_lo, radius_norm: rnorm, residual_norm },
            DiagInfo::new(Provenance::Exact, true, 0),
        )
    };
    let inconclusive = || RPsiOutcome::err(RPsiStatus::Inconclusive, DiagInfo::new(Provenance::Exact, false, 0));
    if g_lo > alpha {
        return certified(0.0); // Gershgorin (outward rounded, ball-aware) proves λ_min >= g_lo > α
    }
    if !(est_set > alpha) {
        return inconclusive();
    }
    // Proof (module docs): C - βI = LLᵀ + E with E exact and symmetric, LLᵀ ⪰ 0 ⇒
    // λ_min(A - αI) >= (β - α) - ||E||_∞ - ||R||_∞ for every A in the ball.
    // β sits halfway between α + ||R|| and the center estimate.
    let beta = alpha + rnorm + 0.5 * (estimate - alpha - rnorm);
    if !(beta > alpha) || !(beta < estimate) {
        return inconclusive();
    }
    let Some(l) = m.cholesky(beta) else {
        return inconclusive();
    };
    // Exact residual E = (C - βI) - LLᵀ inside the envelope (zero outside: both
    // C and LLᵀ vanish there). Each E_ij (j <= i) is computed once, exactly, then
    // |E_ij| is rounded up and charged to rows i and j ⇒ E is exactly symmetric.
    let mut rows = vec![0.0f64; n];
    let mut acc = ExactIntAcc::new();
    for i in 0..n {
        let si = l.start[i];
        let li = l.row(i);
        for j in si..=i {
            let sj = l.start[j];
            let lj = l.row(j);
            let k0 = si.max(sj);
            let fast = if i == j {
                small_dot_abs_up(&[m.get(i, j), -beta], j + 1 - k0, |t| (-li[k0 + t - si], lj[k0 + t - sj]))
            } else {
                small_dot_abs_up(&[m.get(i, j)], j + 1 - k0, |t| (-li[k0 + t - si], lj[k0 + t - sj]))
            };
            if let Some(e) = fast {
                rows[i] = add_up(rows[i], e);
                if j != i {
                    rows[j] = add_up(rows[j], e);
                }
                continue;
            }
            acc.reset();
            let mut ok = acc.add_f64(m.get(i, j)).is_ok();
            if i == j {
                ok &= acc.add_f64(-beta).is_ok();
            }
            for k in k0..=j {
                ok &= acc.add_product(-li[k - si], lj[k - sj]).is_ok();
            }
            if !ok {
                return inconclusive();
            }
            let e = acc.abs_to_f64_up();
            rows[i] = add_up(rows[i], e);
            if j != i {
                rows[j] = add_up(rows[j], e);
            }
        }
    }
    let enorm = rows.iter().fold(0.0f64, |m, &v| m.max(v));
    // exact decision: ||E||_∞ + ||R||_∞ < β - α
    let delta = BigRat::from_f64(beta).unwrap_or_default() - BigRat::from_f64(alpha).unwrap_or_default();
    match (BigRat::from_f64(enorm), BigRat::from_f64(rnorm)) {
        (Some(e), Some(r)) if &e + &r < delta => certified(enorm),
        _ => inconclusive(),
    }
}

/// Deterministic Newton square root used only for heuristic estimates
/// (keeps the module `no_std`; never used in a certified bound).
trait SqrtApprox {
    fn sqrt_approx(self) -> f64;
}
impl SqrtApprox for f64 {
    fn sqrt_approx(self) -> f64 {
        if !(self > 0.0) || !self.is_finite() {
            return if self == 0.0 { 0.0 } else { self };
        }
        let mut x = if self > 1.0 { self / 2.0 } else { 1.0 };
        for _ in 0..200 {
            let nx = 0.5 * (x + self / x);
            if nx == x {
                break;
            }
            x = nx;
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numerical checks need a readable FPU state (x86_64, aarch64).
    /// Elsewhere (i686, Miri, ...) both solvers answer `Unsupported` by
    /// design: that is checked instead, and the caller's test ends.
    fn env_ready(status: RPsiStatus) -> bool {
        if check_fpu_env() {
            return true;
        }
        assert_eq!(status, RPsiStatus::Unsupported);
        false
    }

    #[test]
    fn krawczyk_well_conditioned() {
        let a = [4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
        let b = [1.0, 2.0, 3.0];
        let r = krawczyk_solve(&a, 3, &b);
        if !env_ready(r.outcome.status) {
            return;
        }
        let enc = r.outcome.value.unwrap();
        assert!(r.diag.q_bound < 1e-10);
        assert!(enc.radius < 1e-12);
    }

    #[test]
    fn krawczyk_singular_is_inconclusive() {
        let a = [1.0, 2.0, 2.0, 4.0];
        let r = krawczyk_solve(&a, 2, &[1.0, 1.0]);
        if !env_ready(r.outcome.status) {
            return;
        }
        assert_eq!(r.outcome.status, RPsiStatus::Inconclusive);
    }

    #[test]
    fn spd_tridiagonal() {
        let n = 50;
        let mut lower = Vec::new();
        for i in 0..n {
            lower.push((i, i, 2.0));
            if i > 0 {
                lower.push((i, i - 1, -1.0));
            }
        }
        let out = certify_spd(&SparseSym { n, lower: lower.clone() }, None);
        if !env_ready(out.status) {
            return;
        }
        let cert = out.value.unwrap();
        // λ_min = 4 sin²(π/102) = 0.0037933…; the certificate must stay below it
        assert!(cert.alpha > 0.0 && cert.alpha < 0.003_793_3);
        assert!(cert.residual_norm > 0.0 && cert.radius_norm == 0.0, "{cert:?}");
        // indefinite: shift by 3
        let shifted: Vec<_> = lower.iter().map(|&(i, j, v)| if i == j { (i, j, v - 3.0) } else { (i, j, v) }).collect();
        assert_eq!(certify_spd(&SparseSym { n, lower: shifted }, Some(0.0)).status, RPsiStatus::Inconclusive);
    }

    fn tridiag(n: usize) -> Vec<(usize, usize, f64)> {
        let mut lower = Vec::new();
        for i in 0..n {
            lower.push((i, i, 2.0));
            if i > 0 {
                lower.push((i, i - 1, -1.0));
            }
        }
        lower
    }

    #[test]
    fn spd_ball_matrix_subtracts_radius_norm() {
        let n = 50;
        let c = SparseSym { n, lower: tridiag(n) };
        // negative / non-finite radii and mismatched sizes are rejected (on
        // every platform: input errors come before the FPU check)
        let neg = SparseSym { n, lower: vec![(0, 0, -1e-9)] };
        assert_eq!(certify_spd_ball(&c, &neg, None).status, RPsiStatus::InvalidInput);
        assert_eq!(certify_spd_ball(&c, &SparseSym { n: n + 1, lower: Vec::new() }, None).status, RPsiStatus::InvalidInput);
        // small radii: every A in the ball is still SPD (||R||_∞ <= 3e-4 < λ_min)
        let small = SparseSym { n, lower: tridiag(n).iter().map(|&(i, j, _)| (i, j, 1e-4)).collect() };
        let out = certify_spd_ball(&c, &small, None);
        if !env_ready(out.status) {
            return;
        }
        let cert = out.value.unwrap();
        assert!(cert.radius_norm >= 3e-4);
        assert!(cert.alpha > 0.0 && cert.alpha < 0.003_793_3 - 2e-4);
        // diagonal radius 1e-2 > λ_min(C): the ball contains indefinite matrices
        let wide = SparseSym { n, lower: (0..n).map(|i| (i, i, 1e-2)).collect() };
        assert_eq!(certify_spd_ball(&c, &wide, Some(0.0)).status, RPsiStatus::Inconclusive);
        // ... although the center alone certifies at α = 0
        assert_eq!(certify_spd(&c, Some(0.0)).status, RPsiStatus::Ok);
    }

    #[test]
    fn spd_rejects_asymmetric_input() {
        // upper-triangle entry and conflicting duplicate
        assert_eq!(certify_spd(&SparseSym { n: 2, lower: vec![(0, 1, 1.0)] }, None).status, RPsiStatus::InvalidInput);
        let dup = SparseSym { n: 2, lower: vec![(0, 0, 2.0), (1, 1, 2.0), (1, 0, 0.5), (1, 0, 0.6)] };
        assert_eq!(certify_spd(&dup, None).status, RPsiStatus::InvalidInput);
    }

    /// Indefinite center: the σ = 0 Cholesky fails, the shifted inverse
    /// iteration still proposes λ_min, and a negative α is certified.
    #[test]
    fn spd_indefinite_with_negative_alpha() {
        let n = 40;
        // tridiag(2, -1) - 3 I: λ_min = 4 sin²(π/82) - 3 ≈ -2.99413
        let lower: Vec<_> = tridiag(n).into_iter().map(|(i, j, v)| if i == j { (i, j, v - 3.0) } else { (i, j, v) }).collect();
        let c = SparseSym { n, lower };
        let lam = 4.0 * libm_free_sin_sq(core::f64::consts::PI / (2.0 * (n as f64 + 1.0))) - 3.0;
        let out = certify_spd(&c, None);
        if !env_ready(out.status) {
            return;
        }
        let cert = out.value.unwrap();
        assert!(cert.alpha < lam && cert.alpha > lam - 1.5, "{cert:?}");
        assert!((cert.estimate - lam).abs() < 1e-6, "{cert:?}");
        assert_eq!(certify_spd(&c, Some(-2.995)).status, RPsiStatus::Ok);
        assert_eq!(certify_spd(&c, Some(-2.99)).status, RPsiStatus::Inconclusive);
    }

    /// sin² by a short Taylor series (tests only; the crate has no libm).
    fn libm_free_sin_sq(x: f64) -> f64 {
        let s = x - x * x * x / 6.0 + x.powi(5) / 120.0 - x.powi(7) / 5040.0;
        s * s
    }

    /// Dense input: the profile is the full lower triangle and the result
    /// matches the dense eigenvalue bound.
    #[test]
    fn spd_dense_profile() {
        let n = 24;
        let mut lower = Vec::new();
        for i in 0..n {
            for j in 0..=i {
                // diagonally dominant: λ_min >= 10 - 23·0.25 = 4.25
                lower.push((i, j, if i == j { 10.0 } else { 0.25 }));
            }
        }
        let out = certify_spd(&SparseSym { n, lower }, None);
        if !env_ready(out.status) {
            return;
        }
        let cert = out.value.unwrap();
        // eigenvalues: 10 - 0.25 (multiplicity n-1) and 10 + 0.25(n-1)
        assert!(cert.alpha > 4.0 && cert.alpha < 9.75, "{cert:?}");
        assert!((cert.estimate - 9.75).abs() < 1e-9, "{cert:?}");
    }

    #[test]
    fn opticks_budget() {
        let mut t = OpTicks::new(10);
        let big = BigInt::pow2(640);
        assert!(t.charge(&big, &BigInt::one()).is_err());
        assert!(t.exhausted());
    }
}
