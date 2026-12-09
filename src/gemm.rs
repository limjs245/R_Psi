//! Layer 0: 통제 FMA GEMM + 동적 FP32 반경 + 타일 조기 종료 (spec §3.7, Rust spec §7.1).
//!
//! **Theorem 6.** For `[C] = [A][B]` with centers `A, B`, radii `S, T >= 0`, inner
//! dimension `N` and `N u64 < 1`, any FMA summation order gives (Higham)
//! `R_C <= (S + g|A|)(|B| + T) + |A|T + 2N·2^-1074`, `g = N u64 / (1 - N u64)`.
//! The radius is evaluated in FP32 on row/column power-of-two normalised data:
//! every input is converted **upward**, positive values are floored at `2^-55`
//! (products stay normal), each `k` contributes one `fma(A', T', U'·V')` (≤ 2
//! roundings) and the sum is multiplied by `μ(N) = 1 / (1 - (N + 4) u32)`
//! (`N < 2^22`), which dominates `γ_{N+1}`.
//!
//! Rust never contracts `a*b+c` implicitly (`FP_CONTRACT OFF`); only explicit
//! `mul_add` is used. When the FPU guard fails, `std` is absent, or `N >= 2^22`,
//! every element is computed by the exact Layer 1 path instead.

use alloc::vec;
use alloc::vec::Vec;

use crate::acc::ExactIntAcc;
use crate::bigint::BigRat;
use crate::fpu_guard::{add_up, check_fpu_env, exp_of, is_nonneg_bits, is_zero_bits, mul_up, up};
use crate::hot::scale_f64_up;
use crate::status::{DiagInfo, Provenance, RPsiOutcome, RPsiStatus, RoundingMode};

pub const U64: f64 = 1.0 / 9_007_199_254_740_992.0; // 2^-53
pub const U32: f64 = 1.0 / 16_777_216.0; // 2^-24
const F32_FLOOR: f32 = 1.0 / 36_028_797_018_963_968.0; // 2^-55

/// Dense row-major ball matrix. An `Entire` element is encoded canonically as
/// `(center, radius) = (0.0, +inf)`; every other element has a finite center
/// and a finite radius `>= 0`. Outputs of [`gemm_certified`] obey the same rule
/// and can be fed back as inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct BallMatrix {
    pub rows: usize,
    pub cols: usize,
    pub center: Vec<f64>,
    pub radius: Vec<f64>,
}

impl BallMatrix {
    pub fn new(rows: usize, cols: usize, center: Vec<f64>, radius: Vec<f64>) -> Option<BallMatrix> {
        if center.len() != rows.checked_mul(cols)? || radius.len() != center.len() {
            return None;
        }
        Some(BallMatrix { rows, cols, center, radius })
    }
    pub fn from_points(rows: usize, cols: usize, center: Vec<f64>) -> Option<BallMatrix> {
        let n = center.len();
        BallMatrix::new(rows, cols, center, vec![0.0; n])
    }
    pub fn at(&self, i: usize, j: usize) -> (f64, f64) {
        let k = i * self.cols + j;
        (self.center[k], self.radius[k])
    }
    /// Shape matches and every element is either finite (`r >= 0`) or the
    /// canonical `Entire` pair `(0.0, +inf)`.
    pub fn valid(&self) -> bool {
        let len = match self.rows.checked_mul(self.cols) {
            Some(l) => l,
            None => return false,
        };
        self.center.len() == len
            && self.radius.len() == len
            && self.center.iter().zip(&self.radius).all(|(&c, &r)| {
                if r == f64::INFINITY {
                    c.to_bits() == 0 // canonical Entire: +0.0 center
                } else {
                    c.is_finite() && r.is_finite() && is_nonneg_bits(r)
                }
            })
    }
    fn is_entire_at(&self, k: usize) -> bool {
        self.radius[k] == f64::INFINITY
    }
    fn is_zero_point_at(&self, k: usize) -> bool {
        is_zero_bits(self.center[k]) && is_zero_bits(self.radius[k])
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemmOptions {
    /// Requested radius bound per element; enables exact-center recomputation.
    pub target_radius: Option<f64>,
    /// Output tile edge for the early-exit guard.
    pub tile: usize,
    /// Allow the AVX2/FMA center kernel (x86_64 + std, detected at run time).
    pub allow_simd: bool,
}

impl Default for GemmOptions {
    fn default() -> Self {
        GemmOptions { target_radius: None, tile: 32, allow_simd: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmPath {
    /// Layer 0 FMA centers + FP32 radii (+ selective exact recomputation)
    Layer0,
    /// every element via Layer 1 (guard failed / no std / N too large)
    ExactOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmReport {
    pub path: GemmPath,
    pub simd: bool,
    pub tiles_total: usize,
    pub tiles_skipped: usize,
    pub elements_recomputed: usize,
}

/// Higham factor `g = N u / (1 - N u)` rounded up (`None` if `N u >= 1`).
pub fn higham_g(n: usize) -> Option<f64> {
    let nu = n as f64 * U64; // exact for n < 2^53
    if nu >= 1.0 {
        return None;
    }
    Some(up(nu / (1.0 - nu))) // 1 - nu is exact
}

/// Dynamic FP32 multiplier `μ(N) = 1 / (1 - (N+4) u32)` rounded up (`N < 2^22`).
pub fn mu(n: usize) -> Option<f64> {
    if n >= 1 << 22 {
        return None;
    }
    let x = (n as f64 + 4.0) * U32;
    Some(up(1.0 / (1.0 - x)))
}

/// Upward f64 → f32 conversion with the `2^-55` positive floor.
fn f32_up(x: f64) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut f = x as f32;
    if (f as f64) < x {
        f = f.next_up();
    }
    f.max(F32_FLOOR)
}

fn fma64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(feature = "std"))]
    {
        a * b + c // never reached: Layer 0 is disabled without std
    }
}

fn fma32(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(feature = "std"))]
    {
        a * b + c // never reached: Layer 0 is disabled without std
    }
}

fn dot_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut c = 0.0;
    for k in 0..a.len() {
        c = fma64(a[k], b[k], c);
    }
    c
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f64], b: &[f64]) -> f64 {
    use core::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut k = 0;
    // SAFETY: all loads stay inside `a[..n]`, `b[..n]`; AVX2+FMA are enabled.
    let lanes = unsafe {
        let mut acc = _mm256_setzero_pd();
        while k + 4 <= n {
            let va = _mm256_loadu_pd(a.as_ptr().add(k));
            let vb = _mm256_loadu_pd(b.as_ptr().add(k));
            acc = _mm256_fmadd_pd(va, vb, acc);
            k += 4;
        }
        let mut l = [0f64; 4];
        _mm256_storeu_pd(l.as_mut_ptr(), acc);
        l
    };
    let mut s = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    while k < n {
        s = a[k].mul_add(b[k], s);
        k += 1;
    }
    s
}

/// Four dot products `a·b[c]` with exactly the arithmetic of [`dot_avx2`]
/// per column (same lane split, combine order and tail), interleaved so the
/// four FMA chains hide each other's latency (review P4). Bit-identical to
/// four separate `dot_avx2` calls.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_avx2(a: &[f64], b: [&[f64]; 4]) -> [f64; 4] {
    use core::arch::x86_64::*;
    let n = a.len();
    debug_assert!(b.iter().all(|c| c.len() == n));
    let mut k = 0;
    // SAFETY: all loads stay inside `a[..n]` and `b[c][..n]`; AVX2+FMA are enabled.
    let lanes = unsafe {
        let mut acc = [_mm256_setzero_pd(); 4];
        while k + 4 <= n {
            let va = _mm256_loadu_pd(a.as_ptr().add(k));
            for c in 0..4 {
                let vb = _mm256_loadu_pd(b[c].as_ptr().add(k));
                acc[c] = _mm256_fmadd_pd(va, vb, acc[c]);
            }
            k += 4;
        }
        let mut l = [[0f64; 4]; 4];
        for c in 0..4 {
            _mm256_storeu_pd(l[c].as_mut_ptr(), acc[c]);
        }
        l
    };
    let mut out = [0f64; 4];
    for c in 0..4 {
        let l = lanes[c];
        let mut s = (l[0] + l[1]) + (l[2] + l[3]);
        let mut kk = k;
        while kk < n {
            s = a[kk].mul_add(b[c][kk], s);
            kk += 1;
        }
        out[c] = s;
    }
    out
}

/// FP32 radius sums `s[i·p + j] = Σ_k fma(A'[i,k], T'[k,j], U'[i,k]·V'[k,j])`,
/// `k` ascending from `+0` — exactly the per-element sequence of the scalar
/// loop, vectorised across 32 columns (8 lanes × 4 independent chains).
/// Each lane performs the same IEEE single-precision operations in the same
/// order as the scalar code, so the sums are bit-identical (review P4).
/// `v_t`, `t_t` are stored `k`-major (`[k·p + j]`).
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn radius_sums_avx2(dims: (usize, usize, usize), a_s: &[f32], u_s: &[f32], v_t: &[f32], t_t: &[f32], s: &mut [f32]) {
    use core::arch::x86_64::*;
    let (m, n, p) = dims;
    assert!(a_s.len() >= m * n && u_s.len() >= m * n && v_t.len() >= n * p && t_t.len() >= n * p && s.len() >= m * p);
    for i in 0..m {
        let mut j = 0;
        // SAFETY: every load/store index is `< n·p` (`k·p + j + 8q + 8 <= k·p + p`)
        // or `< m·p` for `s`, checked by the assert above; AVX2+FMA are enabled.
        unsafe {
            while j + 32 <= p {
                let mut acc = [_mm256_setzero_ps(); 4];
                for k in 0..n {
                    let a = _mm256_set1_ps(*a_s.get_unchecked(i * n + k));
                    let u = _mm256_set1_ps(*u_s.get_unchecked(i * n + k));
                    let base = k * p + j;
                    for (q, acc_q) in acc.iter_mut().enumerate() {
                        let v = _mm256_loadu_ps(v_t.as_ptr().add(base + 8 * q));
                        let t = _mm256_loadu_ps(t_t.as_ptr().add(base + 8 * q));
                        *acc_q = _mm256_add_ps(*acc_q, _mm256_fmadd_ps(a, t, _mm256_mul_ps(u, v)));
                    }
                }
                for (q, acc_q) in acc.iter().enumerate() {
                    _mm256_storeu_ps(s.as_mut_ptr().add(i * p + j + 8 * q), *acc_q);
                }
                j += 32;
            }
            while j + 8 <= p {
                let mut acc = _mm256_setzero_ps();
                for k in 0..n {
                    let a = _mm256_set1_ps(*a_s.get_unchecked(i * n + k));
                    let u = _mm256_set1_ps(*u_s.get_unchecked(i * n + k));
                    let v = _mm256_loadu_ps(v_t.as_ptr().add(k * p + j));
                    let t = _mm256_loadu_ps(t_t.as_ptr().add(k * p + j));
                    acc = _mm256_add_ps(acc, _mm256_fmadd_ps(a, t, _mm256_mul_ps(u, v)));
                }
                _mm256_storeu_ps(s.as_mut_ptr().add(i * p + j), acc);
                j += 8;
            }
        }
        while j < p {
            let mut x = 0f32;
            for k in 0..n {
                x += a_s[i * n + k].mul_add(t_t[k * p + j], u_s[i * n + k] * v_t[k * p + j]);
            }
            s[i * p + j] = x;
            j += 1;
        }
    }
}

/// Portable form of [`radius_sums_avx2`] (same per-element sequence).
fn radius_sums_scalar(dims: (usize, usize, usize), a_s: &[f32], u_s: &[f32], v_t: &[f32], t_t: &[f32], s: &mut [f32]) {
    let (m, n, p) = dims;
    for i in 0..m {
        let srow = &mut s[i * p..(i + 1) * p];
        for k in 0..n {
            let (a, u) = (a_s[i * n + k], u_s[i * n + k]);
            let (vrow, trow) = (&v_t[k * p..(k + 1) * p], &t_t[k * p..(k + 1) * p]);
            for j in 0..p {
                srow[j] += fma32(a, trow[j], u * vrow[j]);
            }
        }
    }
}

fn simd_available() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        false
    }
}

fn dot_center(a: &[f64], b: &[f64], simd: bool) -> f64 {
    // SIMD depth is <= N/4 + 5 <= N for N >= 16, so γ_N still bounds the error.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if simd && a.len() >= 16 {
        // SAFETY: `simd` is only true after run-time detection of AVX2 and FMA.
        return unsafe { dot_avx2(a, b) };
    }
    let _ = simd;
    dot_scalar(a, b)
}

/// Exact Layer 1 element: center rounded to nearest, radius = exact input
/// enclosure + exact center rounding error, rounded up once.
fn exact_element(a: &BallMatrix, bt_c: &[f64], bt_r: &[f64], i: usize) -> Result<(f64, f64), RPsiStatus> {
    let n = a.cols;
    let mut cacc = ExactIntAcc::new();
    let mut racc = ExactIntAcc::new();
    for k in 0..n {
        let (ac, ar) = (a.center[i * n + k], a.radius[i * n + k]);
        let (bc, br) = (bt_c[k], bt_r[k]);
        cacc.add_product(ac, bc)?;
        if !is_zero_bits(ar) {
            racc.add_product(ar, bc.abs())?;
            racc.add_product(ar, br)?;
        }
        if !is_zero_bits(br) {
            racc.add_product(ac.abs(), br)?;
        }
    }
    let c_exact = cacc.value();
    let c = c_exact.to_f64(RoundingMode::Rne);
    if !c.is_finite() {
        return Ok((0.0, f64::INFINITY));
    }
    let err = (&c_exact - &BigRat::from_f64(c).unwrap_or_default()).abs();
    let r = (racc.value() + err).to_f64(RoundingMode::Ru);
    Ok((c, r))
}

/// Post-certified mixed-precision GEMM.
///
/// `Entire` inputs propagate: `C[i,j]` is `Entire` iff some `k` pairs an
/// `Entire` factor with a factor that is not the exact point `0`
/// (`Entire · 0 = 0`). Non-finite intermediate results never leak: they are
/// recomputed exactly, and anything still unrepresentable becomes the canonical
/// `Entire` pair `(0.0, +inf)`.
pub fn gemm_certified(a: &BallMatrix, b: &BallMatrix, opts: &GemmOptions) -> RPsiOutcome<(BallMatrix, GemmReport)> {
    if a.cols != b.rows || !a.valid() || !b.valid() || opts.tile == 0 {
        return RPsiOutcome::fail(RPsiStatus::InvalidInput);
    }
    let a_inf: Vec<usize> = (0..a.radius.len()).filter(|&k| a.is_entire_at(k)).collect();
    let b_inf: Vec<usize> = (0..b.radius.len()).filter(|&k| b.is_entire_at(k)).collect();
    if a_inf.is_empty() && b_inf.is_empty() {
        return gemm_finite(a, b, opts);
    }
    let (m, n, p) = (a.rows, a.cols, b.cols);
    let mut mask = vec![false; m * p];
    for &idx in &a_inf {
        let (i, k) = (idx / n, idx % n);
        for j in 0..p {
            if !b.is_zero_point_at(k * p + j) {
                mask[i * p + j] = true;
            }
        }
    }
    for &idx in &b_inf {
        let (k, j) = (idx / p, idx % p);
        for i in 0..m {
            if !a.is_zero_point_at(i * n + k) {
                mask[i * p + j] = true;
            }
        }
    }
    // Entire elements → exact point 0: their products with exact zeros are 0,
    // every other product they touch is masked to Entire below.
    let sanitize = |x: &BallMatrix, inf: &[usize]| {
        let mut y = x.clone();
        for &k in inf {
            y.center[k] = 0.0;
            y.radius[k] = 0.0;
        }
        y
    };
    let out = gemm_finite(&sanitize(a, &a_inf), &sanitize(b, &b_inf), opts);
    let (mut res, report) = match out.value {
        Some(v) => v,
        None => return out,
    };
    for (k, &e) in mask.iter().enumerate() {
        if e {
            res.center[k] = 0.0;
            res.radius[k] = f64::INFINITY;
        }
    }
    let diag = if mask.iter().any(|&e| e) { DiagInfo::new(Provenance::RangeWidened, false, out.diag.flags) } else { out.diag };
    RPsiOutcome::ok((res, report), diag)
}

/// [`gemm_certified`] for inputs without `Entire` elements.
fn gemm_finite(a: &BallMatrix, b: &BallMatrix, opts: &GemmOptions) -> RPsiOutcome<(BallMatrix, GemmReport)> {
    let (m, n, p) = (a.rows, a.cols, b.cols);
    // column-major copies of B for contiguous access
    let mut bt_c = vec![0.0; n * p];
    let mut bt_r = vec![0.0; n * p];
    for k in 0..n {
        for j in 0..p {
            bt_c[j * n + k] = b.center[k * p + j];
            bt_r[j * n + k] = b.radius[k * p + j];
        }
    }
    let has_input_radius = a.radius.iter().chain(b.radius.iter()).any(|&r| !is_zero_bits(r));
    let layer0 = cfg!(feature = "std") && check_fpu_env() && n > 0 && higham_g(n).is_some() && mu(n).is_some();
    let simd = layer0 && opts.allow_simd && simd_available();
    let mut out_c = vec![0.0; m * p];
    let mut out_r = vec![0.0; m * p];
    let mut report = GemmReport { path: GemmPath::ExactOnly, simd, tiles_total: 0, tiles_skipped: 0, elements_recomputed: 0 };

    if !layer0 {
        for i in 0..m {
            for j in 0..p {
                match exact_element(a, &bt_c[j * n..(j + 1) * n], &bt_r[j * n..(j + 1) * n], i) {
                    Ok((c, r)) => {
                        out_c[i * p + j] = c;
                        out_r[i * p + j] = r;
                    }
                    Err(s) => return RPsiOutcome::fail(s),
                }
            }
        }
    } else {
        report.path = GemmPath::Layer0;
        let g = higham_g(n).unwrap_or(f64::INFINITY);
        let muv = mu(n).unwrap_or(f64::INFINITY);
        // ── centers ──
        for i in 0..m {
            let arow = &a.center[i * n..(i + 1) * n];
            let mut j = 0;
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            if simd && n >= 16 {
                while j + 4 <= p {
                    let col = |c: usize| &bt_c[(j + c) * n..(j + c + 1) * n];
                    // SAFETY: `simd` is only true after run-time detection of AVX2 and FMA.
                    let v = unsafe { dot4_avx2(arow, [col(0), col(1), col(2), col(3)]) };
                    out_c[i * p + j..i * p + j + 4].copy_from_slice(&v);
                    j += 4;
                }
            }
            while j < p {
                out_c[i * p + j] = dot_center(arow, &bt_c[j * n..(j + 1) * n], simd);
                j += 1;
            }
        }
        // ── radii: row/col normalised FP32 ──
        let mut u_s = vec![0f32; m * n];
        let mut a_s = vec![0f32; m * n];
        let mut row_e = vec![0i64; m];
        let mut row_bad = vec![false; m];
        for i in 0..m {
            let mut mx = 0.0f64;
            let mut uu = vec![0.0f64; n];
            for k in 0..n {
                let ac = a.center[i * n + k].abs();
                uu[k] = add_up(a.radius[i * n + k], mul_up(g, ac));
                mx = mx.max(uu[k]).max(ac);
            }
            if !mx.is_finite() {
                row_bad[i] = true;
                continue;
            }
            if is_zero_bits(mx) {
                continue;
            }
            row_e[i] = exp_of(mx) as i64;
            for k in 0..n {
                u_s[i * n + k] = f32_up(scale_f64_up(uu[k], -row_e[i]));
                a_s[i * n + k] = f32_up(scale_f64_up(a.center[i * n + k].abs(), -row_e[i]));
            }
        }
        // k-major (`[k·p + j]`) so the radius kernel reads columns contiguously
        let mut v_t = vec![0f32; n * p];
        let mut t_t = vec![0f32; n * p];
        let mut col_e = vec![0i64; p];
        let mut col_bad = vec![false; p];
        for j in 0..p {
            let mut mx = 0.0f64;
            let mut vv = vec![0.0f64; n];
            for k in 0..n {
                vv[k] = add_up(bt_c[j * n + k].abs(), bt_r[j * n + k]);
                mx = mx.max(vv[k]);
            }
            if !mx.is_finite() {
                col_bad[j] = true;
                continue;
            }
            if is_zero_bits(mx) {
                continue;
            }
            col_e[j] = exp_of(mx) as i64;
            for k in 0..n {
                v_t[k * p + j] = f32_up(scale_f64_up(vv[k], -col_e[j]));
                t_t[k * p + j] = f32_up(scale_f64_up(bt_r[j * n + k], -col_e[j]));
            }
        }
        let underflow_term = up((2 * n) as f64 * f64::from_bits(1));
        // per element: s = Σ_k fma(A', T', U'·V') in FP32, k ascending; the
        // AVX2 kernel is bit-identical to the scalar loop, so it does not
        // depend on `allow_simd` (which only selects the center kernel)
        let mut sums = vec![0f32; m * p];
        let dims = (m, n, p);
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        let vectorised = simd_available();
        #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
        let vectorised = false;
        if vectorised {
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            // SAFETY: AVX2 and FMA were detected at run time.
            unsafe {
                radius_sums_avx2(dims, &a_s, &u_s, &v_t, &t_t, &mut sums)
            };
        } else {
            radius_sums_scalar(dims, &a_s, &u_s, &v_t, &t_t, &mut sums);
        }
        for i in 0..m {
            for j in 0..p {
                let idx = i * p + j;
                if row_bad[i] || col_bad[j] || !out_c[idx].is_finite() {
                    out_r[idx] = f64::INFINITY;
                    continue;
                }
                let scaled = scale_f64_up(mul_up(sums[idx] as f64, muv), row_e[i] + col_e[j]);
                out_r[idx] = add_up(scaled, underflow_term);
            }
        }
        // ── tile early-exit guard + selective exact recomputation ──
        // Two kinds of elements need work. Non-finite ones (FP overflow in the
        // center or radius) are *not* valid wide balls and are always recomputed
        // exactly. Finite ones above the target are skipped as a tile when even
        // the input-radius lower bound of every one of them exceeds the target
        // (the exact path could not meet it either; the wide ball stays valid).
        let tile = opts.tile;
        for ti in (0..m).step_by(tile) {
            for tj in (0..p).step_by(tile) {
                report.tiles_total += 1;
                let mut nonfinite: Vec<(usize, usize)> = Vec::new();
                let mut over: Vec<(usize, usize)> = Vec::new();
                let mut min_lb = f64::INFINITY;
                for i in ti..(ti + tile).min(m) {
                    for j in tj..(tj + tile).min(p) {
                        let idx = i * p + j;
                        if !out_r[idx].is_finite() || !out_c[idx].is_finite() {
                            nonfinite.push((i, j));
                            continue;
                        }
                        if !matches!(opts.target_radius, Some(w) if out_r[idx] > w) {
                            continue;
                        }
                        // direct input-radius lower estimate (no rounding term)
                        let mut lb = 0.0;
                        if has_input_radius {
                            for k in 0..n {
                                let (ac, ar) = (a.center[i * n + k].abs(), a.radius[i * n + k]);
                                let (bc, br) = (bt_c[j * n + k].abs(), bt_r[j * n + k]);
                                lb += ar * bc + ac * br + ar * br;
                            }
                            lb *= 1.0 - 4.0 * (n as f64 + 2.0) * U64;
                        }
                        min_lb = min_lb.min(lb);
                        over.push((i, j));
                    }
                }
                if nonfinite.is_empty() && over.is_empty() {
                    continue;
                }
                let target = opts.target_radius.unwrap_or(f64::INFINITY);
                let skip_over = !over.is_empty() && min_lb > target;
                if skip_over {
                    report.tiles_skipped += 1; // finite wide balls are already certified
                    over.clear();
                }
                for (i, j) in nonfinite.into_iter().chain(over) {
                    match exact_element(a, &bt_c[j * n..(j + 1) * n], &bt_r[j * n..(j + 1) * n], i) {
                        Ok((c, r)) => {
                            out_c[i * p + j] = c;
                            out_r[i * p + j] = r;
                            report.elements_recomputed += 1;
                        }
                        Err(s) => return RPsiOutcome::fail(s),
                    }
                }
            }
        }
    }
    // canonical Entire encoding for anything still unrepresentable
    for (c, r) in out_c.iter_mut().zip(out_r.iter_mut()) {
        if !c.is_finite() || !r.is_finite() {
            *c = 0.0;
            *r = f64::INFINITY;
        }
    }
    let all_finite = out_r.iter().all(|r| r.is_finite());
    let met = all_finite && opts.target_radius.map(|w| out_r.iter().all(|&r| r <= w)).unwrap_or(true);
    let prov = if out_r.iter().all(|&r| is_zero_bits(r)) {
        Provenance::Exact
    } else if !all_finite {
        Provenance::RangeWidened
    } else if has_input_radius {
        Provenance::InputDominated
    } else {
        Provenance::RoundingDominated
    };
    let res = BallMatrix { rows: m, cols: p, center: out_c, radius: out_r };
    RPsiOutcome::ok((res, report), DiagInfo::new(prov, met, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contains(c: f64, r: f64, exact: &BigRat) -> bool {
        (exact - &BigRat::from_f64(c).unwrap()).abs() <= BigRat::from_f64(r).unwrap()
    }

    #[test]
    fn gemm_encloses_exact_product() {
        let (m, n, p) = (5, 40, 3);
        let ac: Vec<f64> = (0..m * n).map(|i| ((i * 7919) % 97) as f64 / 13.0 - 3.0).collect();
        let bc: Vec<f64> = (0..n * p).map(|i| ((i * 104_729) % 89) as f64 / 7.0 - 6.0).collect();
        let ar: Vec<f64> = (0..m * n).map(|i| if i % 5 == 0 { 1e-12 } else { 0.0 }).collect();
        let a = BallMatrix::new(m, n, ac.clone(), ar.clone()).unwrap();
        let b = BallMatrix::from_points(n, p, bc.clone()).unwrap();
        let (cm, rep) = gemm_certified(&a, &b, &GemmOptions::default()).value.unwrap();
        // without `std` (no FMA) or a readable FPU state (i686, Miri, ...)
        // the exact path is the correct choice
        assert_eq!(rep.path, if cfg!(feature = "std") && check_fpu_env() { GemmPath::Layer0 } else { GemmPath::ExactOnly });
        for i in 0..m {
            for j in 0..p {
                let mut ex = BigRat::zero();
                for k in 0..n {
                    ex = ex + BigRat::from_f64(ac[i * n + k]).unwrap() * BigRat::from_f64(bc[k * p + j]).unwrap();
                }
                let (c, r) = cm.at(i, j);
                assert!(contains(c, r, &ex));
                // a point input at the boundary of the radius is still enclosed
                let wide = ex.clone() + BigRat::from_f64(ar[i * n] * bc[j].abs()).unwrap();
                assert!(contains(c, r, &wide) || ar[i * n] == 0.0);
            }
        }
    }

    #[test]
    fn target_radius_triggers_exact_recompute() {
        let a = BallMatrix::from_points(2, 3, vec![0.1, 0.2, 0.3, 1e16, 0.1, -1e16]).unwrap();
        let b = BallMatrix::from_points(3, 1, vec![1.0, 1.0, 1.0]).unwrap();
        let opts = GemmOptions { target_radius: Some(0.0), ..GemmOptions::default() };
        let (cm, rep) = gemm_certified(&a, &b, &opts).value.unwrap();
        assert!(rep.elements_recomputed >= 1 || rep.path == GemmPath::ExactOnly);
        let ex = BigRat::from_f64(1e16).unwrap() + BigRat::from_f64(0.1).unwrap() - BigRat::from_f64(1e16).unwrap();
        let (c, r) = cm.at(1, 0);
        assert!(contains(c, r, &ex));
        assert_eq!(c, 0.1);
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    fn next(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// Review P4: the vectorised kernels repeat each element's scalar
    /// operation sequence, so they agree bit for bit with their references.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn simd_kernels_match_references() {
        if !simd_available() {
            return;
        }
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let f32v = |s: &mut u64| f32::from_bits(next(s) as u32 % 0x1F00_0000 + 0x3000_0000); // ~5e-10 .. 2e9
        for &(m, n, p) in &[(1, 1, 1), (2, 3, 7), (3, 5, 8), (2, 17, 31), (4, 9, 32), (3, 33, 45), (2, 7, 77), (5, 64, 100)] {
            let a_s: Vec<f32> = (0..m * n).map(|_| f32v(&mut seed)).collect();
            let u_s: Vec<f32> = (0..m * n).map(|_| f32v(&mut seed)).collect();
            let v_t: Vec<f32> = (0..n * p).map(|_| f32v(&mut seed)).collect();
            let t_t: Vec<f32> = (0..n * p).map(|_| f32v(&mut seed)).collect();
            let (mut s1, mut s2) = (vec![0f32; m * p], vec![0f32; m * p]);
            radius_sums_scalar((m, n, p), &a_s, &u_s, &v_t, &t_t, &mut s1);
            // SAFETY: AVX2 and FMA were detected above.
            unsafe { radius_sums_avx2((m, n, p), &a_s, &u_s, &v_t, &t_t, &mut s2) };
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&s1), bits(&s2), "radius sums {m}x{n}x{p}");
        }
        let f64v = |s: &mut u64| (next(s) % 2_000_001) as f64 / 7.0 - 1e5 / 0.7;
        for n in [0usize, 1, 3, 4, 5, 15, 16, 17, 33, 64, 101] {
            let a: Vec<f64> = (0..n).map(|_| f64v(&mut seed)).collect();
            let cols: Vec<Vec<f64>> = (0..4).map(|_| (0..n).map(|_| f64v(&mut seed)).collect()).collect();
            // SAFETY: AVX2 and FMA were detected above.
            let four = unsafe { dot4_avx2(&a, [&cols[0], &cols[1], &cols[2], &cols[3]]) };
            for c in 0..4 {
                // SAFETY: as above.
                let one = unsafe { dot_avx2(&a, &cols[c]) };
                assert_eq!(four[c].to_bits(), one.to_bits(), "dot4 n = {n}, column {c}");
            }
        }
    }
}
