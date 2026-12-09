//! 하드웨어 RNE/FTZ/DAZ 검사 및 TwoProd 지수 가드 (spec §3.4, Rust spec §7.1).
//!
//! **Theorem 3.** For binary64 RNE, `p = RN(ab)`, `e = fma(a, b, -p)` satisfies
//! `ab = p + e` exactly only if neither `p` nor `e` underflows/overflows.
//! Counter-example: `a = b = (1 + 2^-52) 2^-511` gives `e = 0` although
//! `ab - p = 2^-1126`. The guard below therefore admits only normal inputs with
//! `-969 <= exp(a) + exp(b) <= 970` under RNE with FTZ = DAZ = 0.

/// Raw bit pattern of `x`, hidden from the optimizer (a value barrier).
///
/// LLVM compiles under the default FP environment (`denormal-fp-math=ieee`)
/// and rewrites integer bit tests on a bitcast float into float compares: it
/// turned `x.to_bits() << 1 == 0` into `ucomisd x, 0.0`, which under DAZ is
/// **true for a subnormal** `x` (found by the review regression test
/// `m2_directed_helpers_are_sound_under_ftz_daz`). Passing the bits through an
/// empty `asm!` block makes them opaque, so every classification built on
/// `opaque_bits` stays an integer operation whatever MXCSR / FPCR say. The
/// block emits no instruction; it only blocks that rewrite.
#[inline(always)]
pub(crate) fn opaque_bits(x: f64) -> u64 {
    opaque_u64(x.to_bits())
}

/// Bit patterns of a binary64 slice, read from memory as integers: no float
/// value is formed, so neither FTZ/DAZ nor float-compare folding can reach
/// them, and block scans (U9) need no per-element barrier.
#[inline(always)]
pub(crate) fn bits_of(x: &[f64]) -> &[u64] {
    // SAFETY: `f64` and `u64` have the same size and alignment and every bit
    // pattern is a valid `u64`; the shared borrow keeps the memory alive.
    unsafe { core::slice::from_raw_parts(x.as_ptr().cast::<u64>(), x.len()) }
}

/// `f32` counterpart of [`opaque_bits`] (the bits are widened as integers, never
/// through an `f32 -> f64` conversion, which DAZ would also flush).
#[inline(always)]
pub(crate) fn opaque_bits_f32(x: f32) -> u32 {
    opaque_u64(x.to_bits() as u64) as u32
}

#[inline(always)]
fn opaque_u64(#[allow(unused_mut)] mut b: u64) -> u64 {
    #[cfg(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64", target_arch = "loongarch64")))]
    // SAFETY: an empty template with one 64-bit register operand: no
    // instruction, no memory access, no flags; `b` is returned unchanged.
    unsafe {
        core::arch::asm!("/* {0} */", inout(reg) b, options(pure, nomem, nostack, preserves_flags));
    }
    #[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64", target_arch = "loongarch64"))))]
    {
        b = core::hint::black_box(b);
    }
    b
}

/// `x` is `±0.0`, judged on the (opaque) bit pattern. Under DAZ `x == 0.0` is
/// true for every subnormal, and LLVM would compile a plain bit test into that
/// very compare (see [`opaque_bits`]); use this for every zero test whose
/// answer affects soundness.
#[inline(always)]
pub(crate) fn is_zero_bits(x: f64) -> bool {
    opaque_bits(x) << 1 == 0
}

/// `f32` counterpart of [`is_zero_bits`].
#[inline(always)]
pub(crate) fn is_zero_bits_f32(x: f32) -> bool {
    opaque_bits_f32(x) << 1 == 0
}

/// Sign bit clear (`+0.0`, positive numbers, `+inf`, positive NaN) or `-0.0`:
/// the DAZ-proof form of `x >= 0.0` for values already known not to be NaN.
#[inline(always)]
pub(crate) fn is_nonneg_bits(x: f64) -> bool {
    let b = opaque_bits(x);
    b >> 63 == 0 || b << 1 == 0
}

/// Sign bit clear and not zero (positive subnormals included): the DAZ-proof
/// form of `x > 0.0` for values already known not to be NaN.
#[inline(always)]
pub(crate) fn is_pos_bits(x: f64) -> bool {
    (opaque_bits(x) as i64) > 0
}

/// `floor(log2 |x|)` for finite non-zero `x`; a very negative sentinel for `0`
/// and for non-finite inputs.
pub fn exp_of(x: f64) -> i32 {
    let bits = opaque_bits(x);
    let e = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    match e {
        0x7FF => i32::MIN / 2,
        0 if frac == 0 => i32::MIN / 2,
        0 => -1074 + (63 - frac.leading_zeros() as i32),
        _ => e - 1023,
    }
}

/// True iff `x` is a finite *normal* binary64 (`E >= 1`).
pub fn is_normal(x: f64) -> bool {
    let e = (opaque_bits(x) >> 52) & 0x7FF;
    e != 0 && e != 0x7FF
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn read_mxcsr() -> u32 {
    let mut csr: u32 = 0;
    // SAFETY: `stmxcsr` stores the 32-bit MXCSR register to the given valid,
    // writable, properly aligned `u32`; it has no other side effects.
    unsafe {
        core::arch::asm!("stmxcsr [{}]", in(reg) &mut csr as *mut u32, options(nostack, preserves_flags));
    }
    csr
}

/// FPU environment check: RNE active, FTZ and DAZ (x86_64) / FZ (AArch64) off.
/// Unknown architectures (and Miri, which cannot run the register reads)
/// report `false`, so every fast path falls back to the exact integer layers.
pub fn check_fpu_env() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        let csr = read_mxcsr();
        let rc = (csr >> 13) & 0b11;
        let ftz = (csr >> 15) & 1;
        let daz = (csr >> 6) & 1;
        rc == 0 && ftz == 0 && daz == 0
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        let fpcr: u64;
        // SAFETY: reading FPCR is side-effect free and always permitted at EL0.
        unsafe {
            core::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack, preserves_flags));
        }
        let rmode = (fpcr >> 22) & 0b11;
        let fz = (fpcr >> 24) & 1;
        rmode == 0 && fz == 0
    }
    #[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        false
    }
}

/// Whether a hardware FMA unit is present (diagnostic; `f64::mul_add` is correctly
/// rounded either way, so this only affects speed).
pub fn hw_fma_available() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("fma")
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(all(feature = "std", target_arch = "x86_64"), target_arch = "aarch64")))]
    {
        false
    }
}

/// Single-rounding fused multiply-add, when available (`std`).
#[inline]
pub fn fma(a: f64, b: f64, c: f64) -> Option<f64> {
    #[cfg(feature = "std")]
    {
        Some(a.mul_add(b, c))
    }
    #[cfg(not(feature = "std"))]
    {
        let _ = (a, b, c);
        None
    }
}

/// Guarded TwoProd: `Some((p, e))` with `a·b = p + e` exactly, or `None` to route
/// the pair to Layer 1 (`ExactIntAcc`).
///
/// Optimisation barriers: Rust never contracts `a * b` into an FMA nor
/// reassociates floating-point expressions (no fast-math), but the rounded
/// product `p` is additionally pinned with `black_box`, so neither constant
/// folding, LTO nor a cross-crate inliner can fuse `p` into the `fma` or prove
/// `e = 0`: `p` is materialised as a real RNE product before `fma(a, b, -p)`.
pub fn two_prod_guarded(a: f64, b: f64) -> Option<(f64, f64)> {
    use core::hint::black_box;
    if !is_normal(a) || !is_normal(b) {
        return None;
    }
    let s = exp_of(a) + exp_of(b);
    if !(-969..=970).contains(&s) || !check_fpu_env() {
        return None;
    }
    let (a, b) = (black_box(a), black_box(b));
    let p = black_box(a * b);
    let e = fma(a, b, -p)?;
    Some((p, e))
}

/// Knuth TwoSum: `a + b = s + e` exactly under RNE when `s` is finite.
#[inline]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = core::hint::black_box(a + b);
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// `RN(x)` bumped one ulp toward +inf: an upper bound of any single RNE result
/// whose exact value is `<=` the returned float.
///
/// `next_up(fl(x)) >= x` holds in every IEEE rounding mode (RN, RU, RD, RZ), as
/// long as `fl(x)` was not flushed (FTZ) or computed from flushed inputs (DAZ);
/// [`add_up`] / [`mul_up`] route exactly those cases to integer arithmetic.
#[inline]
pub fn up(x: f64) -> f64 {
    if x.is_nan() {
        f64::INFINITY
    } else {
        x.next_up()
    }
}

/// Biased exponent field `E` (0 = zero/subnormal, 0x7FF = inf/NaN).
#[inline]
fn biased_exp(x: f64) -> i32 {
    ((opaque_bits(x) >> 52) & 0x7FF) as i32
}

/// `RU((n + eps)·2^q)` for a 128-bit `n` plus a sticky bit (`eps in (0,1)` iff
/// `sticky`; software, FPU-independent). With `sticky` the caller must pass
/// `n >= 2^54`, so that the sticky part lies strictly below the rounding bit.
pub(crate) fn round_up_u128(n: u128, q: i64, sticky: bool) -> f64 {
    let bl = 128 - n.leading_zeros() as i64;
    if bl <= 64 {
        crate::bigint::round_scaled_to_f64(false, n as u64, q, sticky, crate::status::RoundingMode::Ru)
    } else {
        let s = (bl - 64) as u32;
        let st = sticky || n & ((1u128 << s) - 1) != 0;
        crate::bigint::round_scaled_to_f64(false, (n >> s) as u64, q + s as i64, st, crate::status::RoundingMode::Ru)
    }
}

/// Exact `RU(a + b)` for finite non-negative `a, b` (integer path).
#[cold]
fn add_up_exact(a: f64, b: f64) -> f64 {
    let (Some((_, ma, qa)), Some((_, mb, qb))) = (crate::bigint::decompose_f64(a), crate::bigint::decompose_f64(b)) else {
        return f64::INFINITY;
    };
    let ((mh, qh), (ml, ql)) = if qa >= qb { ((ma, qa), (mb, qb)) } else { ((mb, qb), (ma, qa)) };
    let s = (qh - ql) as u32;
    if s <= 64 {
        round_up_u128(((mh as u128) << s) + ml as u128, ql as i64, false)
    } else {
        // the smaller term lies strictly below the larger one's quantum
        round_up_u128((mh as u128) << 2, qh as i64 - 2, ml != 0)
    }
}

/// Exact `RU(a · b)` for finite non-negative `a, b` (integer path).
#[cold]
fn mul_up_exact(a: f64, b: f64) -> f64 {
    let (Some((_, ma, qa)), Some((_, mb, qb))) = (crate::bigint::decompose_f64(a), crate::bigint::decompose_f64(b)) else {
        return f64::INFINITY;
    };
    round_up_u128(ma as u128 * mb as u128, qa as i64 + qb as i64, false)
}

/// Upward-rounded `a + b` for non-negative operands. `x + 0` is exact and is
/// returned without a bump, so exactly-zero radii stay exactly zero.
///
/// **FPU-state independent.** The hardware path is taken only when both
/// operands are normal: then the sum is normal too (no FTZ flush) and no input
/// is read as zero (no DAZ effect), and `next_up` bounds it in every rounding
/// mode. A subnormal operand takes the exact integer path.
#[inline]
pub fn add_up(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::INFINITY;
    }
    if is_zero_bits(b) {
        return a;
    }
    if is_zero_bits(a) {
        return b;
    }
    if biased_exp(a) == 0 || biased_exp(b) == 0 {
        return add_up_exact(a, b);
    }
    up(a + b)
}

/// Upward-rounded `a * b` for non-negative operands.
///
/// **FPU-state independent.** The hardware path is taken only for normal
/// operands whose product is certainly normal (`exp(a) + exp(b) >= -1021`), so
/// neither FTZ nor DAZ can flush anything; everything else (subnormal inputs,
/// products near the underflow threshold) takes the exact integer path.
#[inline]
pub fn mul_up(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::INFINITY;
    }
    if is_zero_bits(a) || is_zero_bits(b) {
        return 0.0;
    }
    let (ea, eb) = (biased_exp(a), biased_exp(b));
    if ea == 0x7FF || eb == 0x7FF {
        return f64::INFINITY;
    }
    if ea == 0 || eb == 0 || (ea - 1023) + (eb - 1023) < -1021 {
        return mul_up_exact(a, b);
    }
    up(a * b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponent_helper() {
        assert_eq!(exp_of(1.0), 0);
        assert_eq!(exp_of(0.75), -1);
        assert_eq!(exp_of(f64::from_bits(1)), -1074);
        assert!(exp_of(0.0) < -2000);
        // the test harness runs under RNE without FTZ/DAZ; the register can
        // only be read on x86_64 / aarch64 (elsewhere, and under Miri, the
        // check reports `false` by design)
        let readable = cfg!(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")));
        assert_eq!(check_fpu_env(), readable);
    }

    #[test]
    fn guard_accepts_ordinary_products() {
        let r = two_prod_guarded(0.1, 0.3);
        if cfg!(feature = "std") && check_fpu_env() {
            let (p, e) = r.expect("with std and a checked FPU the guard must accept 0.1·0.3");
            assert_eq!(p, 0.1 * 0.3);
            assert!(e != 0.0);
        } else {
            // no FMA (`no_std`) or no readable FPU state (i686, Miri, ...):
            // every pair routes to Layer 1
            assert!(r.is_none());
        }
    }
}
