//! 코드 리뷰(docs/ko/CODE_REVIEW.md) 지적 사항의 회귀 테스트 — 공개 API만 사용.
//!
//! 각 테스트 이름의 접두어가 리뷰 항목 번호입니다 (H1, H2, M1–M4, L13).
//! 시간 측정은 하지 않습니다: 성능 회귀(M4)는 "이전 구현이라면 수 초가
//! 걸렸을 입력이 끝나기는 한다"와 결과의 정확성만 확인하고, 수치 측정은
//! `benches/core.rs` 몫입니다.

use rpsi10::bigint::BigRat;
use rpsi10::cold::{ColdRecord, T_MIN, T_ZERO};
use rpsi10::fpu_guard::{add_up, mul_up};
use rpsi10::gemm::{gemm_certified, BallMatrix, GemmOptions};
use rpsi10::hot::{HotLazy, HotScalar, HotTensor};
use rpsi10::ops::{self, ComplexBall};
use rpsi10::pack::pack;
use rpsi10::phase::{phase_index, PHASE_ENTIRE};
use rpsi10::{Collapse, Provenance, RPsiStatus, RoundingMode, TriBool, ValueKind};

fn rat(x: f64) -> BigRat {
    BigRat::from_f64(x).expect("finite")
}

/// `[lo, hi] ⊆ B(c, r)` for a binary64 ball (`r = +inf` = Entire).
fn f64_ball_covers(c: f64, r: f64, lo: &BigRat, hi: &BigRat) -> bool {
    if r == f64::INFINITY {
        return c.to_bits() == 0;
    }
    let (c, r) = (rat(c), rat(r));
    &c - &r <= *lo && *hi <= &c + &r
}

/// `x ∈ s` for a hot scalar.
fn hot_contains(s: &HotScalar, x: &BigRat) -> bool {
    match s.to_exact() {
        Some((c, r)) => (x - &c).abs() <= r,
        None => s.is_entire(),
    }
}

// ───────────────────────────────── H1 ─────────────────────────────────

/// Exact hull of `Σ_k A[i,k]·B[k,j]` over all points of the input balls.
fn exact_hull(a: &BallMatrix, b: &BallMatrix, i: usize, j: usize) -> (BigRat, BigRat) {
    let (mut lo, mut hi) = (BigRat::zero(), BigRat::zero());
    for k in 0..a.cols {
        let (ac, ar) = a.at(i, k);
        let (bc, br) = b.at(k, j);
        let (al, ah) = (rat(ac) - rat(ar), rat(ac) + rat(ar));
        let (bl, bh) = (rat(bc) - rat(br), rat(bc) + rat(br));
        let ps = [&al * &bl, &al * &bh, &ah * &bl, &ah * &bh];
        lo = lo + ps.iter().min().unwrap().clone();
        hi = hi + ps.iter().max().unwrap().clone();
    }
    (lo, hi)
}

/// 리뷰 재현 P1': 목표 반경을 주면 오버플로 원소가 조기 종료로 방치되어
/// `(inf, inf)`가 남고, 그 출력은 다시 입력으로 쓸 수 없었다.
#[test]
fn h1_gemm_target_radius_recomputes_overflowed_elements() {
    let a = BallMatrix::new(1, 2, vec![1e308, 1e308], vec![1e300, 0.0]).unwrap();
    let b = BallMatrix::from_points(2, 2, vec![10.0, 1e-10, -10.0, 0.0]).unwrap();
    for target in [None, Some(1.0), Some(0.0), Some(1e305)] {
        let opts = GemmOptions { target_radius: target, ..Default::default() };
        let out = gemm_certified(&a, &b, &opts);
        assert_eq!(out.status, RPsiStatus::Ok, "target {target:?}");
        let (c, _) = out.value.unwrap();
        assert!(c.valid(), "output must be a valid gemm input again (target {target:?})");
        for j in 0..2 {
            let (lo, hi) = exact_hull(&a, &b, 0, j);
            let (cc, cr) = c.at(0, j);
            assert!(f64_ball_covers(cc, cr, &lo, &hi), "element (0,{j}) target {target:?}: ({cc}, {cr})");
            // the exact value 1e309 - 1e309 ± 1e301 is finite: no Entire here
            assert!(cr.is_finite(), "element (0,{j}) degenerated to Entire (target {target:?})");
        }
        // feeding the result back in must work
        let again = gemm_certified(&c, &BallMatrix::from_points(2, 1, vec![1.0, 1.0]).unwrap(), &opts);
        assert_eq!(again.status, RPsiStatus::Ok);
    }
}

/// 진짜로 표현 범위를 넘는 원소는 정규형 Entire `(+0.0, +inf)`로 나와야 한다.
#[test]
fn h1_gemm_true_overflow_is_canonical_entire() {
    let a = BallMatrix::from_points(1, 2, vec![1e300, 1e300]).unwrap();
    let b = BallMatrix::from_points(2, 2, vec![1e300, 1.0, 1e300, 1.0]).unwrap();
    for target in [None, Some(0.0)] {
        let opts = GemmOptions { target_radius: target, ..Default::default() };
        let (c, _) = gemm_certified(&a, &b, &opts).value.unwrap();
        assert!(c.valid());
        let (c00, r00) = c.at(0, 0);
        assert_eq!((c00.to_bits(), r00), (0, f64::INFINITY), "2e600 must be canonical Entire");
        let (c01, r01) = c.at(0, 1);
        assert!(f64_ball_covers(c01, r01, &rat(2e300), &rat(2e300)));
    }
}

// ───────────────────────────────── H2 ─────────────────────────────────

/// 공개 API로는 불변식을 깨는 값을 만들 수 없고, 잘못된 입력은 패닉 대신
/// `None` / 상태 코드로 거부된다.
#[test]
fn h2_invalid_hot_values_are_rejected_without_panics() {
    assert!(HotScalar::new(1.0, 0.0, 0.0, 100, Provenance::Exact).is_none(), "phase out of range");
    assert!(HotScalar::new(1.0, 0.0, -1.0, 0, Provenance::Exact).is_none(), "negative radius");
    assert!(HotScalar::new(f64::NAN, 0.0, 0.0, 0, Provenance::Exact).is_none());
    assert!(HotScalar::new(1.0, 0.0, f64::NAN, 0, Provenance::Exact).is_none());
    // PHASE_ENTIRE is accepted and normalised, whatever the payload
    assert!(HotScalar::new(9.0, 9.0, 9.0, PHASE_ENTIRE, Provenance::Exact).unwrap().is_entire());
    // -0.0 is canonicalised
    let z = HotScalar::new(-0.0, 0.0, 0.5, 3, Provenance::InputDominated).unwrap();
    assert_eq!(z.h().to_bits(), 0);

    let mut t = HotTensor::zeros(3);
    assert_eq!(t.set(0, HotScalar::point(2.0).unwrap()), RPsiStatus::Ok);
    assert_eq!(t.is_pure_block(0), Some(true));
    assert_eq!(t.is_pure_block(1), None, "out-of-range block is None, not a panic");
    assert!(t.get(3).is_none(), "out-of-range get is None");
    assert!(HotTensor::from_f64(&[1.0, f64::NAN]).status != RPsiStatus::Ok);
}

// ───────────────────────────────── M1 ─────────────────────────────────

/// Stream-C 잔차(`lo ≠ 0`)가 있는 값으로 지연 위상 체인을 만들어도 유한하고
/// 정확값을 포함해야 한다 (이전에는 `lo`가 무시되거나 Entire로 퇴화).
#[test]
fn m1_lazy_chain_with_residual_stays_finite_and_sound() {
    let p = phase_index(1, -1) as u8;
    let c = BigRat::ratio(5, 3).unwrap() + BigRat::pow2(-63);
    let s = HotScalar::from_exact(&c, &BigRat::zero(), p).unwrap();
    assert!(s.lo() != 0.0, "test needs a Stream-C residual");
    let (sc, sr) = s.to_exact().unwrap();
    assert!(sr.is_zero() || sr <= BigRat::pow2(-100));

    let mut lz = HotLazy::from_scalar(&s).unwrap();
    let mut exact = sc.clone();
    for _ in 0..40 {
        lz.mul_assign(&s);
        exact = &exact * &sc;
        assert!(!lz.is_entire());
    }
    let out = lz.finish();
    assert!(out.is_finite());
    assert!(hot_contains(&out, &exact));
}

// ───────────────────────────────── M2 ─────────────────────────────────

fn next_down_pos(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        f64::from_bits(x.to_bits() - 1)
    }
}

/// `y` is the tightest upward bound of `exact`: `y >= exact` and the next
/// binary64 below `y` is `< exact`.
fn is_tight_upper(y: f64, exact: &BigRat) -> bool {
    rat(y) >= *exact && (y == 0.0 || rat(next_down_pos(y)) < *exact)
}

fn sample_subnormal_heavy(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    let s = *state;
    match s % 4 {
        0 => f64::from_bits(s >> 12 & ((1u64 << 52) - 1)),         // subnormal
        1 => f64::from_bits((1u64 << 52) | (s >> 12 & 0xFFFF)),      // smallest normals
        2 => f64::from_bits((((s >> 54) % 40) << 52) | (s & 0xFFFFF)), // tiny normals
        _ => f64::from_bits(((1023 + (s >> 58)) << 52) | (s >> 20 & 0xFFFFFFF)), // ~1..2^63
    }
}

/// 비정규수 피연산자는 정수 경로를 타므로 FPU 상태와 무관하게 정확히 올림된다.
#[test]
fn m2_add_up_mul_up_are_tight_on_subnormals() {
    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..4000 {
        let (a, b) = (sample_subnormal_heavy(&mut st), sample_subnormal_heavy(&mut st));
        let s = add_up(a, b);
        let p = mul_up(a, b);
        let (ea, eb) = (rat(a), rat(b));
        let es = &ea + &eb;
        let ep = &ea * &eb;
        assert!(rat(s) >= es, "add_up({a:e}, {b:e}) = {s:e} below exact");
        assert!(rat(p) >= ep, "mul_up({a:e}, {b:e}) = {p:e} below exact");
        if a < f64::MIN_POSITIVE || b < f64::MIN_POSITIVE {
            assert!(is_tight_upper(s, &es), "exact add path must be tight: {a:e} + {b:e} -> {s:e}");
            assert!(is_tight_upper(p, &ep), "exact mul path must be tight: {a:e} * {b:e} -> {p:e}");
        }
    }
    // the canonical counter-example: the product underflows below 2^-1074
    let t = f64::from_bits(1);
    assert_eq!(mul_up(t, 0.5), t);
    assert_eq!(mul_up(t, t), t);
    assert_eq!(add_up(t, t), f64::from_bits(2));
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod mxcsr {
    const FTZ: u32 = 1 << 15;
    const DAZ: u32 = 1 << 6;

    fn read() -> u32 {
        let mut x: u32 = 0;
        // SAFETY: stmxcsr stores the 32-bit MXCSR into the given local.
        unsafe { core::arch::asm!("stmxcsr [{}]", in(reg) &mut x, options(nostack)) };
        x
    }
    fn write(x: u32) {
        // SAFETY: ldmxcsr loads a value previously read from MXCSR with only the
        // FTZ/DAZ bits changed; both are valid control bits on every x86_64 CPU.
        unsafe { core::arch::asm!("ldmxcsr [{}]", in(reg) &x, options(nostack)) };
    }

    /// FTZ/DAZ 하에서도 `add_up`/`mul_up`은 올바른 상계를 낸다 (리뷰 M2).
    /// MXCSR은 단언 *전에* 복원한다: 실패한 단언이 FTZ를 켠 채로 스레드를
    /// 남기지 않도록.
    #[test]
    fn m2_directed_helpers_are_sound_under_ftz_daz() {
        use super::*;
        use rpsi10::fpu_guard::check_fpu_env;
        use std::hint::black_box;
        let a = f64::from_bits(3); // subnormal
        let b = 0.75f64;
        let tiny = f64::MIN_POSITIVE; // product with b lands in subnormal range
        let saved = read();
        write(saved | FTZ | DAZ);
        let env_ok = check_fpu_env();
        let s = black_box(add_up(black_box(a), black_box(a)));
        let p = black_box(mul_up(black_box(tiny), black_box(b)));
        let q = black_box(mul_up(black_box(a), black_box(b)));
        write(saved);
        // assertions only after MXCSR is restored
        assert!(!env_ok, "check_fpu_env must detect FTZ/DAZ");
        assert!(check_fpu_env());
        assert!(rat(s) >= rat(a) + rat(a) && s > 0.0, "add_up under DAZ: {s:e}");
        assert!(rat(p) >= rat(tiny) * rat(b) && p > 0.0, "mul_up under FTZ: {p:e}");
        assert!(rat(q) >= rat(a) * rat(b) && q > 0.0, "mul_up under DAZ: {q:e}");
    }
}

// ───────────────────────────────── M3 ─────────────────────────────────

/// `[0.5,1.5]+i[0.5,1.5]`의 제곱: 직접 공식은 실수부 `[-2,2]`(최적),
/// Karatsuba 형태는 의존성 손실로 `[-4,4]`.
#[test]
fn m3_complex_mul_direct_is_tight() {
    let x = pack(&rat(0.5), &rat(1.5)).value.unwrap();
    let z = ComplexBall::new(x, x);
    let d = z.mul(&z);
    let k = z.mul_karatsuba(&z);
    assert_eq!(d.status, RPsiStatus::Ok);
    assert_eq!(k.status, RPsiStatus::Ok);
    let (d, k) = (d.value.unwrap(), k.value.unwrap());
    let (dl, dh) = d.re.endpoints().unwrap();
    let (kl, kh) = k.re.endpoints().unwrap();
    assert!(dl <= rat(-2.0) && rat(2.0) <= dh, "direct must enclose [-2,2]");
    assert!(dh <= rat(2.0) + BigRat::pow2(-20), "direct real part must be tight: hi = {dh:?}");
    assert!(kh >= rat(4.0) - BigRat::pow2(-20) && kl <= rat(-4.0) + BigRat::pow2(-20), "karatsuba is [-4,4]");
    // imaginary part: 2ab with a,b ∈ [0.5,1.5] → [0.5, 4.5]
    let (il, ih) = d.im.endpoints().unwrap();
    assert!(il <= rat(0.5) && rat(4.5) <= ih && ih <= rat(4.5) + BigRat::pow2(-20));
    // special values
    let e = ComplexBall::new(ColdRecord::entire(), ColdRecord::zero());
    let zero = ComplexBall::new(ColdRecord::zero(), ColdRecord::zero());
    let ez = e.mul(&zero).value.unwrap();
    assert!(ez.re.is_zero_point() && ez.im.is_zero_point(), "Entire · 0 = 0");
    let mut bad = x;
    bad.n_abs = 2; // non-canonical
    assert_eq!(ComplexBall::new(bad, x).mul(&z).status, RPsiStatus::InvalidInput);
}

// ───────────────────────────────── M4 ─────────────────────────────────

/// 이전 구현은 `1e-100000`에 약 1.4초(릴리스)가 걸렸다. 지금은 크기 상계만으로
/// 결정되므로 즉시 끝나야 하며, 결과는 여전히 정확값을 포함한다.
#[test]
fn m4_extreme_decimal_literals_are_decided_by_magnitude() {
    let tiny = ops::decimal("1e-100000");
    assert_eq!(tiny.status, RPsiStatus::Ok);
    let t = tiny.value.unwrap();
    assert_eq!(t.kind, ValueKind::Finite);
    assert_eq!((t.n_abs, t.t, t.h), (0, T_MIN, 1u32 << 31), "zero centre, r = 2^T_MIN");
    let (lo, hi) = t.endpoints().unwrap();
    assert!(lo < BigRat::zero() && BigRat::zero() < hi);

    let huge = ops::decimal("1e100000");
    assert_eq!(huge.status, RPsiStatus::Ok);
    assert_eq!(huge.value.unwrap().kind, ValueKind::Entire);
    let neg = ops::decimal("-1e100000");
    assert_eq!(neg.value.unwrap().kind, ValueKind::Entire);

    // values near the thresholds still take the exact path and enclose exactly
    for s in ["1e-6000", "1e6000", "-3.25e-9000", "7e9000", "0.000000001e-9020"] {
        let o = ops::decimal(s);
        assert_eq!(o.status, RPsiStatus::Ok, "{s}");
        let rec = o.value.unwrap();
        let exact = BigRat::from_decimal_str(s).unwrap();
        assert_eq!(ops::contains(&rec, &exact), TriBool::True, "{s} must enclose its exact value");
    }
    // a long mantissa in the threshold band
    let long = format!("1.{}e-9030", "3".repeat(400));
    let rec = ops::decimal(&long).value.unwrap();
    assert_eq!(ops::contains(&rec, &BigRat::from_decimal_str(&long).unwrap()), TriBool::True);
}

// ───────────────────────────────── L13 ─────────────────────────────────

/// 비정규 레코드는 술어에서 "정보 없음"으로 처리된다 (패닉/거짓 확정 금지).
#[test]
fn l13_non_canonical_records_give_no_information() {
    let bad = ColdRecord { kind: ValueKind::Finite, sign: 0, a: 0, b: 0, d: 0, n_abs: 2, t: T_ZERO, h: 0 };
    assert!(!bad.is_canonical());
    let one = ops::decimal("1").value.unwrap();
    assert!(!ops::precision_met_abs(&bad, &BigRat::one()));
    assert!(!ops::precision_met_rel(&bad, 10));
    assert_eq!(ops::cmp_lt(&bad, &one), TriBool::Unknown);
    assert_eq!(ops::cmp_lt(&one, &bad), TriBool::Unknown);
    assert_eq!(ops::contains(&bad, &BigRat::from_i64(2)), TriBool::Unknown);
    assert_eq!(ops::collapse(&bad, RoundingMode::Rne), Collapse::Entire);
    assert_eq!(ops::add(&bad, &one).status, RPsiStatus::InvalidInput);
}
