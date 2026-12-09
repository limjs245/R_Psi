//! 필수 구현 검증 테스트 스위트 T1–T8 (Rust spec §9).
//! All eight must pass for v10.0 conformance.

use rpsi10::acc::ExactIntAcc;
use rpsi10::bigint::{BigInt, BigRat};
use rpsi10::cold::{decode_frame, encode_frame, ColdRecord, T_ZERO};
use rpsi10::fpu_guard::two_prod_guarded;
use rpsi10::ops;
use rpsi10::pack::pack_point;
use rpsi10::status::{RPsiStatus, ValueKind};
use rpsi10::u9;

fn rat(x: f64) -> BigRat {
    BigRat::from_f64(x).unwrap()
}

/// T1 (FMA 반례): `a = b = (1 + 2^-52) 2^-511`.
#[test]
fn t1_fma_counterexample() {
    let a = f64::from_bits(((1023u64 - 511) << 52) | 1);
    assert_eq!(rat(a), BigRat::pow2(-511) + BigRat::pow2(-563));
    // the raw hardware EFT silently loses the 2^-1126 residual …
    let p = a * a;
    let e = a.mul_add(a, -p);
    assert_eq!(e, 0.0, "hardware FMA residual underflows (the counter-example)");
    // … so the guard must refuse it …
    assert!(two_prod_guarded(a, a).is_none());
    // … and Layer 1 restores the exact value.
    let mut acc = ExactIntAcc::new();
    acc.add_product(a, a).unwrap();
    assert_eq!(acc.value(), BigRat::pow2(-1022) + BigRat::pow2(-1073) + BigRat::pow2(-1126));
}

fn check_t2(m: &BigRat) {
    let o = pack_point(m);
    assert_eq!(o.status, RPsiStatus::Ok);
    let rec = o.value.unwrap();
    assert_eq!(rec.kind, ValueKind::Finite);
    let c = rec.center().unwrap();
    let r = rec.radius().unwrap();
    let (lo, hi) = rec.endpoints().unwrap();
    assert!(lo <= *m && *m <= hi, "enclosure");
    let bound = m.abs().mul_pow2(-112);
    assert!((&c - m).abs() <= bound, "centre relative error <= 2^-112");
    assert!(r <= bound, "radius relative <= 2^-112");
    assert!(rec.is_canonical());
}

/// T2 (`pack` 극단값): `3^3000 + 1` and `1 / (5^2000 + 1)`.
#[test]
fn t2_pack_extremes() {
    let m1 = BigRat::from_int(BigInt::from_u64(3).pow(3000) + BigInt::one());
    let m2 = BigRat::new(BigInt::one(), BigInt::from_u64(5).pow(2000) + BigInt::one()).unwrap();
    check_t2(&m1);
    check_t2(&m2);
    check_t2(&m1.negated());
}

/// T3 (십진 상쇄): `1e16 + 0.1 + 0.2 - 1e16 = 3/10` exactly.
///
/// Spec note: the spec's vector reads `n=3, a=-1, b=0, d=-1`, but §3.1 / Rust §3.1
/// require `gcd(|n|, 30) = 1` (records with `n % 3 == 0` must be rejected as
/// `InvalidInput`). The unique canonical encoding of `3/10` is therefore
/// `n=1, a=-1, b=1, d=-1`; both denote exactly `3/10`, which is asserted below.
#[test]
fn t3_decimal_cancellation() {
    let big = ops::decimal("1e16").value.unwrap();
    let s1 = ops::add(&big, &ops::decimal("0.1").value.unwrap()).value.unwrap();
    let s2 = ops::add(&s1, &ops::decimal("0.2").value.unwrap()).value.unwrap();
    let out = ops::sub(&s2, &big);
    assert_eq!(out.status, RPsiStatus::Ok);
    let r = out.value.unwrap();
    assert_eq!((r.sign, r.n_abs, r.a, r.b, r.d), (0, 1, -1, 1, -1));
    assert!(r.is_canonical());
    assert_eq!((r.t, r.h), (T_ZERO, 0), "r = 0");
    assert_eq!(r.center().unwrap(), BigRat::ratio(3, 10).unwrap());
}

/// T4 (`1/7` 포함).
#[test]
fn t4_one_seventh() {
    let r = ops::ratio(1, 7).value.unwrap();
    let (lo, hi) = r.endpoints().unwrap();
    let x = BigRat::ratio(1, 7).unwrap();
    assert!(lo <= x && x <= hi);
    assert!(r.radius().unwrap() > BigRat::zero());
}

/// T5 (와이어 CRC): decimal 0.1 one-record frame.
#[test]
fn t5_wire_crc() {
    let rec = ops::decimal("0.1").value.unwrap();
    let hex: String = rec.to_bytes().iter().map(|b| format!("{b:02x}")).collect();
    // kind=0 sign=0 | a=-1 | b=0 | d=-1 | n=1 (u128 LE) | t=-32768 | H=0 | reserved
    let want = concat!("0000", "ffff", "0000", "ffff", "01", "0000000000", "0000000000", "0000000000", "0080", "00000000", "0000");
    assert_eq!(want.len(), 64);
    assert_eq!(hex, want);
    let frame = encode_frame(&[rec]).value.unwrap();
    assert_eq!(frame.len(), 64);
    assert_eq!(decode_frame(&frame).value.unwrap(), vec![rec]);
    // 64 single-bit corruptions, deterministic positions covering header + payload
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..64 {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let bit = (state >> 33) as usize % (frame.len() * 8);
        let mut bad = frame.clone();
        bad[bit / 8] ^= 1 << (bit % 8);
        assert_eq!(decode_frame(&bad).status, RPsiStatus::InvalidInput, "bit {bit}");
    }
    // every reserved header byte non-zero → rejected
    for i in 16..32 {
        let mut bad = frame.clone();
        bad[i] = 0x01;
        assert_eq!(decode_frame(&bad).status, RPsiStatus::InvalidInput);
    }
    // record reserved bytes non-zero with a *valid* CRC → still rejected
    for i in [62usize, 63] {
        let mut bad = frame.clone();
        bad[i] = 0x80;
        let crc = rpsi10::cold::crc32_update(rpsi10::cold::crc32_update(0xFFFF_FFFF, &bad[0..12]), &bad[32..]) ^ 0xFFFF_FFFF;
        bad[12..16].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(decode_frame(&bad).status, RPsiStatus::InvalidInput);
    }
}

/// T6 (U9 음수 경계): `a1 = -1.0`, `a2 = next_up(-1.0)`.
#[test]
fn t6_u9_negative_boundary() {
    let a1 = -1.0f64;
    let a2 = a1.next_up();
    assert_eq!(rat(a2) - rat(a1), BigRat::pow2(-53));
    let b = 3.0f64;
    let (n, e) = u9::cancel_adjacent(a1, -b, a2, b).expect("adjacent cancellation pair");
    let mut acc = ExactIntAcc::new();
    acc.add_i128_scaled(n, e).unwrap();
    let want = BigRat::pow2(-53) * rat(b);
    assert_eq!(acc.value(), want, "exactly 2^-53 · b");
    assert_ne!(acc.value(), BigRat::pow2(-52) * rat(b), "no 2x spacing error");
    // through the full Layer 0.5 → 1 pipeline (16 pairs in one 32-term block)
    let x: Vec<f64> = (0..32).map(|i| if i % 2 == 0 { a1 } else { a2 }).collect();
    let y: Vec<f64> = (0..32).map(|i| if i % 2 == 0 { -b } else { b }).collect();
    let out = ops::dot_f64(&x, &y).value.unwrap();
    assert_eq!(out.center().unwrap(), want * BigRat::from_i64(16));
    assert_eq!(out.h, 0);
}

fn permutations<T: Clone>(v: &[T]) -> Vec<Vec<T>> {
    if v.len() <= 1 {
        return vec![v.to_vec()];
    }
    let mut out = Vec::new();
    for i in 0..v.len() {
        let mut rest = v.to_vec();
        let x = rest.remove(i);
        for mut p in permutations(&rest) {
            p.insert(0, x.clone());
            out.push(p);
        }
    }
    out
}

/// T7 (90-림 한계): 24 permutations of `(M,M), (M,-M), (η,η), (1,1)`.
#[test]
fn t7_ninety_limb_limits() {
    let m = f64::MAX;
    let eta = f64::from_bits(1);
    let terms = [(m, m), (m, -m), (eta, eta), (1.0, 1.0)];
    let want = BigRat::one() + BigRat::pow2(-2148);
    let perms = permutations(&terms);
    assert_eq!(perms.len(), 24);
    for p in perms {
        let mut acc = ExactIntAcc::new();
        for (x, y) in p {
            acc.add_product(x, y).unwrap();
        }
        assert_eq!(acc.value(), want);
    }
}

/// T8 (상태 기계).
#[test]
fn t8_state_machine() {
    let one = ops::ratio(1, 1).value.unwrap();
    let zero = ops::ratio(0, 1).value.unwrap();
    let pm1 = ops::interval(&BigRat::from_i64(-1), &BigRat::one()).value.unwrap();
    assert_eq!(ops::div(&one, &zero).status, RPsiStatus::DomainError);
    assert_eq!(ops::div(&one, &pm1).status, RPsiStatus::PartialDomain);
    assert_eq!(ops::sqrt(&pm1).status, RPsiStatus::PartialDomain);
    let o = ops::mul(&ColdRecord::entire(), &zero);
    assert_eq!(o.status, RPsiStatus::Ok);
    let v = o.value.unwrap();
    assert!(v.is_zero_point(), "Entire * 0 = Value(0, r = 0)");
    assert_eq!(v.radius().unwrap(), BigRat::zero());
}
