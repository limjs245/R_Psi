//! Zero-dependency micro-benchmarks for rpsi10 (`cargo bench`).
//!
//! Timing: each case is calibrated to >= 40 ms per batch, then the **median**
//! of 7 batches is reported per logical unit (term, multiply-add, op, call).
//! Baselines are plain binary64 loops on the same data; there is no v1.0
//! implementation in this repository, so "vs v1.0" cannot be measured here.

use std::hint::black_box;
use std::time::{Duration, Instant};

use rpsi10::acc::ExactIntAcc;
use rpsi10::bigint::BigRat;
use rpsi10::cold::{decode_frame, encode_frame, ColdRecord};
use rpsi10::fpu_guard::{check_fpu_env, hw_fma_available};
use rpsi10::gemm::{gemm_certified, BallMatrix, GemmOptions};
use rpsi10::hot::HotTensor;
use rpsi10::solver::{certify_spd, krawczyk_solve, SparseSym};
use rpsi10::u9::{dot_into, U9Predictor, U9Stats};
use rpsi10::{ops, pack};

fn bench<R, F: FnMut() -> R>(name: &str, units: f64, unit: &str, mut f: F) -> f64 {
    for _ in 0..2 {
        black_box(f());
    }
    let mut iters = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..iters {
            black_box(f());
        }
        if t.elapsed() >= Duration::from_millis(40) || iters >= 1 << 30 {
            break;
        }
        iters *= 2;
    }
    let mut samples: Vec<f64> = (0..7)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..iters {
                black_box(f());
            }
            t.elapsed().as_secs_f64() / iters as f64
        })
        .collect();
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ns = samples[3] * 1e9 / units;
    println!("  {name:<46} {ns:>12.2} ns/{unit}");
    ns
}

/// Deterministic xorshift64* stream of binary64 values `±[0.5, 1)·2^k`, `k in [-e, e]`.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f64_spread(&mut self, e: i32) -> f64 {
        let u = self.next_u64();
        let m = 0.5 + (u >> 11) as f64 / (1u64 << 54) as f64; // [0.5, 1)
        let k = (u % (2 * e as u64 + 1)) as i32 - e;
        let s = if u & (1 << 10) != 0 { -1.0 } else { 1.0 };
        s * m * 2f64.powi(k)
    }
}

fn main() {
    println!("rpsi10 micro-benchmarks (median of 7 batches)");
    println!("  hardware FMA: {}, FPU env RNE/no-FTZ/no-DAZ: {}", hw_fma_available(), check_fpu_env());

    // ── dot products ─────────────────────────────────────────────────────────
    const N: usize = 4096;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let x: Vec<f64> = (0..N).map(|_| rng.f64_spread(20)).collect();
    let y: Vec<f64> = (0..N).map(|_| rng.f64_spread(20)).collect();
    // ill-conditioned: a + (-a) pairs at huge dynamic range plus tiny terms
    let mut xc = Vec::with_capacity(N);
    let mut yc = Vec::with_capacity(N);
    for i in 0..N / 2 {
        let a = rng.f64_spread(300);
        let b = rng.f64_spread(300);
        xc.extend_from_slice(&[a, -a]);
        yc.extend_from_slice(&[b, b * if i % 7 == 0 { 1.0 + f64::EPSILON } else { 1.0 }]);
    }

    println!("\n[dot, N = {N}, well-scaled data]");
    let base = bench("f64 naive sum (baseline, not certified)", N as f64, "term", || {
        x.iter().zip(&y).fold(0.0, |s, (a, b)| s + a * b)
    });
    bench("f64 FMA sum (baseline, not certified)", N as f64, "term", || {
        x.iter().zip(&y).fold(0.0f64, |s, (a, b)| a.mul_add(*b, s))
    });
    let l1 = bench("Layer 1 ExactIntAcc::add_product", N as f64, "term", || {
        let mut acc = ExactIntAcc::new();
        for (a, b) in x.iter().zip(&y) {
            acc.add_product(*a, *b).unwrap();
        }
        acc.pending_ops()
    });
    let u9 = bench("Layer 0.5+1 u9::dot_into", N as f64, "term", || {
        let mut acc = ExactIntAcc::new();
        let (mut p, mut s) = (U9Predictor::default(), U9Stats::default());
        dot_into(&mut acc, &x, &y, &mut p, &mut s).unwrap();
        acc.pending_ops()
    });
    let full = bench("ops::dot_f64 (incl. exact pack → Cold)", N as f64, "term", || ops::dot_f64(&x, &y).status);
    let hx = HotTensor::from_f64(&x).value.unwrap();
    let hy = HotTensor::from_f64(&y).value.unwrap();
    bench("HotTensor::dot (pure blocks)", N as f64, "term", || hx.dot(&hy).status);
    println!(
        "  → slowdown vs naive f64: Layer1 {:.1}×, U9 {:.1}×, full certified {:.1}×",
        l1 / base,
        u9 / base,
        full / base
    );

    println!("\n[dot, N = {N}, cancellation-heavy data, exponents ±300]");
    bench("f64 naive sum (baseline, wrong answer likely)", N as f64, "term", || {
        xc.iter().zip(&yc).fold(0.0, |s, (a, b)| s + a * b)
    });
    bench("Layer 0.5+1 u9::dot_into", N as f64, "term", || {
        let mut acc = ExactIntAcc::new();
        let (mut p, mut s) = (U9Predictor::default(), U9Stats::default());
        dot_into(&mut acc, &xc, &yc, &mut p, &mut s).unwrap();
        acc.pending_ops()
    });
    bench("ops::dot_f64 (incl. exact pack → Cold)", N as f64, "term", || ops::dot_f64(&xc, &yc).status);

    // U9 shapes (spec §3.6), drawn from their own stream so that the data of
    // every other case stays as it was
    let mut urng = Rng(0x5851_F42D_4C95_7F2D);
    let ulp = 2f64.powi(-52);
    // block centring: factors within 2^20 ulp of a common value (the kernel
    // accepts gaps below 2^24 ulp)
    let (bx, by) = (1.0 + (urng.next_u64() >> 12) as f64 * ulp / 2.0, 1.5 + (urng.next_u64() >> 13) as f64 * ulp / 2.0);
    let xp: Vec<f64> = (0..N).map(|_| bx + (urng.next_u64() >> 44) as f64 * ulp).collect();
    let yp: Vec<f64> = (0..N).map(|_| by + (urng.next_u64() >> 44) as f64 * ulp).collect();
    // adjacent cancellation: a·b − nextUp(a)·b
    let mut xa = Vec::with_capacity(N);
    let mut ya = Vec::with_capacity(N);
    // identical magnitudes a·b − a·b: not the U9 pattern (worst-case near miss)
    let mut xm = Vec::with_capacity(N);
    let mut ym = Vec::with_capacity(N);
    for _ in 0..N / 2 {
        let (a, b) = (urng.f64_spread(20), urng.f64_spread(20));
        xa.extend_from_slice(&[a, f64::from_bits(a.to_bits() + 1)]);
        ya.extend_from_slice(&[b, -b]);
        xm.extend_from_slice(&[a, a]);
        ym.extend_from_slice(&[b, -b]);
    }
    for (title, xs, ys) in [
        ("U9 block centring, factors within 2^20 ulp", &xp, &yp),
        ("U9 adjacent cancellation a·b − nextUp(a)·b", &xa, &ya),
        ("pairs a·b − a·b (U9 near miss)", &xm, &ym),
    ] {
        println!("
[dot, N = {N}, {title}]");
        bench("Layer 1 ExactIntAcc::add_product", N as f64, "term", || {
            let mut acc = ExactIntAcc::new();
            for (a, b) in xs.iter().zip(ys.iter()) {
                acc.add_product(*a, *b).unwrap();
            }
            acc.pending_ops()
        });
        bench("Layer 0.5+1 u9::dot_into", N as f64, "term", || {
            let mut acc = ExactIntAcc::new();
            let (mut p, mut s) = (U9Predictor::default(), U9Stats::default());
            dot_into(&mut acc, xs, ys, &mut p, &mut s).unwrap();
            acc.pending_ops()
        });
    }

    // ── GEMM ────────────────────────────────────────────────────────────────
    for &n in &[64usize, 128, 256] {
        // the 256 case has its own stream (keeps the solver data unchanged)
        let mut big = Rng(0x2F69_3A1C_77E3_0B45);
        let r = if n == 256 { &mut big } else { &mut rng };
        let ca: Vec<f64> = (0..n * n).map(|_| r.f64_spread(4)).collect();
        let cb: Vec<f64> = (0..n * n).map(|_| r.f64_spread(4)).collect();
        let ra: Vec<f64> = ca.iter().map(|v| v.abs() * 1e-12).collect();
        let pa = BallMatrix::from_points(n, n, ca.clone()).unwrap();
        let pb = BallMatrix::from_points(n, n, cb.clone()).unwrap();
        let ba = BallMatrix::new(n, n, ca.clone(), ra).unwrap();
        let opts = GemmOptions::default();
        let rep = gemm_certified(&pa, &pb, &opts).value.unwrap().1;
        println!("\n[GEMM {n}×{n}·{n}×{n}, path {:?}, simd {}]", rep.path, rep.simd);
        let madds = (n * n * n) as f64;
        let base = bench("f64 naive triple loop (baseline)", madds, "madd", || {
            let mut c = vec![0.0; n * n];
            for i in 0..n {
                for k in 0..n {
                    let a = ca[i * n + k];
                    for j in 0..n {
                        c[i * n + j] += a * cb[k * n + j];
                    }
                }
            }
            c[0]
        });
        let g = bench("gemm_certified (point inputs)", madds, "madd", || gemm_certified(&pa, &pb, &opts).status);
        let gb = bench("gemm_certified (ball inputs, r = 1e-12|c|)", madds, "madd", || gemm_certified(&ba, &pb, &opts).status);
        println!("  → slowdown vs naive f64: point {:.1}×, ball {:.1}×", g / base, gb / base);
    }

    // ── scalar Cold ops ────────────────────────────────────────────────────
    println!("\n[scalar Cold-profile ops]");
    let seventh = BigRat::ratio(1, 7).unwrap();
    bench("pack(1/7)", 1.0, "op", || pack(&seventh, &seventh).status);
    let a = ops::decimal("0.1").value.unwrap();
    let b = ops::decimal("0.2").value.unwrap();
    let s7 = pack(&seventh, &seventh).value.unwrap();
    bench("ops::add(0.1, 0.2)  (exact point)", 1.0, "op", || ops::add(&a, &b).status);
    bench("ops::mul(0.1, 1/7±r)", 1.0, "op", || ops::mul(&a, &s7).status);
    let half = ops::decimal("0.5").value.unwrap();
    let one = ops::decimal("1").value.unwrap();
    bench("ops::exp(0.5)", 1.0, "op", || ops::exp(&half).status);
    bench("ops::sin(1)", 1.0, "op", || ops::sin(&one).status);
    let recs: Vec<ColdRecord> = (0..16).map(|i| ops::from_f64(i as f64 * 0.37).value.unwrap()).collect();
    let frame = encode_frame(&recs).value.unwrap();
    bench("encode_frame (16 records)", 16.0, "record", || encode_frame(&recs).status);
    bench("decode_frame (16 records, CRC + canonical check)", 16.0, "record", || decode_frame(&frame).status);

    // ── solvers ────────────────────────────────────────────────────────────
    println!("\n[solvers]");
    let n = 32;
    let mut am: Vec<f64> = (0..n * n).map(|_| rng.f64_spread(2) * 0.1).collect();
    for i in 0..n {
        am[i * n + i] += 4.0;
    }
    let bv: Vec<f64> = (0..n).map(|_| rng.f64_spread(2)).collect();
    bench("krawczyk_solve n = 32 (exact I - YA)", 1.0, "call", || krawczyk_solve(&am, n, &bv).outcome.status);
    let n = 200;
    let mut lower = Vec::new();
    for i in 0..n {
        lower.push((i, i, 2.0));
        if i > 0 {
            lower.push((i, i - 1, -1.0));
        }
    }
    let spd = SparseSym { n, lower };
    bench("certify_spd tridiagonal n = 200", 1.0, "call", || certify_spd(&spd, None).status);
}
