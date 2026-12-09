# rpsi10 User Guide

**English** | [한국어](../ko/GUIDE.md)

This guide covers the core concepts of `rpsi10`, the Rust API, the serialization format, `no_std`, performance and verification in detail.
- If you are new, start with the [quick start in the README](../../README.md#2-quick-start).
- To use the library from C, see the [C API document](C_API.md).

Every example assumes the `std` feature (the default) and has been compiled and run. The outputs shown in comments are the results of those runs.

## Contents

1. [Core concepts](#1-core-concepts)
   - [1.1 Ball arithmetic and enclosure](#11-ball-arithmetic-and-enclosure) · [1.2 Cold format](#12-cold-format-235-rational-records) · [1.3 Result: status + value + diagnostics](#13-result-status--value--diagnostics) · [1.4 Special values and precedence](#14-special-values-and-precedence)
   - [1.5 Observation and three-valued logic](#15-observation-and-three-valued-logic) · [1.6 Deterministic pack](#16-deterministic-pack) · [1.7 The Hot layer and F₆₅ phases](#17-the-hot-layer-and-f₆₅-phases) · [1.8 FPU environment guard](#18-fpu-environment-guard)
2. [User guide (Rust)](#2-user-guide-rust)
   - [2.1 Creating values](#21-creating-values) · [2.2 Arithmetic and transcendental functions](#22-arithmetic-and-transcendental-functions) · [2.3 Checking precision](#23-checking-precision) · [2.4 Error-handling patterns](#24-error-handling-patterns)
   - [2.5 Certified dot product](#25-certified-dot-product-dot_f64) · [2.6 Exact accumulator](#26-exact-accumulator-exactintacc) · [2.7 Streams](#27-streams-layer-2) · [2.8 Hot tensors](#28-hot-tensors)
   - [2.9 GEMM](#29-gemm) · [2.10 Solvers](#210-solvers) · [2.11 Complex numbers](#211-complex-numbers)
3. [Serialization format](#3-serialization-format)
4. [no_std environment](#4-no_std-environment)
5. [Performance details](#5-performance-details)
6. [Verification and tests](#6-verification-and-tests)

---

## 1. Core concepts

### 1.1 Ball arithmetic and enclosure

Every finite value is a closed ball `B(c, r)`. An operation `f` returns a ball that contains `f(x, y)` for **every** point `x, y` of the input balls.

```text
input:  X = B(1, 0.5) = [0.5, 1.5],   Y = B(2, 0) = {2}
X · Y  ⊇ { x·2 : x ∈ [0.5, 1.5] } = [1, 3]   →  B(2, 1) or a slightly wider ball
```

Each Cold-layer operation computes the exact rational interval image `[L, U]` and then stores it in the best representable ball with the deterministic [`pack`](#16-deterministic-pack). The only causes of a wider radius are therefore the input radii, rounding to the output format, and range overflow. The cause is reported as a [`Provenance`](#13-result-status--value--diagnostics).

### 1.2 Cold format: {2,3,5}-rational records

A Cold record (`ColdRecord`, 32 bytes) represents the following value:

```text
center   c = (−1)^sign · n · 2^a · 3^b · 5^d
radius   r = h · 2^(t − 31)          (or r = 0 when (t, h) = (−32768, 0))
```

| Field | Type | Range / rule |
|---|---|---|
| `kind` | `ValueKind` | `Finite`, `Empty` (the empty set), `Entire` (the whole real line) |
| `sign` | `u8` | 0 or 1 |
| `n_abs` | `u128` | `n < 2^113`, `gcd(n, 30) = 1` (not a multiple of 2, 3 or 5). If `n = 0`, then `sign = a = b = d = 0` |
| `a`, `b`, `d` | `i16` | `\|a\|, \|b\|, \|d\| ≤ 4096` |
| `t` | `i16` | `−30000 ≤ t ≤ 30000`, or `T_ZERO = −32768` (radius 0) |
| `h` | `u32` | `2^31 ≤ h < 2^32` (normalized) if `t ≠ T_ZERO`; 0 if `t = T_ZERO` |

Only records that follow all of these rules are **canonical** (`ColdRecord::is_canonical()`). Every operation rejects non-canonical input with `InvalidInput`. Observation functions (`contains`, `collapse`, …) treat a non-canonical record as "no information" (`Unknown`/`Entire`).

**Exactly representable values** have the form `n·2^a 3^b 5^d`. Decimal fractions (`0.1 = 2^-1·5^-1`), `1/3 = 3^-1`, `1/60` and so on are represented with radius 0. A value whose denominator has another prime factor, such as `1/7`, becomes a ball with a 113-bit center and a small radius.

```rust
use rpsi10::{ops, RoundingMode};

let third = ops::ratio(1, 3).value.unwrap();
assert!(third.is_point() && third.b == -1);           // 1/3 = 1·3^-1, exact

let one = ops::mul(&third, &ops::decimal("3").value.unwrap()).value.unwrap();
assert!(one.is_point());                               // (1/3)·3 = 1, exact

let seventh = ops::ratio(1, 7);
assert_eq!(seventh.diag.provenance, rpsi10::Provenance::RoundingDominated);
println!("{:?}", ops::collapse(&seventh.value.unwrap(), RoundingMode::Rne)); // Unique(0.14285714285714285)
```

**Range**

| Item | Value |
|---|---|
| Largest magnitude of a finite center | `\|c\| < 2^20212` (about 10^6084) |
| Smallest magnitude of a non-zero center | about `2^-20099` (`n = 1`, `a = b = d = −4096`) |
| Radius | 0, or `2^-30000 ≤ r < 2^30001` |
| `\|x\| ≥ 2^30002` | No finite ball can enclose it, so `Entire` (`RangeWidened`, `OVERFLOW`) |
| `0 < \|x\| < 2^-30000` | Center 0, radius `2^-30000` (`UNDERFLOW`) |

### 1.3 Result: status + value + diagnostics

Every API returns the number and its diagnostics separately.

```rust,ignore
pub struct RPsiOutcome<T> {
    pub status: RPsiStatus,   // success, or why it failed
    pub value: Option<T>,     // Some only when status == Ok
    pub diag: DiagInfo,       // provenance, whether the precision target was met, flags
}
```

**`RPsiStatus`** (`u8`, the same numbers as in the C ABI)

| Value | Name | Meaning | Example |
|---|---|---|---|
| 0 | `Ok` | Success. `value` is present | |
| 1 | `DomainError` | Undefined for every combination of inputs | `1 / 0`, `sqrt([-5, -3])`, `ln([-2, -1])` |
| 2 | `PartialDomain` | A mix of inputs for which it is defined and inputs for which it is not | `1 / [-1, 1]`, `sqrt([-1, 4])`, `ln([-1, 1])` |
| 3 | `InvalidInput` | Violation of format or dimensions, non-canonical bytes, NaN/Inf input | `decimal("abc")`, `from_f64(NaN)`, a corrupted frame |
| 4 | `Unsupported` | Not supported in the current profile | Solvers when the FPU environment check fails, optional frame modes |
| 5 | `ResourceLimit` | Memory, integer bits or budget exceeded | A large SPD matrix, a C buffer that is too small |
| 6 | `Inconclusive` | A higher-level verifier's certification condition was not met (**it does not mean "false"**) | Krawczyk on a nearly singular matrix |

**`Provenance`**: the main cause of the radius. A larger value is a "worse" cause. `ColdRecord` does not store the provenance, so it is decided afresh by every operation. A multi-step operation (for example `ComplexBall`) reports the worst provenance among its steps.

| Value | Name | Meaning |
|---|---|---|
| 0 | `Exact` | Radius 0, an exact value |
| 1 | `InputDominated` | The radii of the input balls dominate the result radius |
| 2 | `RoundingDominated` | Rounding to the output format (`pack`) dominates |
| 3 | `CancellationDominated` | Cancellation: the result is at least 2^10 times smaller than the operands |
| 4 | `FoldedPhase` | Went through a phase fold (Diophantine fold) of the Hot layer |
| 5 | `RangeWidened` | Widened to `Entire` or similar by leaving the representable range |
| 6 | `BudgetExhausted` | The computation budget ran out |

**`DiagInfo`**

- `precision_met`: whether the default target of **53 bits of relative precision** (binary64 level) was met. Check other targets directly with [`precision_met_abs` / `precision_met_rel`](#23-checking-precision).
- `flags`: bit 0 `INEXACT`, bit 1 `OVERFLOW`, bit 2 `UNDERFLOW`, bit 3 `INVALID`, bit 4 `DIV_BY_ZERO` (`rpsi10::status::flags`).

### 1.4 Special values and precedence

`ValueKind` has three variants: `Finite`, `Empty` and `Entire`. A binary operation decides in this order:

1. **Format check**: a non-canonical record → `InvalidInput`
2. **`Empty` propagation**: if either side is `Empty`, so is the result
3. **Domain check**: `DomainError` / `PartialDomain` of division, `sqrt` and `ln`
4. **`Entire` propagation**: `Entire` absorbs, except that **`Entire · 0 = 0`** (a product with the point 0 is exactly 0)

### 1.5 Observation and three-valued logic

Turning a ball into an f64 is an *observation*. `collapse(x, mode)` leaves the original unchanged and returns one of:

| `Collapse` | Meaning |
|---|---|
| `Unique(v)` | Both endpoints of the ball round to the same f64 `v` under `mode`. Whichever value in the ball is the true one, as an f64 it is `v` |
| `Ambiguous { lo, hi }` | The endpoints round differently. Outer bounds `RD(lo) ≤ x ≤ RU(hi)` |
| `Empty` / `Entire` | The empty set / the whole real line |

`RoundingMode` is `Rne` (to nearest, ties to even), `Ru` (toward +∞), `Rd` (toward −∞) or `Rz` (toward 0).

Comparisons and containment tests use the **three-valued logic** `TriBool` (`False`, `True`, `Unknown`, `EmptyInput`).

```rust
use rpsi10::bigint::BigRat;
use rpsi10::{ops, TriBool};

let zero = ops::decimal("0").value.unwrap();
let e = ops::exp(&ops::decimal("-1000").value.unwrap()).value.unwrap();
assert_eq!(ops::cmp_lt(&zero, &e), TriBool::True);    // proves exp(−1000) > 0 (0 in f64)

let x = ops::interval(&BigRat::from_i64(1), &BigRat::from_i64(3)).value.unwrap();
let two = ops::decimal("2").value.unwrap();
assert_eq!(ops::cmp_lt(&x, &two), TriBool::Unknown);  // [1,3] and 2 overlap
```

### 1.6 Deterministic pack

`pack(L, U)` chooses the **best** Cold ball enclosing an exact rational interval `[L, U]`:
- It builds candidate centers from three families (A/B/C).
- It picks the lexicographic minimum of the key `(distance, |c|)`.
- The radius encodes the distance needed from that center, `z = max(c − L, U − c)`, rounded up.

Because it uses integer arithmetic only, every CPU produces the same record (Theorem 1: `c − r ≤ L ≤ U ≤ c + r`). Inputs whose result is decided by magnitude alone ([§1.2 Range](#12-cold-format-235-rational-records)) take a shortcut. For example, `decimal("1e-100000")` is decided from its exponent without forming `10^100000`.

### 1.7 The Hot layer and F₆₅ phases

The Hot layer is the **in-memory format** for bulk operations.

```text
value = B((h + lo) · φ, r)        φ = 3^b0 · 5^d0  (one of the 65 representative phases of F₆₅; φ = 1 means pure binary64)
```

- `h`: the f64 center (in phase units)
- `lo`: an optional low-order residual (Stream C, precision beyond 53 bits)
- `r`: the **absolute radius** (in the same unit as the number). The phase factor `φ` multiplies the center only, never the radius. Radii stored in the FP32 lanes and the sideband of `HotTensor` are in the same absolute unit (errata E4, test `hot::tests::radii_are_absolute_units`).
- `phase`: 0–64 is the phase index, 65 is `Empty`, 66 is `Entire`

With phases, values such as `1/3` and `1/5` fit exactly into a single f64.

```rust
use rpsi10::bigint::BigRat;
use rpsi10::hot::HotScalar;
use rpsi10::phase::{phase_factor, phase_index};

let third = BigRat::ratio(1, 3).unwrap();
let p = phase_index(-1, 0) as u8;                       // phase index of 3^-1 5^0 (= 57)
assert_eq!(phase_factor(p), third);
let h = HotScalar::from_exact(&third, &BigRat::zero(), p).unwrap();
assert_eq!((h.h(), h.radius()), (1.0, 0.0));            // 1 · (1/3), radius 0
```

When multiplying phases produces exponents `(b, d)` that are not a representative phase, a **Diophantine fold** splits them into a representative phase, a power of two and an exact correction factor (folding vectors `u1 = (8, 1)`, `u2 = (−1, 8)`, `det = 65`). `HotLazy`, which chains many products, postpones folding until an exponent exceeds `±64`.

```text
3^b · 5^d = 3^b0 · 5^d0 · 2^(15·k1 + 17·k2) · (32805/32768)^k1 · (390625/393216)^k2
```

### 1.8 FPU environment guard

The hardware floating-point fast paths (TwoProd/TwoSum EFT, FMA GEMM, the hardware branch of the upward-rounding helpers) are used only when:

- `check_fpu_env()`: the rounding mode is RNE, with FTZ = DAZ = 0 on x86_64 and FZ = 0 on aarch64
- the TwoProd exponent guard (Theorem 3): both inputs are normal and `−969 ≤ exp(a) + exp(b) ≤ 970`

If any condition fails, the result is recomputed in the exact integer layer (Layer 1).

To avoid mistaking subnormals for zero under FTZ/DAZ, zero and sign tests are done with bit tests that the optimizer cannot turn into float comparisons (`fpu_guard::opaque_bits`, errata E11).

---

## 2. User guide (Rust)

`.value.unwrap()` in the examples is only for brevity. Check `status` in real code ([§2.4](#24-error-handling-patterns)).

### 2.1 Creating values

| Function | Result |
|---|---|
| `ops::from_f64(x)` | The exact ball of an f64 (radius 0). NaN/Inf → `InvalidInput` |
| `ops::decimal("1.25e-3")` | The exact value of a decimal literal (or the best enclosing ball) |
| `ops::ratio(p, q)` | `p / q` (`q = 0` → `DomainError`) |
| `ops::from_rat(&BigRat)` | The exact (or best) ball of a rational |
| `ops::interval(&lo, &hi)` | A ball enclosing the interval `[lo, hi]` |
| `pack(&lo, &hi)`, `pack::pack_point(&x)` | Low-level forms of `interval` / `from_rat` |
| `ColdRecord::zero()`, `empty()`, `entire()` | Special values |
| `ColdRecord::from_exact(&c)` | A point record if `c` fits the format exactly, otherwise `None` |

`BigRat` is built with `BigRat::from_i64`, `ratio`, `pow2`, `pow235(a, b, d)`, `from_f64` and `from_decimal_str`, and supports `+ − × ÷` (`checked_div`), comparisons, `to_f64(mode)` and `Display`.

### 2.2 Arithmetic and transcendental functions

| Function | Domain rule |
|---|---|
| `neg`, `abs`, `add`, `sub`, `mul` | Always defined |
| `div(a, b)` | `b` is the point 0 → `DomainError` (`INVALID \| DIV_BY_ZERO`); `b` straddles 0 → `PartialDomain` |
| `sqrt(a)` | `u < 0` → `DomainError`, `l < 0 ≤ u` → `PartialDomain`. The result is rounded outward at 140 bits (perfect squares are exact) |
| `exp(a)` | Always defined. Monotone endpoint evaluation plus a rigorous tail bound |
| `ln(a)` | `u ≤ 0` → `DomainError`, `l ≤ 0 < u` → `PartialDomain` |
| `sin(a)`, `cos(a)` | Always defined. π/2 reduction, extrema included, Taylor tail bound |

Transcendental functions are computed with **fixed-point series**, without `libm`:
- Lower bounds use `floor` and upper bounds use `ceil`, so every partial sum stays on one side of the exact value.
- The working precision is at least 160 bits.
- π is built in as a table of hexadecimal constants holding 4 414 fraction bits (`PI_WORDS`). The table was cut from a rigorous interval computed to 4 480 bits with Machin's formula (a 66-bit margin, [§6.2](#62-verification-methods)). Machin's formula is evaluated directly only when more than 4 414 bits are needed.

```rust
use rpsi10::{ops, RoundingMode};

let x = ops::decimal("1").value.unwrap();
let s = ops::sin(&x);
let rec = s.value.unwrap();
let (lo, hi) = rec.endpoints().unwrap();               // exact BigRat endpoints
println!("sin(1) ∈ [{}, {}]", lo.to_f64(RoundingMode::Rd), hi.to_f64(RoundingMode::Ru));
// sin(1) ∈ [0.8414709848078965, 0.8414709848078966]   (radius about 2^-114)
assert!(ops::precision_met_rel(&rec, 100));            // at least 100 relative bits
```

### 2.3 Checking precision

| Function | Meaning |
|---|---|
| `rec.center()`, `rec.radius()`, `rec.endpoints()` | Exact `BigRat` center, radius and endpoints (`Finite` only) |
| `ops::precision_met_abs(&rec, &tau)` | `r ≤ tau` |
| `ops::precision_met_rel(&rec, s)` | `r = 0`, or `\|c\| > r` and `2^s · r ≤ \|c\| − r` |
| `ops::contains(&rec, &x)` | `x ∈ B` (`TriBool`) |
| `ops::cmp_lt(&a, &b)` | `a < b` (`TriBool`) |
| `ops::collapse(&rec, mode)` | Observe as an f64 |

### 2.4 Error-handling patterns

```rust
use rpsi10::bigint::BigRat;
use rpsi10::{ops, RPsiStatus};

let one = ops::decimal("1").value.unwrap();
let zero = ops::decimal("0").value.unwrap();
let around_zero = ops::interval(&BigRat::from_i64(-1), &BigRat::from_i64(1)).value.unwrap();

let r = ops::div(&one, &zero);
assert_eq!(r.status, RPsiStatus::DomainError);
assert!(r.value.is_none());
assert_eq!(r.diag.flags, rpsi10::status::flags::INVALID | rpsi10::status::flags::DIV_BY_ZERO);

assert_eq!(ops::div(&one, &around_zero).status, RPsiStatus::PartialDomain);
assert_eq!(ops::sqrt(&ops::decimal("-4").value.unwrap()).status, RPsiStatus::DomainError);
assert_eq!(ops::decimal("abc").status, RPsiStatus::InvalidInput);

// recommended pattern: branch on status
match ops::div(&one, &around_zero) {
    out if out.is_ok() => println!("{:?}", out.value),
    out => match out.status {
        RPsiStatus::PartialDomain => { /* split the denominator interval and retry */ }
        RPsiStatus::DomainError => { /* mathematically undefined */ }
        other => panic!("unexpected: {other:?}"),
    },
}
```

### 2.5 Certified dot product (`dot_f64`)

Computes the dot product of f64 vectors **exactly**. Each 32-term block first tries the U9 algebraic reduction; on failure it goes through the Layer 1 exact accumulator, and the sum is then `pack`ed.

```rust
use rpsi10::{ops, Collapse, RoundingMode};

let a = [1e100, 1.0, -1e100];
let b = [1.0, 1.0, 1.0];
let naive: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
assert_eq!(naive, 0.0);                                         // f64: the 1 is lost to cancellation

let out = ops::dot_f64(&a, &b);
let rec = out.value.unwrap();
assert_eq!(ops::collapse(&rec, RoundingMode::Rne), Collapse::Unique(1.0));
assert_eq!(out.diag.provenance, rpsi10::Provenance::Exact);
```

### 2.6 Exact accumulator (`ExactIntAcc`)

Every finite binary64 product is an integer multiple of `Q = 2^-2148`. `ExactIntAcc` adds these in a redundant representation of 90 limbs (48 bits each plus 16 bits of carry headroom).
- No carries between limbs are needed for 16 384 injections (`FLUSH_INTERVAL`).
- After that it normalizes (flushes) automatically.
- `merge` is associative and bit-identical, so it can be used for parallel reductions.

```rust
use rpsi10::bigint::BigRat;
use rpsi10::{ExactIntAcc, RoundingMode};

let mut acc = ExactIntAcc::new();
acc.add_product(1e308, 1e308).unwrap();   // inf in f64
acc.add_product(1.0, 1.0).unwrap();
acc.add_product(-1e308, 1e308).unwrap();
assert_eq!(acc.value(), BigRat::one());   // exactly 1 (NaN if computed in f64)

let mut other = ExactIntAcc::new();
other.add_f64(0.5).unwrap();
acc.merge(&other);                        // merge parallel partial sums
let ball = acc.to_ball().value.unwrap();  // to a Cold ball
assert!(ball.is_point());                 // an exact value, so radius 0
println!("{:?}", acc.collapse(RoundingMode::Rne)); // Unique(1.5)
```

| Method | Description |
|---|---|
| `add_product(x, y)`, `add_f64(x)` | Exact injection (NaN/Inf → `Err(InvalidInput)`) |
| `add_product_phase(x, idx, y)` | A product carrying an F₆₅ phase (promotes the accumulator to a `3^4·5^4 = 50 625`× scale) |
| `add_radius(r)` | Adds an input-radius contribution to the upward channel |
| `merge(&other)`, `flush()`, `reset()` | Merge / normalize / reset (indistinguishable from `new()`) |
| `value()`, `to_bigint()`, `enclosure()` | Exact value / integer / enclosing interval including the radius |
| `to_ball()`, `collapse(mode)`, `abs_to_f64_up()` | Cold ball / observation / `\|value\|` rounded up to f64 |

### 2.7 Streams (Layer 2)

**`ReplayableStream`**: use it when the source slices can be read again.
- For each of `O(log T)` checkpoint segments it keeps a fast EFT summary `(hi, lo)` and a rigorous error bound.
- If cancellation at the end makes the fast bound too wide during `collapse`, only the offending segments are rolled back and **replayed exactly** in Layer 1.
- Observation is non-destructive, so the stream can continue after an observation in the middle.

**`OneShotStream`**: use it when the data can be seen only once.
- `new(false)` (Fast) gives a certified (possibly wide) radius.
- `new(true)` (Exact) uses Layer 1 from the start when deep cancellation is expected.

```rust
use rpsi10::stream::{OneShotStream, ReplayableStream};
use rpsi10::{ops, Collapse, RPsiStatus, RoundingMode};

let n = 10_000;
let a: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1e16 + i as f64 } else { -1e16 }).collect();
let b = vec![1.0; n];

let mut s = ReplayableStream::new(&a, &b).value.unwrap();
s.advance(5_000);
let prefix = s.collapse(53).value.unwrap();          // observe midway with a 53-bit relative target
assert_eq!(ops::collapse(&prefix, RoundingMode::Rne), Collapse::Unique(6_247_500.0));
s.finish_all();
let all = s.collapse(53).value.unwrap();
assert_eq!(ops::collapse(&all, RoundingMode::Rne), Collapse::Unique(24_995_000.0));

let mut one = OneShotStream::new(true);              // deep cancellation expected → Exact mode
for i in 0..n {
    assert_eq!(one.push(a[i], b[i]), RPsiStatus::Ok);
}
assert_eq!(ops::collapse(&one.collapse().value.unwrap(), RoundingMode::Rne), Collapse::Unique(24_995_000.0));
```

### 2.8 Hot tensors

`HotTensor` is an AoSoA structure of 64-element blocks.

| Stream | Contents | Allocation |
|---|---|---|
| Stream A | f64 centers of all elements | Always |
| Stream B | Block metadata: FP32 radius lanes biased by the block exponent, phase indices, provenance | Only for impure blocks, allocated lazily (`Box`) |
| Stream C | Low-order residuals `lo` | Only for the elements that need them |
| sideband | Large radii that do not fit in the FP32 lanes | Only for the elements that need them |

A block whose elements are all pure binary64 points is marked **pure** in the elision bitmap. Its metadata then takes 0 bytes, and `dot` takes the U9 + Layer 1 fast path. Radii are always rounded **up** when stored as FP32 (they are never truncated to 0).

```rust
use rpsi10::hot::{HotScalar, HotTensor};
use rpsi10::{ops, Collapse, Provenance, RPsiStatus, RoundingMode};

let xs: Vec<f64> = (0..200).map(|i| 1.0 + i as f64).collect();
let ys: Vec<f64> = (0..200).map(|i| 1.0 / (1.0 + i as f64)).collect();
let mut a = HotTensor::from_f64(&xs).value.unwrap();
let b = HotTensor::from_f64(&ys).value.unwrap();
assert_eq!(a.is_pure_block(0), Some(true));
assert_eq!(a.meta_bytes(), 0);                        // pure tensor: 0 B of extra metadata

// replace element 3 with the ball 5 ± 0.25
let ball = HotScalar::new(5.0, 0.0, 0.25, 0, Provenance::InputDominated).unwrap();
assert_eq!(a.set(3, ball), RPsiStatus::Ok);
assert_eq!(a.is_pure_block(0), Some(false));

let d = a.dot(&b);                                    // exact accumulation + radius bound → Cold ball
match ops::collapse(&d.value.unwrap(), RoundingMode::Rne) {
    Collapse::Ambiguous { lo, hi } => println!("dot ∈ [{lo}, {hi}]"), // around [200.1875, 200.3125]
    other => println!("{other:?}"),
}
```

**`HotScalar`**

- Construction: `new(h, lo, r, phase, prov)` (validated; `None` if invalid), `point(h)`, `from_exact(&c, &r, phase)`, `empty()`, `entire()`
- Operations: `add`, `mul`, `neg`
- Conversions: `to_exact()`, `to_cold()`, `from_cold()`
- To chain many phase products, use `HotLazy`. It defers the phase exponents and folds only when they leave the range.

**Views**

| Method | Use |
|---|---|
| `exact_point_view()` | `Some(&[f64])` (zero-copy) only when every element is an exact f64 point |
| `candidate_view()` | A borrow for synchronous candidate computation. `certify_dot(&other, h)` takes an externally computed candidate `h ≈ Σ xᵢ·yᵢ` and returns `B(h, r)` with `\|exact − h\| ≤ r` |
| `begin_async()` | An **exclusive** borrow for asynchronous devices such as GPU/DMA. Returns `(AsyncBorrow, FenceToken)` |

```rust
use rpsi10::hot::HotTensor;

let xs: Vec<f64> = (0..200).map(|i| 1.0 + i as f64).collect();
let ys: Vec<f64> = (0..200).map(|i| 1.0 / (1.0 + i as f64)).collect();

// (1) certify, after the fact, an approximate dot product computed elsewhere (e.g. on a GPU)
let t = HotTensor::from_f64(&xs).value.unwrap();
let candidate: f64 = xs.iter().zip(&ys).map(|(x, y)| x * y).sum();
let cert = t.candidate_view().certify_dot(&ys, candidate).value.unwrap();
println!("{} ± {:e}", cert.h(), cert.radius());       // around 200 ± 9.7e-16

// (2) lend the center array to an asynchronous device: while borrowed, the tensor cannot be read or written (compile error)
let mut t = HotTensor::from_f64(&xs).value.unwrap();
let (borrow, token) = t.begin_async();
let device_copy = borrow.as_slice().to_vec();          // pretend this was sent to the device
token.signal();                                        // the device has finished reading
borrow.wait(&token).map_err(|_| ()).unwrap();          // Err for a foreign token or an incomplete fence
assert_eq!(device_copy.len(), 200);
```

If an `AsyncBorrow` is dropped without `wait`, the drop **waits** until the fence is signalled. The tensor can never change while the device is reading it.

### 2.9 GEMM

`gemm_certified(&A, &B, &opts)` certifies the product of ball matrices `[C] = [A][B]`.

- Centers are computed with FP64 FMA (a SIMD kernel on x86_64 + `std` + AVX2/FMA).
- Radii are computed in **FP32** on data whose rows and columns are normalized by powers of two. The justification is the Higham bound (Theorem 6):

  ```text
  R_C ≤ (S + g|A|)(|B| + T) + |A|T + 2N·2^-1074,   g = N·u / (1 − N·u)
  ```

  Every input is converted upward, and the sums are multiplied by `μ(N) = 1/(1 − (N+4)·u32)`.
- With `target_radius: Some(τ)`, the centers of elements whose radius exceeds `τ` are recomputed exactly. A per-tile early-exit guard skips unnecessary recomputation.
- Overflowed elements are always recomputed exactly, regardless of the target radius. If they still cannot be represented, they become the canonical `Entire` `(+0.0, +∞)`. `BallMatrix::valid()` accepts that pair as input.
- If the FPU guard fails, without `std`, or if `N ≥ 2^22`, every element is computed on the Layer 1 exact path (`GemmPath::ExactOnly`).

```rust
use rpsi10::gemm::{gemm_certified, BallMatrix, GemmOptions, GemmPath};

// row-major. Only element (0,1) of A has radius 1e-12
let a = BallMatrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0], vec![0.0, 1e-12, 0.0, 0.0]).unwrap();
let b = BallMatrix::from_points(2, 2, vec![0.5, -1.0, 0.25, 2.0]).unwrap();

let (c, report) = gemm_certified(&a, &b, &GemmOptions::default()).value.unwrap();
let (c00, r00) = c.at(0, 0);
println!("C[0][0] = {c00} ± {r00:e}");               // 1 ± 2.5e-13
assert_eq!(report.path, GemmPath::Layer0);

let opts = GemmOptions { target_radius: Some(0.0), ..Default::default() };
let (_, report) = gemm_certified(&a, &b, &opts).value.unwrap();
assert_eq!(report.elements_recomputed, 4);           // centers of elements with radius > 0 recomputed exactly
```

| `GemmOptions` field | Default | Meaning |
|---|---|---|
| `target_radius` | `None` | Per-element target radius. If exceeded, the center is recomputed exactly |
| `tile` | 32 | Side length of the output tiles of the early-exit guard |
| `allow_simd` | `true` | Allow the AVX2/FMA center kernel |

`GemmReport` reports `path` (`Layer0`/`ExactOnly`), `simd`, `tiles_total`, `tiles_skipped` and `elements_recomputed`.

### 2.10 Solvers

#### Krawczyk linear-system verification

`krawczyk_solve(&A, n, &b)` (row-major `n × n`) proves an approximate solution `x̃` together with a common componentwise radius `d ≥ ‖x* − x̃‖∞`.
- For an approximate inverse `Y`, if `q ≥ ‖I − YA‖∞` and `q < 1`, then `A` is nonsingular and `‖x* − x̃‖∞ ≤ ‖Y(b − Ax̃)‖∞ / (1 − q)`.
- `I − YA` and `b − Ax̃` are computed **exactly** in Layer 1; only the final norms are rounded up.
- On failure it returns `Inconclusive` with the diagnostics `(q_bound, residual_norm, suggested_bits)`.

```rust
use rpsi10::solver::krawczyk_solve;
use rpsi10::RPsiStatus;

let a = [4.0, 1.0, 0.0,
         1.0, 3.0, 1.0,
         0.0, 1.0, 2.0];
let b = [1.0, 2.0, 3.0];
let res = krawczyk_solve(&a, 3, &b);
let enc = res.outcome.value.unwrap();
println!("x = {:?} ± {:e}", enc.x, enc.radius);      // [0.222…, 0.111…, 1.444…] ± 2.2e-16
println!("{:?}", res.diag);                          // q_bound ≈ 2.4e-16

let singular = krawczyk_solve(&[1.0, 2.0, 2.0, 4.0], 2, &[1.0, 1.0]);
assert_eq!(singular.outcome.status, RPsiStatus::Inconclusive); // "could not prove", not "false"
```

#### Sparse SPD certification

`certify_spd(&A, alpha)` proves **`λ_min(A) > α`** for a symmetric matrix. `certify_spd_ball(&C, &R, alpha)` proves the same for **every** symmetric `A` with `|A − C| ≤ R`.
- The method is a Rump-style a-posteriori Cholesky. It factors `C − βI ≈ LLᵀ` in envelope (profile) storage and computes the residual `E = (C − βI) − LLᵀ` exactly.
- The certificate holds if `‖E‖∞ + ‖R‖∞ < β − α` (Weyl's inequality + Perron–Frobenius).
- The matrix is given as a list of lower-triangle entries `(i, j, v)` (`i ≥ j`); the maximum size is `SPD_MAX_N = 2048`.

> **Note:** the certified statement is **`λ_min > α`**, not "SPD". With `alpha: None`, α is proposed automatically (about half of the estimated eigenvalue). For an indefinite matrix a negative α may be proposed and the result can still be `Ok`. To prove positive definiteness, **pass `Some(0.0)` or check that the result has `alpha ≥ 0`**.

```rust
use rpsi10::solver::{certify_spd, SparseSym};
use rpsi10::RPsiStatus;

// tridiagonal tridiag(−1, 2, −1), n = 100 (λ_min ≈ 9.67e-4)
let n = 100;
let mut lower = Vec::new();
for i in 0..n {
    lower.push((i, i, 2.0));
    if i > 0 {
        lower.push((i, i - 1, -1.0));
    }
}
let m = SparseSym { n, lower };

let cert = certify_spd(&m, None).value.unwrap();
assert!(cert.alpha > 0.0);                           // λ_min > 4.8e-4 > 0 → SPD proven
println!("{cert:?}");

let pd = certify_spd(&m, Some(0.0));                 // ask for "λ_min > 0" directly
assert_eq!(pd.status, RPsiStatus::Ok);

let mut indefinite = m.clone();
indefinite.lower[0].2 = -2.0;
assert_eq!(certify_spd(&indefinite, Some(0.0)).status, RPsiStatus::Inconclusive);
```

The fields of `SpdCertificate` are:
- `alpha`: the certified lower bound
- `estimate`: an f64 estimate of `λ_min` of the center matrix (heuristic)
- `gershgorin_lower`: the Gershgorin lower bound, rounded down
- `radius_norm`: an upper bound on `‖R‖∞`
- `residual_norm`: an upper bound on `‖E‖∞`

Both solvers return `Unsupported` when the FPU environment check fails. Input errors (`InvalidInput`, `ResourceLimit`) are decided before that, so they give the same status on every platform.

`solver::OpTicks` is a deterministic logical cost budget (`words(a) · words(b)`). For the same input it always stops with `ResourceLimit` at the same point.

### 2.11 Complex numbers

`ComplexBall { re, im }` is a rectangular complex ball. `mul` evaluates the direct formulas `re = ac − bd`, `im = ad + bc` on exact endpoints. Since each variable appears only once per component, rectangular inputs get the **optimal width**, and only 2 `pack`s are needed. The 3-multiplication Gauss–Karatsuba form remains as `mul_karatsuba` for comparison (up to 2× wider).

```rust
use rpsi10::bigint::BigRat;
use rpsi10::{pack, ComplexBall};

let x = pack(&BigRat::ratio(1, 2).unwrap(), &BigRat::ratio(3, 2).unwrap()).value.unwrap(); // [0.5, 1.5]
let z = ComplexBall::new(x, x);
let sq = z.mul(&z).value.unwrap();
let (lo, hi) = sq.re.endpoints().unwrap();
assert_eq!((lo, hi), (BigRat::from_i64(-2), BigRat::from_i64(2)));   // direct formula: [−2, 2]
let k = z.mul_karatsuba(&z).value.unwrap();
let (klo, khi) = k.re.endpoints().unwrap();
assert_eq!((klo, khi), (BigRat::from_i64(-4), BigRat::from_i64(4))); // Karatsuba: [−4, 4]
```

`DiskBall { c_re, c_im, r }` is the rotation-invariant disk form (`mul`, `add`, `normalize`, `to_rect`, `contains`). Convert with `ComplexBall::to_disk()`.

## 3. Serialization format

### 3.1 Records

`ColdRecord::to_bytes` / `from_bytes`: 32 bytes, little-endian.

| Offset | Size | Field |
|---|---|---|
| 0 | 1 | `kind` (0 Finite, 1 Empty, 2 Entire) |
| 1 | 1 | `sign` |
| 2 | 2 | `a` (i16) |
| 4 | 2 | `b` (i16) |
| 6 | 2 | `d` (i16) |
| 8 | 16 | `n_abs` (u128) |
| 24 | 2 | `t` (i16) |
| 26 | 4 | `h` (u32) |
| 30 | 2 | 0 (reserved) |

`Empty`/`Entire` use only byte 0; the other 31 bytes are 0. `from_bytes` is strict: every non-canonical byte pattern is `InvalidInput`.

### 3.2 RPS10 frame

`encode_frame` / `decode_frame`.

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | Magic `"RPSX"` |
| 4 | 1 | Version `10` |
| 5 | 1 | Mode: 0 `RawBall` (mandatory). 1 `SubAnchorGray` and 3 `SymTile` are optional and decode as `Unsupported` |
| 6 | 2 | Record count (u16, at most 127) |
| 8 | 4 | Payload length (u32) |
| 12 | 4 | CRC-32/ISO-HDLC (header bytes 0–11 + payload) |
| 16 | 16 | 0 (reserved) |
| 32 | 32·k | Records |

A frame is at most 4 096 bytes. The encoder always uses mode 0. Decoding is **atomic**: it returns a result only after the header, the exact total length, the CRC and the canonicality of every record have been checked.

```rust
use rpsi10::cold::{decode_frame, encode_frame, ColdRecord};
use rpsi10::{ops, RPsiStatus};

let x = ops::decimal("0.3").value.unwrap();           // n=1, a=−1, b=1, d=−1 (= 3/10)
let bytes: [u8; 32] = x.to_bytes();
assert_eq!(ColdRecord::from_bytes(&bytes), Ok(x));

let frame = encode_frame(&[x, ColdRecord::entire(), ColdRecord::empty()]).value.unwrap();
assert_eq!(frame.len(), 32 + 3 * 32);
assert_eq!(decode_frame(&frame).value.unwrap().len(), 3);

let mut corrupted = frame.clone();
corrupted[40] ^= 1;
assert_eq!(decode_frame(&corrupted).status, RPsiStatus::InvalidInput); // CRC mismatch
```

---

## 4. no_std environment

```toml
[dependencies]
rpsi10 = { git = "https://github.com/limjs245/R_Psi", default-features = false }
```

- `alloc` is required. The user provides the global allocator.
- There is no hardware FMA (`f64::mul_add`), so `fpu_guard::fma` returns `None`. Every fast path that uses the TwoProd EFT switches to the Layer 1 exact path. GEMM is always `ExactOnly`.
- Results are exactly as **sound** as in a `std` build. Bulk operations are slower, though, because there are no fast paths. Cold operations are integer-only to begin with, so their results are bit-identical.
- `check_fpu_env()` works unchanged on x86_64/aarch64 (inline assembly). On other architectures it is `false`, so the solvers return `Unsupported`.
- The C ABI crate needs `std` because of `catch_unwind`.

---

## 5. Performance details

How `cargo bench --bench core` measures (a self-contained harness without dependencies):
- Each case is calibrated so that one batch takes at least 40 ms.
- The **median** of 7 batches is reported as time per unit (term, multiply-add, operation, call).
- On hybrid CPUs (performance cores + low-power cores) the operating system may move the benchmark onto a low-power core. Integer-heavy paths then become more than 3× slower (measured example: Layer 1 went from 8 to 27 ns/term, the plain f64 sum from 0.47 to 0.59 ns/term). The numbers below were measured with the process pinned to the performance cores (CPUs 0–3). On Windows you can pin it with, for example, `cmd /c start /affinity F /b /wait <bench executable> --bench`.

The numbers below were measured in this environment. They vary with the machine and the compiler version.

| Item | Value |
|---|---|
| CPU | Intel Core Ultra 5 226V (AVX2/FMA, `simd = true`) |
| OS | Windows 11 |
| Compiler | rustc 1.100.1, target `x86_64-pc-windows-msvc` |
| Profile | `bench` (`opt-level = 3`) |

**Dot product (N = 4096)**

| Path | Well-conditioned data | Heavy cancellation (exponents ±300) | U9 block centring | U9 adjacent cancellation | Equal-magnitude pairs `a·b − a·b` |
|---|---|---|---|---|---|
| f64 plain sum (baseline, not certified) | 0.48 ns/term | 0.46 ns/term | — | — | — |
| Layer 1 `ExactIntAcc::add_product` | 7.88 ns/term | — | 7.52 ns/term | 7.72 ns/term | 8.62 ns/term |
| Layer 0.5+1 `u9::dot_into` | 6.93 ns/term | 7.76 ns/term | **2.97 ns/term** | **5.68 ns/term** | 8.88 ns/term |
| `ops::dot_f64` (including the exact `pack`) | 9.23 ns/term | 11.0 ns/term | — | — | — |
| `HotTensor::dot` (pure blocks) | 8.40 ns/term | — | — | — | — |

The inputs of the U9 columns are as follows (the two patterns of specification §3.6 and their boundary):
- **Block centring:** the factors of a 32-term block are within 2^20 ulp of a common value (the kernel accepts less than 2^24 ulp). One block is reduced to a single integer and injected once.
- **Adjacent cancellation:** pairs whose |x| differ by exactly 1 ulp, like `a·b − nextUp(a)·b`. The two products are reduced to one integer and injected once.
- **Equal-magnitude pairs:** `a·b − a·b` is not the adjacent-cancellation pattern (the |x| differ by 0). Since |y| is equal, it gets as far as the pair test but is rejected, which makes it U9's worst case (about +3% over Layer 1).

Blocks without a pattern are filtered out early by comparing |y| bits, and their 32 products are injected directly in order. So even on ordinary data, the U9 path is not slower than the plain Layer 1 loop.

**GEMM**

| Size | f64 plain triple loop | `gemm_certified` (points) | `gemm_certified` (balls, `r = 1e-12·\|c\|`) |
|---|---|---|---|
| 64×64·64×64 | 0.65 ns/madd | 0.71 ns/madd (1.1×) | 0.81 ns/madd (1.3×) |
| 128×128·128×128 | 0.65 ns/madd | 0.65 ns/madd (1.0×) | 0.90 ns/madd (1.4×) |
| 256×256·256×256 | 0.63 ns/madd | 0.47 ns/madd (0.7×) | 0.44 ns/madd (0.7×) |

The baseline is a plain scalar triple loop (not BLAS). The certified GEMM computes centers with a 4-column AVX2 kernel and radii with an 8-lane FP32 kernel, so it can be faster than this baseline.

**Cold scalar operations and solvers**

| Operation | Time |
|---|---|
| `pack(1/7)` | 4.0 µs |
| `ops::add(0.1, 0.2)` (exact points) | 29 ns |
| `ops::mul(0.1, 1/7 ± r)` | 7.7 µs |
| `ops::exp(0.5)` | 13 µs |
| `ops::sin(1)` | 32 µs |
| `encode_frame` / `decode_frame` (CRC + canonicality check) | 64 / 64 ns/record |
| `krawczyk_solve`, n = 32 | 0.23 ms |
| `certify_spd`, tridiagonal n = 200 | 52 µs |

**Bit-identical optimizations**

None of the optimizations reflected in these numbers change any result (value, status, diagnostics) bit for bit. There are three reasons:
- Correctly rounding the same exact value has only one result. This covers the accumulator's active-window handling, the 256-bit small-range dot product and scaling by rewriting the exponent field.
- The same integer arithmetic is carried out with a different storage layout. This covers the `exp`/`sin`/`cos` series computed with fixed-capacity (1 024-bit) naturals and reading only the leading words of the π table.
- Vectorization runs along columns while keeping each element's order of operations unchanged. This covers the GEMM center and radius kernels.

Additions, subtractions and multiplications of exact points build the canonical record directly, without going through `pack`, when the result is representable. The 13-candidate window of `pack` is chosen in closed form. The cancellation test of the dot product is decided first with a binary64 sum and a rigorous error bound, and falls back to exact computation only when that is not decisive.

**Extreme inputs** (measured in release after review fix M4, before the latest optimizations)

| Input | Time |
|---|---|
| `decimal("1e-100000")`, `decimal("1e100000")` | about 0.2 µs (decided by magnitude) |
| `decimal("1e-6000")` / `decimal("1e6000")` | 3.7 ms / 2.2 ms |
| `exp(-14000)` | 0.14 ms |
| `sin(1e300)` | 0.72 ms |

**Performance tips**

- For bulk data, use `dot_f64`, `HotTensor::dot`, `gemm_certified` or the streams instead of repeating Cold scalar operations. Every Cold operation goes through exact rational arithmetic and `pack`.
- `HotTensor` is faster the more pure blocks it has. Insert elements without a radius with `HotScalar::point`.
- The `target_radius` of GEMM recomputes only the elements that need it. `Some(0.0)` makes the center of every element with a non-zero radius exact.
- `sin`/`cos` of a large argument are slower because the π reduction needs extra precision proportional to the argument's exponent (the logarithm of its magnitude); `sin(1e300)` needs about 1 000 extra bits.

---

## 6. Verification and tests

### 6.1 Test suites

| Location | Count | Contents |
|---|---|---|
| `src/**` unit tests | 74 (no_std 71) | Per-module theorems and edge cases, bit-identity checks against the previous implementations, randomized cross-checks |
| [`tests/spec_tests.rs`](../../tests/spec_tests.rs) | 8 | Mandatory conformance tests T1–T8 of specification §9 |
| [`tests/review_regressions.rs`](../../tests/review_regressions.rs) | 9 | Regression tests for code-review findings (H1, H2, M1–M4, L13), including one that really turns on FTZ/DAZ |
| `capi/src/lib.rs` | 5 | ABI layout, null pointers, size query, error paths, ABI version |

**Specification conformance tests T1–T8**

| ID | What it checks |
|---|---|
| T1 | FMA counterexample `a = b = (1 + 2^-52)·2^-511`. The hardware EFT loses the `2^-1126` residual, the guard rejects it, and Layer 1 restores the exact value |
| T2 | `pack` extremes `3^3000 + 1`, `1/(5^2000 + 1)` |
| T3 | Decimal cancellation `1e16 + 0.1 + 0.2 − 1e16 = 3/10`, exactly |
| T4 | Enclosure of `1/7` |
| T5 | Wire CRC (decimal 0.1, a one-record frame) |
| T6 | U9 negative boundary `a1 = −1.0`, `a2 = next_up(−1.0)` |
| T7 | 90-limb limit: the 24 permutations of `(M,M), (M,−M), (η,η), (1,1)` |
| T8 | The status machine (6 states) and the precedence of special values |

### 6.2 Verification methods

- **Bit-identical to the previous implementation:** `pack` matches, bit for bit, a reference implementation transcribed directly from the specification (`pack::reference`, test-only) on 300 random cases plus edge cases.
- **Cross-checked against independent computations:**
  - Lehmer gcd ↔ the Euclidean algorithm
  - The built-in π table (4 414 fraction bits) ↔ an interval computed to 4 480 bits with Machin's formula. The 66-bit margin is there to confirm that both ends of the interval truncate to the same value at the table's last bit
  - The accumulator's `abs_to_f64_up` ↔ the `BigRat` path (400 cases)
  - `add_up`/`mul_up` ↔ exact `BigRat` values (4 000 cases, mostly subnormals)
- **Fast path ↔ general path (bit-identical):**
  - Accumulator product injection ↔ general injection (40 000 cases, comparing all limbs, bitmaps and counters)
  - Window-based `to_bigint` ↔ limb sum
  - 256-bit small-range dot product ↔ `ExactIntAcc` (4 000 cases)
  - Point `add`/`sub`/`mul` ↔ the `pack` path (3 000 pairs)
  - Dot-product cancellation test ↔ the exact rule
  - GEMM AVX2 kernels ↔ scalar kernels
  - Scaling shortcut ↔ directed rounding (exponent boundaries)
  - Closed-form `pack` ↔ iterating over the 13 candidates
  - `center()` ↔ the general rational product
  - Fixed-capacity `exp`/`sin`/`cos` paths ↔ the `BigInt` paths
  - Leading words of the π table ↔ the full table
  - U9 block-centring and adjacent-cancellation tests ↔ their definitions (theorem 5, specification §3.6) and the exact sum (limits `2^24 − 1`/`2^24` ulp, binade boundaries, subnormals included)
  - `u9::dot_into` ↔ the plain Layer 1 loop
- **FPU environment test:** on x86_64, really sets FTZ|DAZ in MXCSR and checks that the upward helpers keep their upper bounds. Assertions are made after MXCSR has been restored.
- **CI:** [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)
  - stable and MSRV 1.88 × Linux, Windows, macOS (aarch64)
  - i686, no_std, clippy, rustdoc
  - Miri (C ABI crate)
- **Static analysis:** [CodeQL](../../.github/workflows/codeql.yml) analyzes the Rust code and the GitHub Actions workflows.

### 6.3 Running

```sh
cargo test --workspace --release
cargo test --workspace            # debug, about 2 minutes
cargo test --no-default-features --lib
```
