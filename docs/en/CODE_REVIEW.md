# rpsi10 Code Review — R_Psi v10.0 Rust Implementation

**English** | [한국어](../ko/CODE_REVIEW.md)

- **Scope:** the whole `rpsi10` crate: the 16 files of `src/` (about 6,500 lines), plus `tests/` and `benches/`.
- **Method:**
  1. Every module was read in full.
  2. Suspicious points were reproduced directly in a separate probe crate (path dependency, release build).
- **Criteria:** the five global invariants the implementation claims ([src/lib.rs](../../src/lib.rs) lines 5–19: enclosure, determinism, no panics across the public API, no fast-math, canonical zero), conformance to the specification, performance and maintainability.
- **State at the time of the review:**
  - std: 49 unit tests and the specification tests T1–T8 pass.
  - no_std: 48 unit tests pass.
  - clippy (std) reports no warnings.
- **State after the fixes (2026-12-09):** see [§9 Status of fixes](#9-status-of-fixes-2026-12-09). 60 unit + 8 specification + 9 review-regression + 5 capi tests pass, 58 no_std unit tests pass, 0 warnings from clippy (std and no_std) and rustdoc. The later performance work added bit-identity cross-check tests: there are now 74 unit tests (71 in no_std).

File and line references in §0–§8 and Appendix A (for example `gemm.rs:371-379`, `src/ffi.rs`) are to the code at the time of the review. The code has changed since then (for example, the C ABI moved from `src/ffi.rs` to [capi/src/lib.rs](../../capi/src/lib.rs)). §9 describes the current code.

Notation:
- ✅ Reproduced: the actual behavior was confirmed with a probe.
- 📖 Read: confirmed by code analysis.

---

## 0. Summary

The mathematical core is solid. No enclosure violations were found in these paths:
- the deterministic `pack`
- the 90-limb exact accumulator
- the TwoProd guard
- the fixed-point transcendental functions
- the SPD/Krawczyk proof paths

The problems came mostly from outside them:
- **path-selection logic** such as early exits and fallbacks
- **API boundaries** such as public fields and safe FFI
- **costs proportional to the input size**

| ID | Severity | Title | Location | Confirmed |
|---|---|---|---|---|
| H1 | 🔴 High | GEMM tile early exit does not recompute overflowed elements. Giving a target radius makes the result worse (Entire/inf) | `gemm.rs:371-379` | ✅ |
| H2 | 🔴 High | Invariants can be bypassed through public fields. Silent wrong answers (radius 0.5 → 0) and public-API panics | struct definitions in `hot.rs`, `acc.rs`, `hot.rs:239` | ✅ |
| H3 | 🔴 High | **safe** `pub extern "C" fn` that dereferences raw pointers. Can cause UB from safe Rust | `ffi.rs:9-11` and every entry point | 📖 |
| M1 | 🟠 Medium | `HotLazy` collapses the whole chain to Entire on a Stream-C residual (`lo ≠ 0`) operand | `hot.rs:331-347` | ✅ |
| M2 | 🟠 Medium | Some paths use upward helpers (`add_up`/`mul_up`) that are unsound under FTZ/DAZ without an environment check | `acc.rs:228-263`, `hot.rs:747`, … | 📖 |
| M3 | 🟠 Medium | Complex multiplication (Gauss–Karatsuba) is **2× wider and 3× slower** than the direct formula in the Cold layer | `ops.rs:435-451` | ✅ |
| M4 | 🟠 Medium | Short inputs can cause 0.1–0.8 s delays (a DoS surface via FFI) | `bigint.rs:1084-1088`, `pack.rs`, `transc.rs` | ✅ |
| M5 | 🟠 Medium | Solver cost structure: an accumulator and a BigRat conversion per element, dense SPD storage and an O(n³) estimate | `solver.rs:161-201, 246-333, 387-407` | 📖 |
| M6 | 🟠 Medium | `CandidateView`/`FenceToken` cannot enforce "no release before the fence completes" | `hot.rs:689-813` | 📖 |
| L1–L16 | 🟡 Low | Overflowing additions, undeclared MSRV, duplicate branches, double evaluation, … | §4 | 📖/✅ |

---

## 1. What is done well

- **Proofs and code sit together.** Each module's header comment states its theorems (Theorems 1–6) and assumptions. Examples: Weyl + Perron–Frobenius for SPD, the Higham constants, μ(N) for FP32 radii. A reviewer can therefore check code and proof line by line.
- **Specification bugs are documented as errata (E1–E7) instead of being hidden.** Each item has a reproducing test (for example `merge_flushes_before_limb_overflow`).
- **The Cold paths are pure integer arithmetic and therefore deterministic.**
  - `pack`
  - `ops`
  - transcendental functions (fixed-point directed rounding + explicit tail terms)

  They depend on neither libm nor the FPU state.
- **Every fast path falls back to an exact path.**
  - TwoProd exponent guard + `check_fpu_env()`
  - If the guard fails, it goes to the Layer 1 exact path.

  It also works soundly under no_std (48 tests pass).
- **Dangerous constants are handled deliberately.** The `!(x < y)` pattern is used consistently so that NaN fails every certifying comparison, and `black_box` blocks constant folding of TwoProd.
- **unsafe is kept to a minimum.**
  - The only unsafe code is FFI, `stmxcsr`/`mrs` and the AVX2 kernels.
  - All of it has `// SAFETY:` comments, and `#![deny(unsafe_op_in_unsafe_fn)]` is set.
- **Zero dependencies and a self-contained bench harness** allow reproducible performance measurements.

---

## 2. 🔴 High

### H1. GEMM tile early exit leaves overflowed elements unrecomputed ✅

**Location:** `src/gemm.rs:371-379`

```rust
let all_inf = need.iter().all(|&(i, j)| !out_r[i * p + j].is_finite());
if !all_inf && min_lb > target {
    report.tiles_skipped += 1; // a valid wide ball is already certified
    continue;
}
```

`need` mixes two kinds of elements:
- elements with `out_r > target`
- elements that **overflowed** on the FP32/FMA path (`out_r = inf`, center `±inf` or NaN)

Unless **all** of them are inf, the whole tile is skipped, so the inf elements mixed in are left unrecomputed. The comment "a valid wide ball is already certified" is false for inf elements.

**Reproduction (P1'):** A = `[[1e308 ± 1e300, 1e308]]`, B = `[[10, 1e-10], [-10, 0]]`.

| Option | Center | Radius | Diagnostics |
|---|---|---|---|
| `target_radius: None` | `[0.0, 1e298]` | `[1e301, 1.00000045e290]` | normal |
| `target_radius: Some(1.0)` | `[inf, 1e298]` | `[inf, 1.00000045e290]` | `tiles_skipped: 1`, `RangeWidened` |

- The exact value is `1e309 - 1e309 = 0`. Giving a target radius actually degrades the result to Entire.
- Feeding this output back into `gemm_certified` gives **`InvalidInput`**, because `BallMatrix::valid()` (`gemm.rs:53-55`) rejects inf radii and non-finite centers.

**Also to fix:** the documentation (`gemm.rs:29`) says "`radius[i] = +inf` encodes an Entire element", but `valid()` rejects it. The output representation and the input validation disagree.

**Proposed fix:**
```rust
// always recompute non-finite elements exactly; apply early exit only to finite-radius elements
let (inf_elems, over): (Vec<_>, Vec<_>) =
    need.into_iter().partition(|&(i, j)| !out_r[i * p + j].is_finite());
let skip_over = !over.is_empty() && min_lb_over > target; // compute min_lb from `over` only, too
for (i, j) in inf_elems.into_iter().chain(if skip_over { vec![] } else { over }) { /* exact_element */ }
```
- Unify the Entire representation in one of two ways:
  - (a) `valid()` accepts and propagates `radius == +inf` (center 0).
  - (b) never leave inf in the output.
- Regression test: on the P1' input above, check center 0, a finite radius and `Ok` on re-input, with and without a target.

### H2. Invariants bypassed through public fields — silent wrong answers and panics ✅

The following fields are all `pub`, even though the library's core promise (enclosure) depends on their values being consistent:
- `pure_f64_bitmap`, `stream_b`, `stream_c`, `sideband_r` of `HotTensor`
- `limbs`, `pending_ops`, `active_*` of `ExactIntAcc`
- `phase`, `r` of `HotScalar`

**Reproduction (P5), silent wrong answer:**
```rust
t.set(0, HotScalar { h: 1.0, lo: 0.0, r: 0.5, phase: 0, .. });
t.dot(&ones)               // radius 1/2  (correct)
t.pure_f64_bitmap[0] = u64::MAX;
t.dot(&ones)               // radius 0    ← enclosure violated, returned without error
```
The cause is that the two paths look at different signals:
- `dot` looks only at the bitmap and treats the block as pure (`hot.rs:713`).
- `get` looks at `stream_b`.

**Reproduction (P2), panic:** `HotScalar { phase: 100, .. }.mul(&x)` **panics** with an index out of range in `PHASE_TABLE[self.phase]` (`hot.rs:239`). This violates lib.rs invariant 3 ("No panics across the public API").
- `is_empty`/`is_entire` check only 65 and 66, so 67–255 take the finite path.
- `add` silently returns a garbage value with phase 100 instead of panicking (`to_exact()` is `None`).

`ExactIntAcc` is the same. If a user resets `pending_ops = 0`, the flush budget breaks. The `i64` limbs then silently wrap around in a release build, and the exact sum becomes wrong.

**Proposed fix:** best done before the API is frozen (it is a breaking change).
- Make the fields `pub(crate)` and provide read-only accessors (`stream_a() -> &[f64]`, `limbs() -> &[i64; 90]`, …).
- The `#[repr(C, align(64))]` layout stays the same regardless of field visibility.
- Add a validating constructor `HotScalar::new(h, lo, r, phase, prov) -> Option<Self>`.
- Put `if !self.valid() || !o.valid() { return HotScalar::entire(); }` on the first line of `mul`/`add`, and replace indexing with `.get()`.
- In the same vein, out-of-range index panics in `BallMatrix::at` or `HotTensor::is_pure_block` can be seen as the slice convention. In that case, the wording of lib.rs invariant 3 should be made precise: "data errors are reported as statuses; violated index preconditions panic, as with slices".

### H3. A safe `extern "C" fn` dereferences raw pointers 📖

**Location:** `src/ffi.rs:9-11` and every `#[no_mangle] pub extern "C" fn`

```rust
#![allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn rpsi10_add(a: *const RPsi10Val, ...) -> u8 { ... read_unaligned(a) ... }
```
- The crate is also distributed as an `rlib`. Safe Rust code can therefore pass a non-null dangling pointer without `unsafe`, as in `rpsi10_add(0x1 as *const _, ...)`, which is immediate UB.
- The null check does not prevent this. The clippy warning is silenced with `allow`.
- C users are unaffected, but from the Rust point of view it is an unsound API.

**Proposed fix:**
- Change to `pub unsafe extern "C" fn` and write a `/// # Safety` contract for each function.
- The C ABI, the symbols and `include/rpsi10.h` **do not change**.
- Delete the `allow` line.
- The example signature in §8 of the Rust specification is a safe `pub extern "C" fn`, so record this as erratum E8 (§7).

---

## 3. 🟠 Medium

### M1. `HotLazy` collapses to Entire on a `lo ≠ 0` operand ✅

**Location:** `src/hot.rs:331-347`

```rust
pub fn from_scalar(s: &HotScalar) -> Option<HotLazy> {
    if !s.is_finite() || s.lo != 0.0 { return None; }   // ← None if lo ≠ 0
...
let ol = match HotLazy::from_scalar(o) { Some(x) => x, None => { self.entire = true; return; } };
```

`HotScalar::from_exact` and `from_cold` keep the 113-bit Cold significand as an `h + lo` double-double, so `lo ≠ 0` is common.

**Reproduction (P3):** `s = from_exact(1 + 2⁻⁶⁰)` gives `h=1`, `lo≈8.67e-19`.
- `HotLazy(3).mul_assign(&s)` sets **`entire = true`**.
- `HotScalar::mul` on the same input gives a finite, exact result.

It is not a soundness problem, but a lazy product chain degenerates into an infinite interval without any signal.

**Proposed fix:** absorb `lo` into the absolute radius. It is sound and loses at most 53 bits of precision.
```rust
let r = if s.lo == 0.0 { s.r } else { add_up(s.r, mul_up(s.lo.abs(), phi_up(s.phase))) };
```
However, this fix is safe to call from anywhere only once M2 (FPU-state-independent helpers) is done.

### M2. Upward helpers are not upper bounds under FTZ/DAZ 📖

`up(x) = next_up(x)` itself is an upper bound in every IEEE rounding mode (RD/RZ included). The problem is FTZ/DAZ.

- `mul_up(a, b)`: if the result is in the subnormal range, FTZ flushes it to 0. Then `up(0) = 2⁻¹⁰⁷⁴`, which is **smaller** than the exact value (for example 2⁻¹⁰³⁰).
- `add_up(a, b)`: for example, if `a = 2⁻¹⁰⁰⁰` and `b` is subnormal (> ulp(a)), DAZ reads `b` as 0. Then `up(a) = a + 2⁻¹⁰⁵²`, which is **smaller** than `a + b`.

Most call sites pass `check_fpu_env()` first. The exceptions are:
- `add_radius` at `acc.rs:228-232` and `merge` at `acc.rs:261-263`, which use the radius channel
- the radius accumulation of `HotTensor::dot` at `hot.rs:747`
- the collapse path of `stream.rs`

Shared libraries built with `-ffast-math` are known to turn on FTZ/DAZ in MXCSR at load time (crtfastmath). The assumption "the user does not touch the FPU" is therefore weak.

**Proposed fix:** make the helpers themselves independent of the FPU state. One branch is enough.
- `add_up`: if both operands are non-negative normals, so is the sum. So use the integer path **only when either operand is subnormal** (`decompose_f64` + `round_scaled_to_f64(Ru)`).
- `mul_up`: use the integer path if `exp_of(a) + exp_of(b) < -1021`.
- The FPU environment check then remains only for the EFTs (TwoProd/TwoSum) that depend on RNE.
- Test on x86_64 by turning on FTZ|DAZ with `ldmxcsr` and feeding the counterexamples above (§5).

### M3. Gauss–Karatsuba complex multiplication is a loss in the Cold layer ✅

**Location:** `src/ops.rs:435-451`

**Reproduction (P6):** computed `x·x` for `x = [0.5,1.5] + i[0.5,1.5]`.

| Method | Real part | Time |
|---|---|---|
| Karatsuba (current) | `[-4, 4]` | 88 µs |
| Direct formula `ac − bd` | `[-2, 2]` | 28 µs |

- In Karatsuba's `k1 − k3 = c(a+b) − b(c+d)`, the terms `cb` and `bc` do not cancel in interval arithmetic (the dependency problem). The width therefore doubles.
- A Cold operation has the structure "exact rational + one `pack` per operation". Saving one multiplication raises the number of `pack`s from 6 to 8, which is actually slower.

**Proposed fix:**
- Compute the real and imaginary parts each **in one go on the exact endpoints**, and `pack` only once each.
- In `ac − bd` and `ad + bc` each product uses a different pair of variables, so rectangular inputs get the **exact hull** (optimal width).
- The number of `pack`s drops from 8 to 2.
- The specification ((S) §6 item 2) prescribes three multiplications, so record this as erratum E9 and restrict Karatsuba to the Hot path (§7).

### M4. Delays proportional to the input size (FFI DoS surface) ✅

Probe measurements (release, one warm-up then one run, noisy):

| Input | Result | Time |
|---|---|---|
| `decimal("1e1000")` | Finite | 77 µs |
| `decimal("1e10000")` | Entire | 32 ms |
| `decimal("1e30000")` | Entire | 130 ms |
| `decimal("1e-30000")` | Finite | **533 ms** |
| `decimal("1e100000")` | Entire | **773 ms** |
| `exp(-14000)` | Finite | 101 ms |
| `sin(1e300)` | Finite | 6.3 ms |
| `sin(2^4090)` | Finite | 105 ms |

`rpsi10_from_decimal` accepts up to 4096 bytes, so **a 9-byte input can take 0.8 s**. The causes are:

1. **Every `BigRat` operation normalizes with a schoolbook Euclidean gcd** (`bigint.rs:474-493`).
   - There is a power-of-two shortcut.
   - With a 330,000-bit denominator, a single gcd takes tens to hundreds of ms.
2. **`from_decimal_str` (`bigint.rs:1084-1088`) calls the general gcd via `BigRat::new(n, 10^k)`.** The denominator is known to be `2^k·5^k`, so `remove_factor(2)` and `remove_factor(5)` are enough.
3. **The candidate search of `pack` (`pack.rs:105-175`) does `checked_div`, `mul_pow2` and 13 distance computations per phase, all with normalized BigRats.**

**Proposed fixes (largest effect first):**
- (a) Remove the factors 2 and 5 in `from_decimal_str`.
- (b) Switch the internals of `pack` to unnormalized `(num, den)` integer arithmetic.
  - Candidates of the same phase share `g`, so an integer comparison `|num·2^-a − j·den|` is enough.
  - The lexicographic minimum among the 13 candidates is one of the 1–2 near `round(ratio)`, so the rest can be excluded early.
- (c) Replace the gcd with Lehmer's or the binary gcd.
- (d) Classify inputs that are clearly outside the Cold range (roughly `2^±20211`) by magnitude alone, up front. Since the result must be bit-identical to `pack`'s, apply this **only on the side that is certain to become Entire**.
- (e) Optionally expose the `OpTicks` budget, which only the solvers have, in the Cold API too.

### M5. Solver cost structure 📖

- **Krawczyk and the SPD residual** repeat the following for every matrix element (`solver.rs:161-201`, `387-407`):
  - create a new `ExactIntAcc` (720 B zero-initialized).
  - call `value()`, which goes through the 90-limb `to_bigint`, then `BigRat::mul_pow2`, then `to_f64`.

  n=32 Krawczyk takes about 12 ms because it is dominated by these **n² BigRat conversions**, not by the product injections.
  - Proposal 1: add `ExactIntAcc::reset()`, which zeroes only the limbs used according to the active bitmap.
  - Proposal 2: add `abs_to_f64_up()`, which flushes and then rounds RU directly from the top 2–3 non-zero limbs plus a sticky bit.

  An estimated 5–20× reduction. `gemm::exact_element` and `stream` would gain the same.
- **SPD storage:** the API is sparse (`SparseSym`), but internally it is dense n×n.
  - It keeps the dense arrays `m`, `rad`, `seen` and `l`.
  - It runs an O(n³) `approx_inverse` **only to estimate** λ_min (`solver.rs:319-333`).

  With `SPD_MAX_N = 2048`, six dense arrays (about 170 MB) and about 10¹⁰ flops go into a heuristic, not into the proof.
  - Proposal: replace the estimate with a bisection on β using whether the envelope Cholesky succeeds (reusing the factorization used for the certificate).
  - Switch the storage to envelope/profile form.

### M6. `CandidateView`/`FenceToken` cannot enforce pinning 📖

**Location:** `src/hot.rs:689-813`

The design has `release(fence)` return `Err(view)` for an incomplete fence. But this guarantee is only advisory:
- If the user calls `drop(view)`, the borrow ends and the tensor can be changed. Meanwhile the device (GPU/DMA) keeps reading through the raw pointer it already received. There is no `Drop` implementation.
- The `Result` of `release` has no `#[must_use]`, so ignoring it produces no warning.
- `FenceToken` is tied to the view only by an epoch number, so a different token with the same epoch can release it too.
- The epoch comparison in `certify_dot` is effectively always true, because `set` (`&mut`) cannot be called while a `&` borrow is alive.

**Proposal:**
- Change to `begin_async(&mut self) -> AsyncBorrow<'_>` to take an exclusive borrow.
- Make it releasable only through `AsyncBorrow::wait(self, &FenceToken)`.
- If `Drop` detects an incomplete fence, `debug_assert!`, and in release spin-wait or abort.
- Give each token a unique ID.

---

## 4. 🟡 Low / clean-up items

| ID | Location | Description | Proposal |
|---|---|---|---|
| L1 | `cold.rs:317` | `FRAME_HEADER_BYTES + payload_len`. `payload_len` is a `usize` that came from a `u32`, so on 32-bit targets a debug build panics on overflow (release wraps around, but the length comparison rejects it, so it is harmless) | Use `checked_add` |
| L2 | `Cargo.toml` | MSRV not declared. Uses `as_chunks` (1.88), `f64::next_up` (1.86), `is_multiple_of` (1.87) | Add `rust-version = "1.88"` |
| L3 | `ops/transc.rs:407-409` | A point input (`l == u`) also evaluates `trig_point` twice. `sin_iv` also runs the series separately for each endpoint. The same goes for `exp`/`ln` (`ops.rs:312`, `332`) | An `l == u` shortcut. Compute lower and upper bounds in one go with A/B pairs |
| L4 | `ops/transc.rs:297-306` | `pi_bounds` recomputes the Machin series on every call. About 40 µs at 180 bits, 15–30% of sin(1). Up to 4,270 bits are needed | Build π in as a hex constant of about 4,400 bits and truncate it directionally to the needed precision. Keeps determinism and zero dependencies |
| L5 | `hot.rs:700-702` | `any_empty` in `dot` calls `get()` on **every element** as soon as there is a single impure block | Maintain a per-block "special state count" in `set` |
| L6 | `hot.rs:730-734` | Phase-0 elements of impure blocks also go to `add_product_phase` and promote the accumulator. After that even pure blocks inject 136 bits | Use `add_product` if both phases are 0 |
| L7 | `hot.rs:735-738` | Products of non-zero phases, or `lo ≠ 0`, do a gcd addition into the `extra` BigRat for every element | Promoted accumulators per combined phase, or integer accumulation over a common denominator |
| L8 | `hot.rs:613-615` | `block_r_exp` is fixed by the **first** radius of the block. Later radii outside 2^±127 go to the sideband or are inflated to `MIN_POSITIVE`. `has_sideband` is never reset, and the low 4 bits (flags) of `prov_flags` are always 0 | Re-bias the block exponent, or document it |
| L9 | `bigint.rs:673-677` | The same condition is re-checked inside `if s >= 128` (dead branch) | Delete the inner branch |
| L10 | `stream.rs:40-42`, `126` | Errors ignored with `let _ = acc.add_product(..)`. It practically never fails on finite input, but the reason is not in the code | `debug_assert!(r.is_ok())` with a comment giving the reason, or propagate the status |
| L11 | `acc.rs:245` | `merge` always clones `other` (720 B), even when no promotion or flush is needed | Clone only when needed (`Cow`) |
| L12 | `acc.rs:285-287` | `is_zero` runs `to_bigint()` if there is a non-zero limb | Checking the limbs of a flushed copy is enough |
| L13 | `ops.rs:103-128` | `contains`, `collapse` and `precision_met_*` do not check `is_canonical()` (other operations do). `unwrap_or_default()` hides `None` as `(0,0)` | Unify the entry checks |
| L14 | `ops.rs:487-500` | If `pack` fails, `DiskBall::normalize` returns `Ok` and `RangeWidened` without having brought the center to the Cold representation | An explicit error status, or document it |
| L15 | `ffi.rs:243`, `261-263` | With insufficient capacity it only returns `ResourceLimit` and does not write the required size to `out_len`/`out_count`. `vals == NULL` is also `ResourceLimit` instead of `InvalidInput` | Apply the C convention of writing the required size (size query with cap=0). null is `InvalidInput` |
| L16 | `pack.rs:105-135` | BigRat distance computations for 13 candidates per phase × up to 5 phases. `pack(1/7)` at about 23–33 µs is the floor cost of every Cold operation | The same integer conversion as M4-(b) |

---

## 5. Gaps in testing and verification

The current tests cover the specification tests T1–T8 and representative cases per module well. But H1, H2, M1 and M3 found in this review were **all on paths without tests**. Recommended:

1. **Regression tests:**
   - H1: compare the results with and without a target on the P1' input.
   - H2: no panic on a `HotScalar` with an invalid phase.
   - M1: feed a `lo ≠ 0` operand to `HotLazy` and check for a finite result.
   - M3: check the width of complex multiplication.
2. **Property-based enclosure tests:** check that every `ops`/`HotScalar`/`gemm`/`stream` result contains the exact BigRat value, for random balls and points.
   - If `proptest` is only a **dev-dependency**, it does not conflict with the zero-runtime-dependency policy.
   - A home-grown xorshift loop is an alternative.
3. **FTZ/DAZ mode tests:**
   - Turn on FTZ|DAZ on x86_64 with `ldmxcsr`.
   - Check that every fast path refuses or falls back, and that `add_up`/`mul_up` are upper bounds on the M2 counterexamples.
   - The current `exponent_helper` test asserts only RNE.
4. **Fuzzing (`cargo fuzz`):** `decode_frame`, `ColdRecord::from_bytes`, `BigRat::from_decimal_str`, the FFI entry points.
   - Slow inputs like M4 are caught by timeouts too.
5. **Cross-checks against independent implementations:** randomly compare the `bigint.rs` arithmetic, gcd and `round_scaled_to_f64` with a big-number library as a dev-dependency.
   - Compare the transcendental functions with high-precision reference values. Right now there are only identity checks and approximate agreement with libm.
6. **Miri:** the FFI raw-pointer paths and `read_unaligned`/`write_unaligned`. Exclude the AVX2 kernels and run the scalar paths.
7. **Target matrix (CI):**
   - aarch64: the `mrs fpcr` branch of `check_fpu_env` is currently unverified.
   - i686: the path with every fast path disabled; L1's 32-bit overflow also shows up here.
   - `--no-default-features`.

---

## 6. Build and configuration

- **Conflict between cdylib and no_std:** `cargo clippy --no-default-features` fails because the cdylib has no allocator and no panic handler (currently worked around by documentation).
  - Splitting the C ABI into a separate crate (`rpsi10-capi`, a workspace) is recommended.
  - The core `rlib` can then be checked as pure no_std.
  - The `unsafe extern` of H3 is also isolated in that crate.
- **`[profile.release] lto = false`:** for the cdylib distribution, `lto = "thin"` and `codegen-units = 1` are worth considering. TwoProd is protected by `black_box`, so LTO poses no soundness risk.
- **MSRV:** see L2.

---

## 7. Proposed additions to the specification errata

It is proposed to add the following items to `SPEC_ERRATA.md`. (→ applied as E8–E10 together with E11–E13; see §9)

| # | Location | Current specification | Proposed correction | Reason |
|---|---|---|---|---|
| E8 | Rust specification §8 (`rpsi10_add` example) | safe `pub extern "C" fn` | `pub unsafe extern "C" fn` (same C ABI) | H3: UB from safe Rust through dangling pointers |
| E9 | (S) §6 item 2 `ComplexBall` | 3-multiplication Gauss–Karatsuba | Cold: direct formulas `ac−bd`, `ad+bc` on exact endpoints (2 packs). Karatsuba only for Hot | M3: 2× the width, 3× the time |
| E10 | Rust specification §7.1 / (S) per-tile early-exit guard | "return the valid wide ball immediately" | An overflowed non-finite element is not a "valid wide ball", so always recompute it exactly and apply early exit only to finite-radius elements (specification supplement) | H1 |

---

## 8. Recommended order of work

1. **H1, the panic part of H2, M1**: local fixes and regression tests, about half a day.
2. **M2**: subnormal integer paths for `add_up`/`mul_up` and FTZ/DAZ tests.
3. **H3**: switch to `unsafe extern "C"` and write `# Safety` docs. If possible, split into a capi crate (§6).
4. **Encapsulation of H2**: a breaking API change, so do it before the 1.0 freeze.
5. **M3, M4(a)(b)**: precision and latency improvements. The most noticeable effect.
6. **M5, L3, L4, L16**: performance.
7. **§5 test infrastructure**: property tests, fuzzing, CI matrix.

---

## 9. Status of fixes (2026-12-09)

The four-stage plan of the guide `rpsi10 (1).md` (1: H1–H3, M1, M2; 2: encapsulation, M6, workspace split; 3: performance; 4: L items, tests, errata) has been applied.
Test names mix unit tests (module path omitted) and [tests/review_regressions.rs](../../tests/review_regressions.rs) (prefixed with the item ID).

### 9.1 Per item

| ID | Fix | Location | Verification |
|---|---|---|---|
| H1 | Non-finite (overflowed) elements are always recomputed exactly, regardless of the target radius. Early exit applies only to finite-radius elements. Unrepresentable elements are the canonical Entire `(+0.0, +∞)`, which `valid()` accepts | [gemm.rs](../../src/gemm.rs) | `target_radius_triggers_exact_recompute`, `h1_gemm_target_radius_recomputes_overflowed_elements`, `h1_gemm_true_overflow_is_canonical_entire` |
| H2 | Fields of the Hot types and `ExactIntAcc` made `pub(crate)`, with accessors. `is_pure_block -> Option<bool>`. Forged values give Entire/`InvalidInput` without panics | [hot.rs](../../src/hot.rs), [acc.rs](../../src/acc.rs) | `invalid_states_are_rejected_without_panics`, `h2_invalid_hot_values_are_rejected_without_panics` |
| H3 | C ABI split into the [capi/](../../capi/) crate (`rpsi10-capi`). `pub unsafe extern "C" fn` + `# Safety`, `catch_unwind` on every entry point | [capi/src/lib.rs](../../capi/src/lib.rs) | `ffi_add_and_errors`, `ffi_null_pointers_are_invalid_input`, `abi_layout` |
| M1 | `HotLazy::from_scalar` absorbs the residual into the radius: `r' = RU(r + \|lo\|·φ_up)` | [hot.rs](../../src/hot.rs) | `lazy_chain_absorbs_stream_c_residual`, `m1_lazy_chain_with_residual_stays_finite_and_sound` |
| M2 | Subnormal and boundary operands take the integer path. **Additional finding (§9.3)**: zero/sign tests unified as bit tests behind an optimization barrier (`opaque_bits`) | [fpu_guard.rs](../../src/fpu_guard.rs) and others | `m2_add_up_mul_up_are_tight_on_subnormals`, `m2_directed_helpers_are_sound_under_ftz_daz` |
| M3 | Cold complex multiplication uses the direct formulas on exact endpoints (2 `pack`s). Karatsuba kept as `mul_karatsuba` | [ops.rs](../../src/ops.rs) | `m3_complex_mul_direct_is_tight` |
| M4 | (a) Decimal literals first get magnitude bounds from their exponent, deciding Entire/the minimal ball immediately. (b) The `pack` candidate search uses integer fraction comparisons (BigRat gcd removed). (c) Lehmer gcd | [bigint.rs](../../src/bigint.rs), [pack.rs](../../src/pack.rs) | `integer_pack_is_bit_identical_to_reference` (bit-identical to the previous implementation), `decimal_parse_matches_gcd_reduction`, `lehmer_gcd_matches_euclid`, `m4_extreme_decimal_literals_are_decided_by_magnitude` |
| M5 | Krawczyk: one accumulator reused with `reset()`, BigRat conversion removed with `abs_to_f64_up()`. SPD: profile (envelope) storage Cholesky, inverse-iteration estimate (1–2 factorizations) | [solver.rs](../../src/solver.rs), [acc.rs](../../src/acc.rs) | `abs_to_f64_up_matches_bigrat_path`, `reset_is_indistinguishable_from_new`, `spd_indefinite_with_negative_alpha`, `spd_dense_profile` |
| M6 | `begin_async(&mut self) -> (AsyncBorrow, FenceToken)`. `Drop` of `AsyncBorrow` waits for the fence to complete. Changing the tensor while it is borrowed is a compile error | [hot.rs](../../src/hot.rs) | `async_borrow_drop_waits_for_the_fence`, `candidate_view_rejects_nan_and_certifies` |
| L1 | `checked_add` | [cold.rs](../../src/cold.rs) | Existing frame tests |
| L2 | `rust-version = "1.88"` | `Cargo.toml` | CI (1.88 not available locally) |
| L3 | `trig_point` once if `l == u`. `exp`/`ln` unchanged (§9.2-6) | [ops/transc.rs](../../src/ops/transc.rs) | Transcendental tests |
| L4 | π built in as a 4 414-bit hex table (Machin only for higher precision) | [ops/transc.rs](../../src/ops/transc.rs) | `pi_table_matches_machin` |
| L5 | Per-block `special_count` reduces the special-state checks in `dot` | [hot.rs](../../src/hot.rs) | Existing `dot` tests |
| L6 | `add_product` (no promotion) if both phases are 0 | [hot.rs](../../src/hot.rs) | `dot_mixed_phases_and_residuals_is_exact` |
| L7 | Exact accumulators per combined phase (per-element BigRat removed) | [hot.rs](../../src/hot.rs) | Same |
| L8 | Policy documented (exponent fixed by the first radius; out-of-range radii rounded up or sent to the sideband). `has_sideband` recomputed on every `set` | [hot.rs](../../src/hot.rs) | — |
| L9 | Dead branch deleted | [bigint.rs](../../src/bigint.rs) | — |
| L10 | `debug_assert!` + radius `+∞` on failure (sound degradation) | [stream.rs](../../src/stream.rs) | — |
| L11 | `other` cloned only when promotion is needed | [acc.rs](../../src/acc.rs) | `merge_of_mixed_modes_without_clone_is_exact` |
| L12 | Decided by a read-only carry propagation | [acc.rs](../../src/acc.rs) | Existing tests |
| L13 | Non-canonical records: precision predicates `false`, three-valued predicates `Unknown`, `collapse` Entire | [ops.rs](../../src/ops.rs) | `l13_non_canonical_records_give_no_information` |
| L14 | `normalize` failure reported as `ResourceLimit` + `OVERFLOW` | [ops.rs](../../src/ops.rs) | — |
| L15 | Required size always written, size query with `buf = NULL, cap = 0`, null is `InvalidInput` | [capi/src/lib.rs](../../capi/src/lib.rs) | `frame_size_query_reports_required_size` |
| L16 | Same as M4(b) | [pack.rs](../../src/pack.rs) | Same |

**§5 test gaps:** 1 (regression) ✅, 3 (FTZ/DAZ) ✅. 2 (property) is partly covered by home-grown xorshift cross-checks without dependencies (`pack` 300 cases, accumulator 400 cases, `add_up`/`mul_up` 4 000 cases). 5 (cross-checks) is partly covered by Lehmer↔Euclid, π table↔Machin, `pack`↔previous implementation. 4 (fuzzing) has not been started. 6 (Miri) and 7 (target matrix) were written into [.github/workflows/ci.yml](../../.github/workflows/ci.yml), and all of them passed on GitHub Actions ([§9.4](#94-what-could-not-be-verified-locally)).

**§6 build:** workspace split ✅ (the core `rlib` passes clippy with `--no-default-features`). `lto` is unchanged.

**Performance (release, same machine, same result signature):**

| Input | Before | After |
|---|---|---|
| `decimal("1e-100000")` | 1.38 s | 0.2 µs |
| `decimal("1e-30000")` | 184 ms | 0.2 µs |
| `decimal("1e-6000")` / `("1e6000")` | 160 ms / 62 ms | 3.7 ms / 2.2 ms |
| `pack(1/7)` | 32 µs | 5.4 µs |
| `pack(1/3 + 2^-500)` | 90 µs | 9.0 µs |
| `pack(1/3 + 1e-6000)` | 41.5 ms | 2.4 ms |
| `exp(-14000)` | 60 ms | 0.14 ms |
| `sin(1e300)` / `sin(1/3)` | 3.2 ms / 182 µs | 0.72 ms / 64 µs |
| Complex multiplication | 66 µs (Karatsuba) | 24 µs (direct formula) |

### 9.2 Where the fixes differ from the guide

1. **M2 `a == 0.0` check:** under DAZ, subnormals also compare equal to `0.0`, so it is unsound by itself. A bit test was used, and because of §9.3 that too was moved behind a barrier.
2. **M4 shortcut thresholds (6100 / −9100):** they do not match the representable range. The correct boundaries are `|x| ≥ 2^30002` → Entire and `|x| < 2^-30000` → minimal ball (erratum E13).
3. **Field names in the M1 sketch:** they differ from the actual struct, so they were adapted to the actual fields.
4. **FTZ/DAZ test:** the sketch asserts with MXCSR still set. If it fails, FTZ is left on in the thread, so the assertions are made **after restoring** it.
5. **Timing assertions (M4):** they fluctuate with the machine and load, so the regression tests assert only behavior, and the timings are kept in the bench and the table above.
6. **50% saving for `exp`/`ln` in L3:** the lower- and upper-bound kernels are evaluations with different directed roundings and cannot be computed in one go, so they were kept (only the `l == u` shortcut for the trigonometric functions was applied).
7. **`reset()` sketch:** it missed resetting `phase_promoted` and `contributions`, so everything is reset, and a test confirms it is indistinguishable from `new()`.
8. **SPD eigenvalue bisection:** it needs about 50 factorizations. It was replaced with inverse iteration (1–2 envelope factorizations) + one final certifying factorization.
9. **Crate location:** `capi/` instead of `crates/rpsi10-capi`, to keep the root package as is and not change existing paths.

### 9.3 Newly found defect: LLVM turns bit tests into float comparisons

The M2 regression test (calling `add_up`/`mul_up` with FTZ|DAZ set) failed. `add_up(3·2⁻¹⁰⁷⁴, 3·2⁻¹⁰⁷⁴)` returned `3·2⁻¹⁰⁷⁴`, half of the exact value.

- **Cause:** `is_zero_bits(x) = x.to_bits() << 1 == 0` compiles to `ucomisd x, 0.0`. LLVM assumes the default FP environment (`denormal-fp-math=ieee`), so the transformation is legal, but under DAZ a subnormal compares equal to 0.
- **Impact:** every zero/sign test that claimed to be "independent of the FPU state": radius accumulation (`add_radius`, `merge`), the pure-block test (`r_f32 == 0`), keeping Stream-C residuals, the `Entire · 0` test, `canon`, `decompose_f64`.
- **Fix:** `fpu_guard::opaque_bits` passes the bits through an empty `asm!` block (zero instructions, `pure, nomem`) so the optimizer cannot turn them back into a float comparison. Miri and other architectures use `black_box` instead. All of the tests above were changed to `is_zero_bits`/`is_nonneg_bits`/`is_pos_bits`, and the generated code was confirmed to use `testq` (integer). Result signatures and bench numbers did not change.
- **Remaining scope:** FP paths such as `solver` and GEMM Layer 0 check the environment with `check_fpu_env()` on entry, so they keep ordinary comparisons.

### 9.4 What could not be verified locally

The local environment at the time of the review (x86_64 Windows, toolchain 1.100.1) could not run the following. All of them later passed on GitHub Actions CI (2026-12-10).

- MSRV 1.88 build: tests pass on Linux, Windows and macOS
- i686: tests pass. On the first run some tests assumed the fast paths, so they were fixed to check the designed behavior of platforms where the FPU state cannot be read (GEMM `ExactOnly`, solvers `Unsupported`). The SPD solver was reordered to validate its input before the FPU check.
- aarch64 (the `mrs fpcr` branch): tests pass on Apple Silicon macOS
- Miri: the `rpsi10-capi` tests pass
- The CI workflow itself: confirmed that all of the above really run

---

## Appendix A. Reproduction code (probe excerpt)

Put `rpsi10 = { path = "…/rpsi10" }` in `Cargo.toml` and run in release. All of the assertions below **pass on the current code**, that is, the defects reproduce as they are. After the fixes, flip the assertions and use them as regression tests.

```rust
use rpsi10::gemm::{gemm_certified, BallMatrix, GemmOptions};
use rpsi10::hot::{HotLazy, HotScalar, HotTensor};
use rpsi10::*;

// H1 (P1'): with a target, element (0,0) is left as inf
let a = BallMatrix::new(1, 2, vec![1e308, 1e308], vec![1e300, 0.0]).unwrap();
let b = BallMatrix::from_points(2, 2, vec![10.0, 1e-10, -10.0, 0.0]).unwrap();
let (m, rep) = gemm_certified(&a, &b, &GemmOptions { target_radius: Some(1.0), ..Default::default() }).value.unwrap();
assert!(m.center[0].is_infinite() && rep.tiles_skipped == 1);          // current behavior (bug)

// H2 (P2): public-API panic (wrap it in catch_unwind or run it separately to run the code that follows)
let bad = HotScalar { h: 1.0, lo: 0.0, r: 0.0, phase: 100, prov: Provenance::Exact };
let _ = bad.mul(&HotScalar::point(2.0).unwrap());                       // index out of bounds

// H2 (P5): radius lost by tampering with the bitmap
let mut t = HotTensor::zeros(4);
t.set(0, HotScalar { h: 1.0, lo: 0.0, r: 0.5, phase: 0, prov: Provenance::InputDominated });
let ones = HotTensor::from_f64(&[1.0; 4]).value.unwrap();
t.pure_f64_bitmap[0] = u64::MAX;
assert_eq!(t.dot(&ones).value.unwrap().radius(), Some(BigRat::zero())); // exact value is 1 ± 0.5, but radius 0

// M1 (P3): HotLazy collapse
let s = HotScalar::from_exact(&(BigRat::one() + BigRat::pow2(-60)), &BigRat::zero(), 0).unwrap();
let mut lz = HotLazy::from_scalar(&HotScalar::point(3.0).unwrap()).unwrap();
lz.mul_assign(&s);
assert!(lz.entire);                                                     // HotScalar::mul is finite

// M4 (P4): latency
let t0 = std::time::Instant::now();
let _ = ops::decimal("1e-30000");                                       // ≈ 0.5 s
println!("{:?}", t0.elapsed());
```

Measurement environment: Windows 11, rustc 1.100.1, `--release`. Absolute times fluctuated by about ±50% with system load (for example `sin(1)` was 140 µs in the bench and 260–380 µs in the probe). The conclusions rely only on relative comparisons (2× the width, 3× the time, the order of hundreds of ms).
