# R_Psi v10.0 Specification Errata (per the rpsi10 implementation)

**English** | [한국어](../ko/SPEC_ERRATA.md)

These are corrections to the specification text that were found while implementing and reviewing it. Every item is verified by code and tests.
Section numbers refer to `spec/r_psi_v10_0_rust.md` (the Rust specification); (S) refers to `spec/r_psi_v10_0_standalone_specification.md`. The English translations keep the section numbering of the Korean originals in `docs/ko/spec/`.

| # | Location | Current specification | Correction | Supporting code / test |
|---|---|---|---|---|
| E1 | §9 T3 | `n=3, a=-1, b=0, d=-1` | `n=1, a=-1, b=1, d=-1` (the same value, 3/10) | `tests/spec_tests.rs` T3 |
| E2 | §5 candidate set C | `Δ = e_mag - clamp4096(e_mag)` | In addition to the original candidate, also evaluate the candidate `Δ = e_mag - clamp(e_mag, -3982, 4206)` | `src/pack.rs` `choose_center`, T2 |
| E3 | §6 `stream_b` | `Vec<Option<HotMetaBlock64>>` | `Vec<Option<Box<HotMetaBlock64>>>`, allocated lazily | `src/hot.rs`, `side_streams_are_lazy_and_tiny_lanes_round_up` |
| E4 | §6 / (S)§1.2 Hot radius | Unit not stated | Every Hot radius is in **absolute units**; the phase factor applies to the center only | `radii_are_absolute_units`, `cross_phase_mul_add_enclose_exact_balls` |
| E5 | §7.3 `merge` | Flush when `p_self + p_other >= 16384` | Flush when `p_self + p_other + 1 >= 16384`; after merging, `pending = p_self + p_other + 1` | `src/acc.rs`, `merge_flushes_before_limb_overflow` |
| E6 | (S) sparse SPD | Describes point matrices only | A ball matrix `[C-R, C+R]` is decided by `‖E‖∞ + ‖R‖∞ < β-α` | `src/solver.rs` `certify_spd_ball` |
| E7 | §4 worst F₆₅ gap | `[160/81, 2]` | `[160/81, 2]` and `[1, 81/80]` tie for the maximum, 1/161 | `src/phase.rs` `worst_octave_gap_is_1_over_161` |
| E8 | §8 C ABI (the `rpsi10_add` example) | A safe `pub extern "C" fn`, `cdylib` of the core crate | `pub unsafe extern "C" fn` in the separate crate `rpsi10-capi`, with a `# Safety` contract and a `catch_unwind` firewall. Size-query convention (`buf = NULL, cap = 0`) | `capi/src/lib.rs`, `ffi_null_pointers_are_invalid_input`, `frame_size_query_reports_required_size` |
| E9 | (S) §6 item 2 `ComplexBall` | 3-multiplication Gauss–Karatsuba | Cold: direct formulas on exact endpoints, `re = ac − bd`, `im = ad + bc` (2 `pack`s). Karatsuba only for the Hot cost model | `src/ops.rs` `ComplexBall::mul`, `m3_complex_mul_direct_is_tight` |
| E10 | §7.1 / (S) GEMM tile early exit | "Return the valid wide ball immediately" | Non-finite (overflowed) elements are always recomputed exactly. The early exit applies only to elements with a finite radius. An unrepresentable element is the canonical Entire `(+0.0, +∞)`, which `valid()` accepts as input | `src/gemm.rs`, `h1_gemm_*` |
| E11 | §7.1 FPU guard | Only states that `add_up`/`mul_up` are independent of the FPU state | Subnormal operands and boundary products take the integer path. **Zero/sign tests must be done on bit patterns the optimizer cannot see** (details below) | `src/fpu_guard.rs` `opaque_bits`, `m2_directed_helpers_are_sound_under_ftz_daz` |
| E12 | §6 Hot types, §7.3 accumulator API | Public fields, `is_pure_block -> bool`, `begin_async(&self)` | Crate-private fields with accessors. `is_pure_block -> Option<bool>`. `begin_async(&mut self) -> (AsyncBorrow, FenceToken)` (waits for the fence on drop). `ExactIntAcc::reset()` | `src/hot.rs`, `src/acc.rs`, `h2_invalid_hot_values_are_rejected_without_panics` |
| E13 | §5 `pack` (addition) | Cases decided by magnitude alone are not described | `\|x\| ≥ 2^30002` → Entire, `\|x\| < 2^T_MIN` → center 0 with `r = 2^T_MIN`. Decimal literals are decided from the exponent alone | `src/pack.rs` `pack_by_magnitude_e9`, `m4_extreme_decimal_literals_are_decided_by_magnitude` |

## Details

**E1.** §3.1 requires `gcd(|n|, 30) = 1`, so a record with `n = 3` is non-canonical and must be rejected by the decoder.

**E2.** For `m = 1/(5^2000+1)`, `e_mag ≈ -4644`. Cancelling only `Δ = -548` as the specification says
clamps `a = clamp(-4208) = -4096`, which wipes out the whole 113-bit mantissa and packs the result to 0.
For `a = ⌊log₂(|m|/S)⌋ - 112` to stay in range, the target exponent must lie in `[-4096+112, 4096+112]`.
Because the phase `(b*, d*)` is rounded to integers, `log₂ S` can miss the target by up to ±0.8 bits, so a 2-bit margin is kept on each side.
That gives the window `[-3982, 4206]`. The candidate is only added, so the lexicographically optimal choice can never get worse.

**E3.** An inline `Option` takes 456 B per block even when it is `None`. With a `Box` it shrinks to 8 B per block,
and with lazy allocation a pure tensor uses 0 B. `stream_c` is allocated lazily too.
The 24 B `Vec` header per block also drops to 0 for pure tensors. `compact()` frees both streams once every block is pure again.

**E4.** The following radii are all absolute error bounds in the same unit as the number itself:
- `HotScalar::r`
- the decoded `r_f32` lanes (`HotMetaBlock64::abs_radius_upper`)
- `sideband_r`

The phase scale `φ = 3^b0 5^d0` multiplies the center only. Radius terms that involve the center are bounded with `phi_up(idx) ≥ φ` (rounded up).
This covers `|x|·r_y` and the TwoProd·TwoSum errors. Because users of a radius never multiply it by φ, the failure mode of forgetting that multiplication, which would shrink a radius by up to 50 625×, cannot occur.
`HotLazy` keeps `phi_hi ≥ 3^b 5^d` with an upward multiplication at every step and resets it to the exact value on folding.

**E5.** Right after a flush every limb is in `[0, 2^48)`, and one injection moves a limb by less than `2^48`.
So a limb's magnitude is at most `(pending + 1)·2^48`. Adding two accumulators adds one more of these `2^48` baselines.
Under the specification's rule, merging a freshly flushed accumulator (`pending = 0`) about 2^15 times overflows an `i64` limb.
The test reproduces this case with 40 000 merges.

**E6.** For symmetric `|A - C| ≤ R`, Weyl's inequality and `ρ(A-C) ≤ ρ(R) ≤ ‖R‖∞` (Perron–Frobenius) give
`λ_min(A-αI) ≥ (β-α) - ‖E‖∞ - ‖R‖∞`. The Gershgorin shortcut also uses `c_ii - r_ii - Σ_j(|c_ij| + r_ij)`, rounded down.
`E` is exactly symmetric, because each lower-triangle entry is computed exactly once and added to both rows.
`|E_ij|` is rounded up, and the final comparison is done in exact rationals.

**E7.** Because of the reciprocal symmetry of the octave, `2/(160/81) = 81/80`, the two intervals have the same gap.

**E8.** The safe `extern "C" fn` of the specification's example dereferences raw pointers, so a safe Rust caller could cause UB with a dangling pointer.
The ABI seen from C is the same with or without `unsafe`. Moving the entry points into a separate crate lets the core `rlib` be checked cleanly as `no_std + alloc`,
and confines `unsafe` to that crate. Entry points with an output buffer always write the required size to `*out_len`/`*out_count`
and return `ResourceLimit` when the buffer is too small. A null pointer (except for a zero-capacity size query) is `InvalidInput`.

**E9.** In the direct formulas each variable appears only once per component, so for rectangular inputs they give the exact hull of the real and imaginary parts.
For the square of `[0.5, 1.5] + i[0.5, 1.5]`, the real part is `[-2, 2]` with the direct formula and `[-4, 4]` with Karatsuba. The number of `pack`s also drops from 8 to 2.

**E10.** The FP result of an overflowed element (a `±∞` or NaN center) is not a "valid wide ball".
The early-exit test (`min_lb > target`) must apply only to elements with a finite radius; non-finite elements are recomputed on the exact path regardless of the target radius.

**E11.** Sending subnormals to the integer path is not enough. LLVM assumes the default FP environment (`denormal-fp-math=ieee`)
and turns a bit test such as `x.to_bits() << 1 == 0` into `x == 0.0` (`ucomisd`). Under DAZ that comparison is true for every subnormal,
so `add_up(3·2⁻¹⁰⁷⁴, 3·2⁻¹⁰⁷⁴)` returned `3·2⁻¹⁰⁷⁴` (half the exact value). The implementation passes the bits through an empty `asm!` block (zero instructions)
so that the optimizer cannot turn them back into a float comparison. Every zero/sign test that affects soundness (radius accumulation, the pure-block test, preserving the Stream-C residual,
the `Entire · 0` test, `decompose_f64`) uses this helper. We propose adding a sentence to the specification saying that "independent of the FPU state" must hold
**at the level of the generated code**, not merely as integer arithmetic at the source level.

**E12.** With public fields, a value such as `phase = 100` could be built directly, causing a panic or a silent wrong answer (radius 0.5 → 0).
The invariants (`phi_hi ≥ 3^b 5^d`, consistency of the bitmap, metadata and sideband, the accumulator's carry budget) are maintained only through constructors and mutating methods.

**E13.** A center has magnitude `|c| < 2^20212` and a radius satisfies `r < 2^(T_MAX+1) = 2^30001`, so no finite ball encloses a value with `|x| ≥ 2^30002`.
Conversely, if `|x| < 2^T_MIN`, every candidate center packs to 0 and the radius becomes the smallest unit, `2^T_MIN`.
A literal such as `1e-100000` needs only its exponent for this decision, so `10^100000` never has to be formed (1.38 s → 0.2 µs).
