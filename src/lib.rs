//! # R_Psi v10.0 — 이중 계층 공생형 인증 실수 연산 체계
//!
//! Reference implementation of the `rpsi10` crate specification.
//!
//! ## 글로벌 불변식 (Global invariants)
//!
//! 1. **Enclosure.** Every finite value is a closed ball `B(c, r) = {x : |x - c| <= r}`.
//!    Every operation either returns a ball that contains the exact mathematical
//!    result for *all* admissible inputs, or returns a non-`Ok` [`RPsiStatus`]
//!    explaining why containment cannot be guaranteed.
//! 2. **Determinism.** Cold-profile results (`pack`, `ops`, wire format) use integer
//!    arithmetic only (no `libm`, no FPU state) and are bit-identical on every CPU.
//! 3. **Errors are statuses, not panics.** Invalid input, numerical domain
//!    errors, overflow and resource exhaustion are reported through
//!    [`RPsiStatus`] (or `None`/Entire); every value a caller can construct
//!    through the public API is validated (fields of the Hot types and of
//!    [`ExactIntAcc`] are crate-private). Out-of-range slice indexing by the
//!    caller (e.g. `HotTensor::stream_a()[i]`) may panic as usual in Rust.
//!    The C ABI lives in the separate `rpsi10-capi` crate, which wraps every
//!    entry point in a `catch_unwind` firewall.
//! 4. **No fast-math.** No FP reassociation or contraction is ever relied upon; EFTs
//!    use explicit `mul_add` only after the FPU environment guard passes
//!    (RNE, FTZ = DAZ = 0) and the exponent guard of Theorem 3.
//! 5. **Canonical zero.** Zero centers are always `+0`; `-0.0` never escapes a view.
//!
//! ## Layer map
//!
//! | Layer | Module | Role |
//! |---|---|---|
//! | 0   | [`fpu_guard`], [`gemm`] | guarded FMA EFT, post-certified mixed-precision GEMM |
//! | 0.5 | [`u9`] | 32-term algebraic block reduction + 2-bit predictor |
//! | 1   | [`acc`] | 90-limb radix-2^48 redundant exact integer accumulator |
//! | 2   | [`stream`] | non-destructive observation, replayable / one-shot streams |
//! | Cold | [`cold`], [`pack`](mod@pack) | 32-byte wire records, RPS10 frames, deterministic `pack` |
//! | Hot  | [`hot`], [`phase`] | 64-element AoSoA tensor, elision bitmap, F_65 phases |

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]
// `!(x < y)` is used deliberately so that NaN fails every certification guard.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

extern crate alloc;

pub mod acc;
pub mod bigint;
pub mod cold;
pub mod fpu_guard;
pub mod gemm;
pub mod hot;
pub mod ops;
pub mod pack;
pub mod phase;
pub mod solver;
pub mod status;
pub mod stream;
pub mod u9;

pub use acc::ExactIntAcc;
pub use bigint::{BigInt, BigRat};
pub use cold::{decode_frame, encode_frame, ColdRecord, FrameMode};
pub use hot::{HotScalar, HotTensor};
pub use ops::{ComplexBall, DiskBall};
pub use pack::pack;
pub use status::{
    Collapse, DiagInfo, Provenance, RPsiOutcome, RPsiStatus, RoundingMode, TriBool, ValueKind,
};
