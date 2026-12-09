# rpsi10 — R_Psi v10.0 Certified Real Arithmetic (Rust reference implementation)

**English** | [한국어](docs/ko/README.md)

**rpsi10** is the Rust reference implementation of the specification *R_Psi v10.0: Dual-Layer Symbiotic Certified Real Arithmetic*.

Every number is handled as a **ball** `B(c, r) = { x : |x − c| ≤ r }`. Every operation produces one of two results:
- a ball that is **guaranteed to contain** the mathematically exact result
- a **status code** that says why containment cannot be guaranteed

It never returns a value that is merely "mostly right" the way floating point does, and there is no path that silently returns a wrong value.

```text
f64      : 0.1 + 0.2                      = 0.30000000000000004
rpsi10   : decimal("0.1") + decimal("0.2") = exactly 3/10 (radius 0, Provenance::Exact)

f64      : 1e100·1 + 1·1 + (−1e100)·1     = 0
rpsi10   : dot_f64([1e100, 1, −1e100], [1, 1, 1]) = exactly 1

f64      : exp(−1000)                     = 0 (underflow)
rpsi10   : cmp_lt(0, exp(−1000))          = TriBool::True (proves it is positive)
```

| Document | Contents |
|---|---|
| **README.md** (this document) | Overview, quick start, build, architecture, performance summary, limitations. Korean version: [docs/ko/README.md](docs/ko/README.md) |
| [**docs/en/GUIDE.md**](docs/en/GUIDE.md) | Core concepts, Rust API usage with examples, serialization format, `no_std`, performance details, verification |
| [**docs/en/C_API.md**](docs/en/C_API.md) | C ABI: build and link, conventions, function list, C examples |

Every document has an English version (the default) and a Korean version. The English documents are in `docs/en/` (plus `README.md` and `SECURITY.md` at the top level), and the Korean ones are in `docs/ko/` under the same file names. The R_Psi v10.0 specifications were originally written in Korean: `docs/ko/spec/` keeps the originals unchanged, and `docs/en/spec/` holds their English translations. Some source comments, including part of the API documentation from `cargo doc`, are still in Korean.

---

## Contents

1. [Features](#1-features)
2. [Quick start](#2-quick-start)
3. [Installation and build](#3-installation-and-build)
4. [Key concepts](#4-key-concepts)
5. [Architecture](#5-architecture)
6. [Performance summary](#6-performance-summary)
7. [Tests](#7-tests)
8. [Limitations and caveats](#8-limitations-and-caveats)
9. [Related documents](#9-related-documents)
10. [Repository layout](#10-repository-layout)
11. [Authors and license](#11-authors-and-license)

---

## 1. Features

| Feature | Description |
|---|---|
| **Enclosure** | A returned ball contains the exact result for every admissible input. When that cannot be guaranteed, only a status code is returned, without a value. |
| **Determinism** | The Cold profile (`ops`, `pack`, wire format) uses integer arithmetic only. It uses neither `libm` nor the FPU state, so results are **bit-identical** on every CPU. |
| **Status instead of panics** | Invalid input, domain errors, overflow and resource exhaustion are all reported as an [`RPsiStatus`](docs/en/GUIDE.md#13-result-status--value--diagnostics). Every value that can be built through the public API is validated. |
| **No fast-math** | Nothing relies on FP reassociation or implicit FMA contraction. Error-free transforms (EFT) use `mul_add` only after passing the FPU environment guard (RNE, FTZ = DAZ = 0) and the exponent guard. |
| **Canonical zero** | A zero center is always `+0`. `-0.0` never leaks through any view. |
| **Zero dependencies** | Multi-precision integers (`BigInt`/`BigRat`), transcendental functions and CRC-32 are all implemented in the crate. |
| **`no_std + alloc`** | The core crate builds without `std`. Fast paths that need FMA fall back to the exact integer paths automatically. |
| **C ABI** | The separate crate `rpsi10-capi` provides a C99 header and a `cdylib`/`staticlib`. Every entry point runs inside a panic firewall (`catch_unwind`). |

This is a **reference implementation**. It puts conformance to the specification and verifiability ahead of peak speed.
- Cold scalar operations take microseconds.
- Bulk operations through Layers 0–1 and the Hot layer are certified in about 6–24× the time of a plain, non-vectorized f64 loop for exact dot products, and 0.7–1.4× for GEMM ([§6 Performance summary](#6-performance-summary)).

---

## 2. Quick start

The crate is not published on crates.io (`publish = false`). Add it to `Cargo.toml` as a git dependency:

```toml
[dependencies]
rpsi10 = { git = "https://github.com/limjs245/R_Psi" }
```

With a local clone of the repository, a path dependency (`rpsi10 = { path = "../R_Psi" }`) works too.

```rust
use rpsi10::bigint::BigRat;
use rpsi10::{ops, Collapse, RPsiStatus, RoundingMode, TriBool};

let a = ops::decimal("0.1").value.unwrap();
let b = ops::decimal("0.2").value.unwrap();

let out = ops::add(&a, &b);
assert_eq!(out.status, RPsiStatus::Ok);
let sum = out.value.unwrap();

// the {2,3,5}-rational format represents 0.1, 0.2 and 0.3 exactly
let exact = BigRat::from_decimal_str("0.3").unwrap();
assert_eq!(ops::contains(&sum, &exact), TriBool::True);
assert!(sum.is_point()); // radius 0

match ops::collapse(&sum, RoundingMode::Rne) {
    Collapse::Unique(x) => println!("0.1 + 0.2 = {x}"), // 0.1 + 0.2 = 0.3
    Collapse::Ambiguous { lo, hi } => println!("a value in [{lo}, {hi}]"),
    Collapse::Empty | Collapse::Entire => unreachable!(),
}
```

Three things to remember:

1. **Every call returns an [`RPsiOutcome`](docs/en/GUIDE.md#13-result-status--value--diagnostics).** `value` is `Some` only when `status == Ok`.
2. **Results are balls (`ColdRecord`).** When you need an f64, *observe* the ball with [`collapse`](docs/en/GUIDE.md#15-observation-and-three-valued-logic). Observation does not change the original.
3. **Comparisons are three-valued.** `<` between balls returns `True`, `False` or `Unknown` (overlap).

Where to go next:
- Error handling, transcendental functions, dot products, streams, Hot tensors, GEMM and solver examples: [docs/en/GUIDE.md §2](docs/en/GUIDE.md#2-user-guide-rust)
- Using the library from C: [docs/en/C_API.md](docs/en/C_API.md)

---

## 3. Installation and build

### 3.1 Requirements

| Item | Value |
|---|---|
| Rust | **1.88 or later** (`rust-version = "1.88"`). Uses `<[T]>::as_chunks` (1.88), `f64::next_up` (1.86) and `is_multiple_of` (1.87). |
| External crates | None |
| Platforms | Builds everywhere. The FPU environment check works on x86_64 (MXCSR) and aarch64 (FPCR); every other architecture always counts as "check failed" and uses the exact paths. The AVX2 GEMM kernel is detected at run time on x86_64 with `std`. |

### 3.2 Workspace layout

```text
R_Psi/             ← repository root = core crate `rpsi10` (rlib, no_std capable)
└── capi/          ← C ABI crate `rpsi10-capi` (cdylib + staticlib + rlib)
```

The root `Cargo.toml` doubles as the workspace manifest (`members = [".", "capi"]`). Because `default-members = ["."]`, running `cargo build` at the root builds only the core crate.

### 3.3 Common commands

```sh
cargo build --release
cargo test --workspace --release
```

| Purpose | Command |
|---|---|
| Build the core | `cargo build --release` |
| All tests (core + C ABI) | `cargo test --workspace --release` (about 30 s) |
| Debug tests | `cargo test --workspace` (about 2 min) |
| no_std build | `cargo build --no-default-features --lib` |
| no_std tests | `cargo test --no-default-features --lib` |
| Build the C library | `cargo build --release -p rpsi10-capi` |
| Benchmarks | `cargo bench --bench core` |
| Lint | `cargo clippy --workspace --all-targets`, `cargo clippy --no-default-features --lib` |
| API documentation | `cargo doc --workspace --no-deps --open` |

### 3.4 Feature flags

| Flag | Default | Description |
|---|---|---|
| `std` | on | Hardware FMA (`f64::mul_add`), run-time CPU feature detection, the AVX2 GEMM kernel, tests that use threads. Turning it off gives `no_std + alloc`, and every FMA-dependent fast path falls back to the exact integer layers (always sound, slower). |

For `no_std`, set `default-features = false`. The behavioral differences are described in [docs/en/GUIDE.md §4](docs/en/GUIDE.md#4-no_std-environment).

### 3.5 Build profile

- `[profile.release]` uses `opt-level = 3`, `lto = false` and **`panic = "unwind"`**. The `catch_unwind` firewall of the C ABI needs unwinding, so do not change it to `"abort"`.
- No fast-math style option is enabled anywhere.

---

## 4. Key concepts

The full explanation is in [docs/en/GUIDE.md §1](docs/en/GUIDE.md#1-core-concepts).

- **Cold record (32 bytes):**
  - The center is `c = (−1)^sign · n · 2^a 3^b 5^d` (`n < 2^113`, `|a|, |b|, |d| ≤ 4096`).
  - The radius is `r = h · 2^(t − 31)`.
  - Decimal fractions and values such as `1/3` are represented exactly with radius 0. `1/7` becomes a ball with a 113-bit center and a small radius.
  - `|x| ≥ 2^30002` becomes `Entire`; values smaller than `2^-20099` become a ball centered at 0.
- **Result = status + value + diagnostics:** every call returns `RPsiOutcome { status, value, diag }`.
  - There are 7 statuses: `Ok`, `DomainError`, `PartialDomain`, `InvalidInput`, `Unsupported`, `ResourceLimit`, `Inconclusive`.
  - `diag` holds the cause of the radius (`Provenance`), whether 53-bit precision was met, and flags.
- **Special values:** `Empty` (the empty set) and `Entire` (the whole real line). They are decided in this order: format check → `Empty` propagation → domain check → `Entire` propagation (`Entire · 0 = 0`).
- **Observation and three-valued logic:**
  - `collapse(x, mode)` leaves the original unchanged and returns one of `Unique(v)`, `Ambiguous { lo, hi }`, `Empty`, `Entire`.
  - Comparisons and containment tests return a `TriBool` (`True`, `False`, `Unknown`, `EmptyInput`).
- **Deterministic `pack`:** chooses the best Cold ball enclosing an exact interval `[L, U]`, using integer arithmetic only. Every Cold operation is "compute the exact interval → `pack`".
- **Hot layer:** the in-memory format for bulk operations. A value is `B((h + lo)·φ, r)`, where `φ = 3^b0 5^d0` is one of 65 representative phases (F₆₅). The radius `r` is always in absolute units.
- **FPU environment guard:** the hardware fast paths run only under RNE with FTZ = DAZ = 0. Otherwise the result is recomputed on the exact integer path.

---

## 5. Architecture

```text
                      ┌──────────────────────────────────────────────┐
  user / C ABI ─────▶ │ ops (Cold operations) · solver · ComplexBall │
                      └───────┬───────────────────────┬──────────────┘
                              │ exact interval [L, U] │ bulk data
                              ▼                       ▼
            ┌──────────────────────────┐   ┌───────────────────────────────┐
  Cold      │ pack (deterministic ball)│   │ Hot: HotTensor / HotScalar    │
            │ cold (32B record, frame) │   │      phase (F₆₅ phase, fold)  │
            └──────────────────────────┘   └──────────────┬────────────────┘
                                                          ▼
            ┌──────────────────────────────────────────────────────────────┐
  Layer 2   │ stream: ReplayableStream / OneShotStream (observe, replay)   │
  Layer 1   │ acc: ExactIntAcc (90 limbs × 48-bit exact integer acc.)      │
  Layer 0.5 │ u9: 32-term algebraic block reduction + 2-bit predictor      │
  Layer 0   │ fpu_guard (guarded FMA EFT) · gemm (a-posteriori GEMM)       │
            └──────────────────────────────────────────────────────────────┘
```

| Layer | Module | Role |
|---|---|---|
| 0 | `fpu_guard`, `gemm` | FMA EFT behind the FPU environment and exponent guards; a-posteriori certified mixed-precision GEMM (FP64 centers + FP32 radii) |
| 0.5 | `u9` | Reduces a 32-term block algebraically in one step (Theorem 5); a 2-bit predictor that learns from failures |
| 1 | `acc` | A redundant exact accumulator of 90 limbs × 48 bits, using the fact that every binary64 product is an integer multiple of `2^-2148` |
| 2 | `stream` | A replayable stream built on checkpoints (binary counter), and a one-shot stream |
| Cold | `cold`, `pack` | 32-byte wire record, RPS10 frame (CRC-32), deterministic `pack` |
| Hot | `hot`, `phase` | 64-element AoSoA tensor, elision bitmap, F₆₅ phases |
| Upper | `ops`, `ops::transc`, `solver` | Arithmetic, transcendental functions, complex numbers, Krawczyk linear systems, sparse SPD certification |
| Base | `bigint`, `status` | Dependency-free `BigInt`/`BigRat`, status and diagnostic types |

**What to use when**

| Situation | Recommended API | Guide |
|---|---|---|
| A few scalars, exactly | `ops::*` (Cold) | [§2.1–2.4](docs/en/GUIDE.md#21-creating-values) |
| Exact dot product of f64 vectors | `ops::dot_f64` | [§2.5](docs/en/GUIDE.md#25-certified-dot-product-dot_f64) |
| Custom exact accumulation | `ExactIntAcc` | [§2.6](docs/en/GUIDE.md#26-exact-accumulator-exactintacc) |
| Sum of a stream of unknown length | `stream::ReplayableStream` (source can be re-read) / `OneShotStream` (it cannot) | [§2.7](docs/en/GUIDE.md#27-streams-layer-2) |
| Bulk dot product of ball vectors (values with radii) | `HotTensor::dot` | [§2.8](docs/en/GUIDE.md#28-hot-tensors) |
| Matrix multiplication | `gemm::gemm_certified` | [§2.9](docs/en/GUIDE.md#29-gemm) |
| Verifying a linear-system solution, proving positive definiteness | `solver::krawczyk_solve`, `solver::certify_spd` | [§2.10](docs/en/GUIDE.md#210-solvers) |
| Complex numbers | `ComplexBall`, `DiskBall` | [§2.11](docs/en/GUIDE.md#211-complex-numbers) |
| Storage and transport | `ColdRecord::to_bytes`, `encode_frame` | [§3](docs/en/GUIDE.md#3-serialization-format) |
| Use from C/C++ | `rpsi10-capi` | [C_API.md](docs/en/C_API.md) |

---

## 6. Performance summary

Measured on an Intel Core Ultra 5 226V (AVX2/FMA), Windows 11, rustc 1.100.1 (`x86_64-pc-windows-msvc`). Each value is the median of 7 batches from `cargo bench --bench core`, with the process pinned to the performance cores. Results vary by machine.

| Operation | Certified path | Plain f64 (not certified) |
|---|---|---|
| Dot product N = 4096, well-conditioned data (`ops::dot_f64`, including the exact `pack`) | 9.2 ns/term | 0.48 ns/term |
| Dot product N = 4096, heavy cancellation (`ops::dot_f64`) | 11.0 ns/term | 0.46 ns/term |
| Dot product, data where U9 block centring applies (`u9::dot_into`) | 3.0 ns/term | — |
| GEMM 128×128·128×128 (`gemm_certified`, point inputs) | 0.65 ns/madd | 0.65 ns/madd |
| GEMM 256×256·256×256 (`gemm_certified`, point inputs) | 0.47 ns/madd | 0.63 ns/madd |
| `ops::add(0.1, 0.2)` / `ops::sin(1)` | 29 ns / 32 µs | — |
| `krawczyk_solve`, n = 32 | 0.23 ms | — |

- The f64 GEMM baseline is a plain scalar triple loop (not BLAS). The certified GEMM comes out faster because the certified path is vectorized with AVX2; it does not mean certification is free.
- No performance optimization changes any result **bit for bit**. Unit tests compare every fast path with the original path ([docs/en/GUIDE.md §6.2](docs/en/GUIDE.md#62-verification-methods)).

Per-layer dot products, GEMM by size, frame encoding, extreme inputs and performance tips are in [docs/en/GUIDE.md §5](docs/en/GUIDE.md#5-performance-details).

---

## 7. Tests

```sh
cargo test --workspace --release
cargo test --no-default-features --lib
```

| Suite | Count | Contents |
|---|---|---|
| `src/**` unit tests | 74 (no_std 71) | Per-module theorems and edge cases, bit-identity checks against the previous implementations, randomized cross-checks |
| [`tests/spec_tests.rs`](tests/spec_tests.rs) | 8 | Mandatory conformance tests T1–T8 of the specification |
| [`tests/review_regressions.rs`](tests/review_regressions.rs) | 9 | Code-review regression tests (including one that really turns on FTZ/DAZ) |
| `capi/src/lib.rs` | 5 | ABI layout, null pointers, size query, error paths, ABI version |

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) checks:
- stable and MSRV 1.88 × Linux, Windows, macOS (aarch64)
- i686, no_std, clippy, rustdoc, Miri (C ABI crate)

[CodeQL](.github/workflows/codeql.yml) statically analyzes the Rust code and the GitHub Actions workflows.

T1–T8 and the independent cross-checks are described in [docs/en/GUIDE.md §6](docs/en/GUIDE.md#6-verification-and-tests).

---

## 8. Limitations and caveats

- **Scope of determinism:** bit-for-bit identity is guaranteed for the Cold profile (`ops`, `pack`, wire format) and for exact accumulation results. The centers of GEMM Layer 0 may differ bit-wise between machines, because the summation order depends on whether SIMD is used. **Enclosure is always guaranteed.**
- **Range:** `|x| ≥ 2^30002` becomes `Entire`. Values smaller than `2^-20099` become a ball centered at 0. For example, `exp(-14000) ≈ 2^-20198` comes out as `[-r, r]`, and the information that it is positive is lost.
- **`Inconclusive` does not mean "false".** It means the statement could not be proven with the given method and precision.
- **Meaning of SPD certification:** it proves `λ_min > α`. Positive definiteness follows only when `alpha ≥ 0` ([Guide §2.10](docs/en/GUIDE.md#sparse-spd-certification)).
- **FPU environment:** if the process runs with FTZ/DAZ or a rounding mode other than RNE, results are still sound. The fast paths are switched off, though, so it gets slower, and the solvers return `Unsupported`.
- **f64 inputs are taken as exact values.** `from_f64(0.1)` is `0.1000000000000000055511151231257827…`, not 1/10. If you mean a decimal value, use `decimal("0.1")`.
- **Hot radius storage:** radii stored in the FP32 lanes are rounded up. A radius read with `get(i)` can be slightly larger than the one passed to `set` (never smaller).
- **Panics:** the public API does not panic on invalid input. Out-of-range slice indexing by the caller (for example `HotTensor::stream_a()[i]`) can still panic, following Rust's usual rules.
- **Not constant-time:** running time depends on the input values. The library is not designed for cryptography.
- **Platforms verified:** local development and benchmarking were done on a single x86_64 Windows machine. The MSRV 1.88 build (Linux, Windows, macOS), i686 (32-bit, where every fast path is off) and aarch64 (Apple Silicon, FPCR check) pass their tests in [CI](.github/workflows/ci.yml). Miri runs only on the tests of the C ABI crate (`rpsi10-capi`). Other architectures (RISC-V, big-endian, …) have not been tested yet.
- **Fuzzing:** there are no `cargo fuzz` targets yet (`decode_frame`, `from_bytes`, `from_decimal_str` and the C entry points are the first candidates).

---

## 9. Related documents

| Document | Contents |
|---|---|
| [docs/en/GUIDE.md](docs/en/GUIDE.md) | User guide: core concepts, Rust API examples, serialization format, `no_std`, performance details, verification |
| [docs/en/C_API.md](docs/en/C_API.md) | C ABI reference |
| [docs/en/spec/r_psi_v10_0_standalone_specification.md](docs/en/spec/r_psi_v10_0_standalone_specification.md) | R_Psi v10.0 standalone specification: the mathematical definitions and theorems of the system (translated from the Korean original) |
| [docs/en/spec/r_psi_v10_0_rust.md](docs/en/spec/r_psi_v10_0_rust.md) | R_Psi v10.0 Rust specification: crate structure, types, conformance tests T1–T8 (translated from the Korean original) |
| [docs/en/SPEC_ERRATA.md](docs/en/SPEC_ERRATA.md) | Errata E1–E13 for the two specifications: corrections confirmed by the implementation and tests, with the supporting tests |
| [docs/en/CODE_REVIEW.md](docs/en/CODE_REVIEW.md) | Code review (H1–H3, M1–M6, L1–L16) and the §9 status of fixes |
| [SECURITY.md](SECURITY.md) | Security policy: supported versions, private vulnerability reporting, scope |
| `cargo doc --open` | Per-module and per-function API documentation, with proof sketches of each theorem |

The two specifications were written in Korean: `docs/ko/spec/` keeps the v10.0 originals unchanged, and `docs/en/spec/` holds their English translations with the same section numbering. The implementation follows the originals with errata E1–E13 of [SPEC_ERRATA.md](docs/en/SPEC_ERRATA.md) applied; where they differ, the errata take precedence. Theorem numbers (Theorem 1, 3, 5, 6) and section numbers (§) in the code refer to these two specifications.

---

## 10. Repository layout

```text
R_Psi/
├── Cargo.toml              workspace + core crate manifest
├── Cargo.lock              lock file (only the two workspace crates)
├── README.md               this document
├── SECURITY.md             security policy (vulnerability reporting)
├── LICENSE-MIT             MIT license text
├── LICENSE-APACHE          Apache License 2.0 text
├── .github/workflows/
│   ├── ci.yml              CI matrix (tests, i686, lint, Miri)
│   └── codeql.yml          CodeQL static analysis
├── .gitignore              excludes build output (target/), profiling output, local settings
├── docs/
│   ├── en/                 English documents (default)
│   │   ├── GUIDE.md        user guide
│   │   ├── C_API.md        C ABI reference
│   │   ├── SPEC_ERRATA.md  specification errata E1–E13
│   │   ├── CODE_REVIEW.md  code review and status of fixes
│   │   └── spec/           English translations of the R_Psi v10.0 specifications (standalone, Rust), authorship and license notes
│   └── ko/                 Korean documents: the same files, plus README.md and SECURITY.md
│       └── spec/           original R_Psi v10.0 specifications (Korean, unmodified)
├── src/
│   ├── lib.rs              crate docs, global invariants, re-exports
│   ├── status.rs           RPsiStatus, Provenance, DiagInfo, RPsiOutcome, Collapse, …
│   ├── bigint.rs           BigInt / BigRat, decimal parser, directed-rounding conversions
│   ├── cold.rs             ColdRecord (32 B), canonicality checks, RPS10 frame, CRC-32
│   ├── pack.rs             deterministic pack
│   ├── ops.rs              Cold operations, observation, predicates, dot_f64, ComplexBall, DiskBall
│   ├── ops/transc.rs       fixed-point transcendental kernels and the π table
│   ├── fpu_guard.rs        FPU environment check, TwoProd/TwoSum, upward-rounding helpers
│   ├── acc.rs              Layer 1 ExactIntAcc
│   ├── u9.rs               Layer 0.5 U9 block reduction + predictor
│   ├── stream.rs           Layer 2 ReplayableStream / OneShotStream
│   ├── gemm.rs             Layer 0 certified GEMM (including AVX2 kernels)
│   ├── phase.rs            F₆₅ phase table, Diophantine folding
│   ├── hot.rs              HotScalar, HotLazy, HotTensor, views, async borrows
│   └── solver.rs           Krawczyk, sparse SPD certification, OpTicks
├── tests/
│   ├── spec_tests.rs       specification T1–T8
│   └── review_regressions.rs   review regression tests
├── benches/
│   └── core.rs             dependency-free benchmark harness
└── capi/
    ├── Cargo.toml          rpsi10-capi (cdylib + staticlib + rlib)
    ├── include/rpsi10.h    C99 header
    └── src/lib.rs          unsafe extern "C" entry points, catch_unwind firewall
```

---

## 11. Authors and license

### Authors

- **Copyright holder:** limjs245
- **Design of the R_Psi v10.0 system:** limjs245, Google Gemini
- **Rust implementation:** written by Claude (Anthropic) at the request and under the review of limjs245.

Google Gemini and Claude took part as AI tools and are not copyright holders.

### License

The whole repository (code, documentation, the original specifications in [`docs/ko/spec/`](docs/ko/spec/) and their translations in [`docs/en/spec/`](docs/en/spec/)) is licensed under either of the following, at your option (`MIT OR Apache-2.0`):

- MIT License: [LICENSE-MIT](LICENSE-MIT)
- Apache License 2.0: [LICENSE-APACHE](LICENSE-APACHE)

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
