# $\mathbb{R}_\Psi$ v10.0 Complete Specification for Writing the Rust Code

**English** | [한국어](../../ko/spec/r_psi_v10_0_rust.md)

> This document is an English translation of the Korean original, [docs/ko/spec/r_psi_v10_0_rust.md](../../ko/spec/r_psi_v10_0_rust.md), which is kept unchanged. The section numbering is the same, and code comments are translated. Where the translation and the original differ, the Korean original prevails.

> **Target crate:** `rpsi10` (Rust Edition 2021+, compatible with `no_std` + `alloc`, zero mandatory external dependencies)
> **Purpose:** to specify every type, invariant, algorithm and test vector so that a Rust developer or a coding AI can write and verify the reference implementation and the fast SIMD/FFI engine of $\mathbb{R}_\Psi$ v10.0 100% deterministically from this specification alone, without outside literature or further questions.

---

## 1. Crate structure and build contract

### 1.1 Recommended module tree

```text
rpsi10/
├── Cargo.toml
└── src/
    ├── lib.rs          # re-exports of the public API and declaration of the global invariants
    ├── status.rs       # 6-state machine, three-valued logic (TriBool), diagnostics (DiagInfo), Provenance
    ├── bigint.rs       # lightweight BigInt / BigRat for internal exact arithmetic (no external crates)
    ├── phase.rs        # canonical representative table (const) of the 65 phases of F_65 and Diophantine folding
    ├── cold.rs         # ColdRecord (32B), RPS10 frame (at most 4096B), CRC-32/ISO-HDLC
    ├── pack.rs         # deterministic pack(L, U) (pure integer search over three candidate families)
    ├── hot.rs          # 64-element AoSoA HotTensor, elision bitmap, ExactPointView/CandidateView
    ├── fpu_guard.rs    # hardware RNE/FTZ/DAZ check and TwoProd exponent guard
    ├── acc.rs          # Layer 1: 90-limb radix-2^48 redundant exact integer accumulator (ExactIntAcc)
    ├── u9.rs           # Layer 0.5: 32-term algebraic block reducer + 2-bit predictor
    ├── gemm.rs         # Layer 0: controlled FMA GEMM + dynamic FP32 radii + tile early exit
    ├── ops.rs          # arithmetic, sqrt, transcendental functions, ComplexBall, collapse()
    ├── stream.rs       # ReplayableStream (binary checkpoints) vs OneShotStream
    └── ffi.rs          # C99-compatible flat FFI ABI (no panics)
```

### 1.2 Compiler and build prohibitions

* **Forbidden flags:** apart from `-C target-feature`, any option that enables floating-point reassociation or `fast-math` is forbidden.
* **Preventing FMA contraction:** so that the compiler neither fuses `a * b - p` into a single FMA nor, conversely, splits `f64::mul_add`, EFT operations must use only `core::hint::black_box` or an explicit `f64::mul_add` (after verifying a hardware FMA target).
* **No-panic contract:** every function of the public API and of `ffi.rs` must never `panic!` on invalid input, overflow or exceeded memory limits, and must return an `RPsiStatus` error code instead.

---

## 2. Core types and state machine (`status.rs`)

```rust
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RPsiStatus {
    Ok = 0,
    DomainError = 1,    // undefined for every combination of inputs (e.g. denominator == the point 0)
    PartialDomain = 2,  // a mix of defined and undefined (e.g. the denominator ball straddles 0)
    InvalidInput = 3,   // violation of format, dimensions, non-canonical bytes, NaN/Inf input
    Unsupported = 4,    // feature not supported in the current profile
    ResourceLimit = 5,  // memory, integer bits or OpTicks budget exceeded
    Inconclusive = 6,   // a higher-level verifier's certification condition was not met (not "false")
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueKind {
    Finite = 0,
    Empty = 1,
    Entire = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provenance {
    Exact = 0,
    InputDominated = 1,
    RoundingDominated = 2,
    CancellationDominated = 3,
    FoldedPhase = 4,
    RangeWidened = 5,
    BudgetExhausted = 6,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundingMode {
    Rne = 0, // to nearest, ties to even
    Ru = 1,  // toward +Inf
    Rd = 2,  // toward -Inf
    Rz = 3,  // toward 0
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriBool {
    False = 0,
    True = 1,
    Unknown = 2,
    EmptyInput = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiagInfo {
    pub provenance: Provenance,
    pub precision_met: bool,
    pub flags: u8, // bit0: Inexact, bit1: Overflow, bit2: Underflow, bit3: Invalid, bit4: DivByZero
}

pub struct RPsiOutcome<T> {
    pub status: RPsiStatus,
    pub value: Option<T>, // Some only when status == Ok
    pub diag: DiagInfo,
}
```

### 2.1 Invariants of the precision predicates

* **Absolute criterion (`tau: &BigRat`):** $r \le \tau$ for a finite ball $B(c, r)$.
* **Relative criterion (`s: u32`):** always `true` if $r = 0$ (including an exact 0). If $r > 0$, `true` only when $|c| > r$ and $2^s \cdot r \le |c| - r$.
* `Entire` is `false` for every finite precision target; the predicate does not apply to `Empty` (`precision_met = false`).

---

## 3. Cold / wire standard format (`cold.rs`)

### 3.1 32-byte fixed record (`ColdRecord`)

Serialize and deserialize directly as a `[u8; 32]` byte array, without relying on C struct padding. Every multi-byte integer is **little-endian**, and signed integers are two's complement.

| Byte offset | Rust type | Field | Validity invariant (`InvalidInput` if violated) |
| :--- | :--- | :--- | :--- |
| `0` | `u8` | `kind` | Reject anything other than `0` (Finite), `1` (Empty), `2` (Entire) |
| `1` | `u8` | `sign` | For `Finite`, `0` (non-negative) or `1` (negative). For `Empty`/`Entire`, bytes `1..32` are all `0` |
| `2..4` | `i16` | `a` | `-4096..=4096` (`0` for a zero center) |
| `4..6` | `i16` | `b` | `-4096..=4096` (`0` for a zero center) |
| `6..8` | `i16` | `d` | `-4096..=4096` (`0` for a zero center) |
| `8..24` | `u128` | `n_abs` | Top 15 bits `0` (`n_abs < (1u128 << 113)`). If `n_abs == 0`, `sign=a=b=d=0`. If `n_abs > 0`, `n_abs % 2 != 0 && n_abs % 3 != 0 && n_abs % 5 != 0` |
| `24..26` | `i16` | `t` | The zero-radius marker `(-32768, 0)`, or `-30000..=30000` |
| `26..30` | `u32` | `h` | `0` for a zero radius, `h >= (1u32 << 31)` for a positive radius |
| `30..32` | `[u8; 2]` | `reserved` | Must be `[0, 0]` |

### 3.2 Frame of at most 4096 bytes (`RPS10`)

* **Header (32 bytes):**
  * `0..4`: `b"RPSX"` (ASCII magic)
  * `4`: `10u8` (major version)
  * `5`: `mode: u8` (`0 = RawBall` mandatory, `1 = SubAnchorGray` optional, `3 = SymTile` optional)
  * `6..8`: `count: u16` (`0..=127`)
  * `8..12`: `payload_len: u32` (must be `count as u32 * 32` for `Mode 0`)
  * `12..16`: `crc32: u32` (CRC-32/ISO-HDLC: reflected polynomial `0xEDB8_8320`, initial value `0xFFFF_FFFF`, final XOR `0xFFFF_FFFF`, input = `header[0..12]` followed by `payload`)
  * `16..32`: `[0u8; 16]` (reserved area, rejected if non-zero)
* **Atomic decoding:** return the `Vec<ColdRecord>` only after the header, the total length (trailing bytes rejected), the CRC-32 and the canonicality of every record have all passed.

---

## 4. The 65-phase representative table and folding (`phase.rs`)

```rust
#[derive(Clone, Copy, Debug)]
pub struct PhaseEntry {
    pub b0: i8,        // -4..=4
    pub d0: i8,        // -4..=4
    pub int_mul: u32,  // the exact integer 3^(b0+4) * 5^(d0+4) <= 854_296_875
}
```

* **Rule for building the representative table:** iterate over `b in -4..=4`, `d in -4..=4` (81 pairs) and compute `idx = (8 * b + d).rem_euclid(65) as usize`. If several pairs map to the same `idx`, fix as the unique representative `(b0, d0)` the pair for which `(b*b + d*d, b, d)` is lexicographically smallest.
* **Folding function (`fold_phase`):**
  For any `(b, d): (i32, i32)`, find the representative `(b0, d0)`, and for $db = b - b_0,\; dd = d - d_0$,
  $$k_1 = \frac{8 \cdot db + dd}{65}, \qquad k_2 = \frac{-db + 8 \cdot dd}{65}$$
  are always exact integers. The exponent shift is $\Delta a = 15 k_1 + 17 k_2$, and the correction factor is $(32805/32768)^{k_1} (390625/393216)^{k_2}$. The Hot layer calls the fold immediately when `b.abs() > 64 || d.abs() > 64`, absorbing the rounding error into the radius $R$.

---

## 5. The deterministic `pack(L, U)` algorithm (`pack.rs`)

`pack(l: &BigRat, u: &BigRat) -> RPsiOutcome<ColdRecord>` is implemented with pure integer arithmetic, without floating-point `libm`.

1. **Exact midpoint check:** reduce `m = (l + u) / 2` to lowest terms, then extract every factor 2, 3 and 5 from the numerator and denominator to get `(sign, n_abs, a, b, d)`. If the denominator is `1`, `n_abs < (1 << 113)` and `a, b, d in -4096..=4096`, fix `c = m` and go to step 3.
2. **Generating the three candidate families:**
   * Put `BigRat::ZERO` into the candidate list.
   * `clamp4096(z) = z.clamp(-4096, 4096)`.
   * **Family A:** `(0, 0)`.
   * **Family B:** `(clamp4096(v3(m)), clamp4096(v5(m)))`.
   * **Family C (magnitude correction — pure integer):** if `e_mag = floor_log2_abs(&m)` is outside `-4096..=4096`:
     * Constants: `const L5: i64 = 2_321_928_095; const L3: i64 = 1_584_962_501; const SL: i64 = 1_000_000_000;`
     * `delta = (e_mag - clamp4096(e_mag)) as i64;`
     * `d_star = clamp4096(div_round_i64(delta * SL, L5));`
     * `b_star = clamp4096(div_round_i64(delta * SL - d_star as i64 * L5, L3));`
     * If `|e_mag| > 16003`, also add the extreme phase `(4096, 4096)` or `(-4096, -4096)` to the candidates.
   * For each candidate phase `(b, d)`, compute $S = 3^b 5^d$, $a = \text{clamp4096}(\lfloor \log_2(|m|/S) \rfloor - 112)$, $g = 2^a S$; clamp the nearest even integer `k` to $|m|/g$ into `[0, 2^113 - 1]`; then for `j in (k.saturating_sub(6))..=(k.saturating_add(6))` ($j \ge 1$), normalize `sign(m) * j * g` and collect only the valid candidates.
   * Choose the `c` that is the lexicographic minimum of `(|m - c|, |c|, c)`.
3. **Rounding the radius up:** `z = max(c - l, u - c)`.
   * `z == 0` $\implies$ `t = -32768, h = 0`.
   * `0 < z < 2^-30000` $\implies$ `t = -30000, h = 1u32 << 31`.
   * Otherwise: `t = floor_log2_pos(&z)`, `h = ceil(z * 2^(31 - t))`. If `h == (1u64 << 32)`, then `t += 1; h = 1 << 31`.
   * If `t > 30000`, return `ValueKind::Entire` and `Provenance::RangeWidened`.

---

## 6. Hot / compute in-memory structure (`hot.rs`)

```rust
#[repr(C, align(64))]
pub struct HotMetaBlock64 {
    pub r_f32: [f32; 64],     // 256B: radii with the block exponent bias applied (never truncate to 0!)
    pub phase_idx: [u8; 64],  // 64B: 0..64 (F_65), 65..127 special states
    pub prov_flags: [u8; 64], // 64B: upper 4b Provenance, lower 4b flags
    pub block_r_exp: i16,     // common radius exponent bias of the block
    pub has_sideband: u8,     // 1 if a tiny/huge radius exceeds the range of r_f32
    pub _pad: [u8; 5],
}

pub struct HotTensor {
    pub len: usize,
    pub stream_a: Vec<f64>,                   // always contiguous (8B/element)
    pub pure_f64_bitmap: Vec<u64>,            // 1 bit = the whole 64-element block is pure f64 points
    pub stream_b: Vec<Option<HotMetaBlock64>>,// None for pure blocks (0B of memory)
    pub sideband_r: Vec<(usize, i16, u32)>,   // tiny/huge radii that r_f32 cannot represent
    pub stream_c: Vec<Vec<(u8, f64)>>,        // per-block sorted sparse low-order residuals l (s > 53)
    pub epoch: core::sync::atomic::AtomicU64, // generation number for view safety
}
```

* **Invariant of rounding radii up:** when writing a positive radius $r > 0$ into `HotMetaBlock64`, if it is smaller than the smallest positive `f32` relative to `block_r_exp`, it is **never lowered to `0.0f32`**; round it up to the smallest positive value or record it in `sideband_r`.
* **`ExactPointView<'a>`:** lend `&'a [f64]` zero-copy only when `pure_f64_bitmap` is `1` over the whole range, every element of `stream_a` is finite, and there is no `-0.0`.
* **`CandidateView<'a>`:** a `&'a [f64]` loan for computing center candidates. With asynchronous devices such as GPUs, the `epoch` lock is held until the `FenceToken` completes, and a returned candidate `H` must pass the `H.is_finite()` check and then the verifier.

---

## 7. Implementation rules for the four-layer execution pipeline

### 7.1 Layer 0: FPU guard (`fpu_guard.rs`) and a-posteriori certified GEMM (`gemm.rs`)

* **FPU environment check (`check_fpu_env() -> bool`):**
  * x86_64: check in `_mm_getcsr()` that the rounding-mode bits are `00` (RNE) and that FTZ (bit 15) and DAZ (bit 6) are both `0`.
  * AArch64: check in the `FPCR` register that RMode (bits 23:22) == `00` and FZ (bit 24) == `0`.
* **`TwoProd` exponent guard (`two_prod_guarded(a: f64, b: f64) -> Option<(f64, f64)>`):**
  * For `ea = exp(a)`, `eb = exp(b)`, return `p = a * b; e = a.mul_add(b, -p); Some((p, e))` only when `ea >= -1022 && eb >= -1022` (both inputs normal) and `-969 <= ea + eb && ea + eb <= 970`. Otherwise return `None`, routing to Layer 1.
* **Certified GEMM (`gemm.rs`):**
  * Under the condition `N * 2^-53 < 1.0`, compute the Higham bound $g = \frac{N u_{64}}{1 - N u_{64}}$ (computed once with upward rounding).
  * Normalize the radius term $(S + g|A|)(|B| + T) + |A|T + 2N \cdot 2^{-1074}$ by the row and column maximum exponents, accumulate it with FP32 FMA, and multiply by the dynamic upward factor $\mu(N) = \frac{1}{1 - (N + 4)u_{32}}$ ($N < 2^{22}$).
  * **Per-tile early exit:** if a tile's input-radius lower bound already exceeds the caller's target width, skip the exact center fallback and return the valid wide ball immediately.

### 7.2 Layer 0.5: U9 32-term algebraic block reducer (`u9.rs`)

```rust
pub struct U9Predictor {
    pub state: u8, // 2-bit saturating counter (0..=3) -> check period adjusted dynamically to 16, 4, 1
    pub skip_left: u8,
}
```

1. **Entry condition:** attempt only when the remaining length is $\ge 32$ and all 32 terms have the same phase and are finite normal numbers (`E >= 1`).
2. **Adjacent-number and common-factor cancellation:** when two terms have opposite signs, one factor is bit-identical and the other two factors are adjacent, compute exactly with the integer significand difference `(m2 << (q2 - q1)) - m1` instead of an exponent formula, blocking the negative-boundary (`nextUp(-1)`) error.
3. **$\Delta e \le 1$ aligned significand centering:**
   * If the exponent difference within the block is at most 1, shift the significand of the larger exponent left by 1 bit (within `54 bits`).
   * Take the positive significands of the first term as `A, B`; if `u_i = x_i - A` and `v_i = y_i - B` all satisfy `|u_i| < (1 << 24) && |v_i| < (1 << 24)`:
     * Accumulate `sum_y: i64`, `sum_u: i64`, `sum_uv: i64` safely in `i64`.
     * **Mandatory promotion:** `let n: i128 = (A as i128) * (sum_y as i128) + (B as i128) * (sum_u as i128) + (sum_uv as i128);`
   * Inject the final `(n, common_exp)` into Layer 1 (`ExactIntAcc`) just once.

### 7.3 Layer 1: 90-limb redundant exact integer accumulator (`acc.rs`)

```rust
pub const NUM_LIMBS: usize = 90; // 90 * 48 = 4320 bits >= 4291 bits (mixed F_65, K < 2^64)
pub const LIMB_BITS: u32 = 48;
pub const LIMB_MASK: i64 = (1i64 << 48) - 1;

#[repr(C, align(64))]
pub struct ExactIntAcc {
    pub limbs: [i64; NUM_LIMBS], // 48 bits of payload + a 16-bit sign/carry guard each (720B)
    pub active_lo: u64,          // active bitmap of limbs 0..64
    pub active_hi: u64,          // active bitmap of limbs 64..90
    pub pending_ops: u32,        // flush() on reaching 16,384
    pub radius_upper: f64,       // upward accumulation channel for non-zero input radii
}
```

* **Injection (`add_u128_at_bit`):** split a 106-bit (or, with phase promotion, 136-bit) integer product at position `bit_pos = qx + qy + 2148` into `limb_idx = bit_pos / 48`, `shift = bit_pos % 48`, add it to at most 4 adjacent limbs, and set the `active_lo`/`active_hi` bits.
* **Deferred carry normalization (`flush`):** only when `pending_ops >= 16_384`, walk the 90 limbs once, normalizing with `carry = v >> 48; limbs[i] = v & LIMB_MASK`, and reset `pending_ops = 0`.
* **Parallel merge (`merge`):** if `self.pending_ops + other.pending_ops >= 16_384`, `flush()` both sides before merging, then add limb by limb, guaranteeing associativity and bit identity.
* **Non-destructive observation (`collapse(&self, mode: RoundingMode)`):** without modifying `self`, normalize the final sign and magnitude in a local copy, then round both endpoints with `mode` and decide `Unique` / `Ambiguous`.

---

## 8. C99 FFI ABI rules (`ffi.rs`)

For interoperation with other languages (C/C++/Python), panics and language-specific exceptions are forbidden, and flat C99 signatures are provided.

```rust
#[repr(C)]
pub struct RPsi10Val {
    pub bytes: [u8; 32], // 100% identical to the ColdRecord wire format
}

#[repr(C)]
pub struct RPsi10Diag {
    pub provenance: u8,
    pub precision_met: u8,
    pub flags: u8,
    pub _pad: u8,
}

#[no_mangle]
pub extern "C" fn rpsi10_add(
    a: *const RPsi10Val,
    b: *const RPsi10Val,
    out: *mut RPsi10Val,
    diag: *mut RPsi10Diag,
) -> u8; // RPsiStatus as u8

#[no_mangle]
pub extern "C" fn rpsi10_dot_f64(
    a: *const f64,
    b: *const f64,
    len: usize,
    out: *mut RPsi10Val,
    diag: *mut RPsi10Diag,
) -> u8;
```

---

## 9. Mandatory verification test suite (`tests/`)

After the implementation is complete, it must **pass all** of the following 8 regression tests to be recognized as conforming to v10.0.

| Test ID | Target and input | Mandatory pass condition |
| :--- | :--- | :--- |
| **T1 (FMA counterexample)** | $a = b = (1 + 2^{-52})2^{-511}$ | `two_prod_guarded(a, b)` returns `None`, and Layer 1 restores the exact $2^{-1022} + 2^{-1073} + 2^{-1126}$ |
| **T2 (`pack` extremes)** | $m_1 = 3^{3000} + 1$, $m_2 = 1 / (5^{2000} + 1)$ | Family C kicks in and packs within a relative error $\le 2^{-112}$ (zero recurrence of the 100%-error bug) |
| **T3 (decimal cancellation)** | `decimal("1e16") + decimal("0.1") + decimal("0.2") - decimal("1e16")` | Returns exactly $n=3, a=-1, b=0, d=-1, r=0$ (`3/10`) |
| **T4 (enclosure of `1/7`)** | `ratio(1, 7)` | $c - r \le 1/7 \le c + r$ and $r > 0$ |
| **T5 (wire CRC)** | A one-element frame of decimal `0.1` | The 32B record matches in hex, CRC-32 verification passes, and 100% of 64 random 1-bit corruptions and of non-zero reserved bits are rejected |
| **T6 (U9 negative boundary)** | The cancelling pair `a1 = -1.0`, `a2 = next_up(-1.0)` | Cancels to exactly $2^{-53} \cdot b$ (no 2×-spacing error) |
| **T7 (90-limb limit)** | The 24 permutations of `(M, M), (M, -M), (eta, eta), (1, 1)` ($M=$ `f64::MAX`, $\eta = 2^{-1074}$) | Matches exactly $1 + 2^{-2148}$ for every permutation |
| **T8 (state machine)** | `1 / [0, 0]`, `1 / [-1, 1]`, `sqrt([-1, 1])`, `Entire * 0` | Returns `DomainError`, `PartialDomain`, `PartialDomain`, `Value(0, r=0)` respectively |
