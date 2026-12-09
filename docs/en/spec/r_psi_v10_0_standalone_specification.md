# $\mathbb{R}_\Psi$ v10.0 Complete Technical Specification

**English** | [한국어](../../ko/spec/r_psi_v10_0_standalone_specification.md)

> This document is an English translation of the Korean original, [docs/ko/spec/r_psi_v10_0_standalone_specification.md](../../ko/spec/r_psi_v10_0_standalone_specification.md), which is kept unchanged. The section numbering is the same. Where the translation and the original differ, the Korean original prevails.

> **Dual-Layer Symbiotic Certified Real Arithmetic**
>
> **Edition:** 10.0 final design · December 7, 2026  
> **Nature of the document:** a self-contained technical specification, written so that human engineers and AI systems can understand, review and implement it on their own without outside prior knowledge

---

## Contents
1. [Overview: what R_Psi v10.0 is and why it exists](#1-overview-what-r_psi-v100-is-and-why-it-exists)
2. [Hardware technology and physical grounds (from electrons to silicon)](#2-hardware-technology-and-physical-grounds-from-electrons-to-silicon)
3. [Mathematical definitions, theory and rigorous proofs](#3-mathematical-definitions-theory-and-rigorous-proofs)
4. [Dual-layer memory and wire architecture (Cold vs. Hot)](#4-dual-layer-memory-and-wire-architecture-cold-vs-hot)
5. [Four-layer execution pipeline and state machine](#5-four-layer-execution-pipeline-and-state-machine)
6. [Transcendental functions, complex numbers, higher-level solvers and the C99 FFI ABI](#6-transcendental-functions-complex-numbers-higher-level-solvers-and-the-c99-ffi-abi)
7. [The evolution from v1.0 to v10.0 and the record of the 30 defects fixed from v9.0 to v10.0](#7-the-evolution-from-v10-to-v100-and-the-record-of-the-30-defects-fixed-from-v90-to-v100)
8. [Limits and dead ends (reasons for stopping and fundamental walls)](#8-limits-and-dead-ends-reasons-for-stopping-and-fundamental-walls)

---

## 1. Overview: what R_Psi v10.0 is and why it exists

### 1.1 Five structural problems of the existing standard (IEEE 754)
Today every personal computer (PC) uses **IEEE 754 floating point** (`f32`, `f64`) for real arithmetic. It forcibly rounds real numbers to binary scientific notation ($\pm m \cdot 2^e$) after every operation, and it has the following fundamental defects.

1. **Destruction of real-world rationals:** decimals and thirds such as $0.1$, $0.2$, $0.3$ and $1/3$ become infinitely repeating fractions in binary, so they carry an error from the moment they are stored in memory.
2. **Catastrophic cancellation:** when computing $10^{16} + 0.1 + 0.2 - 10^{16}$, the low bits of $0.1$ and $0.2$ evaporate during exponent alignment, and `0.0` ($100\%$ error) is returned.
3. **Breakdown of associativity:** since every operation is rounded right away, $(a+b)+c \ne a+(b+c)$, and the result depends on the order of parallel execution.
4. **Invisibility of the error:** from the result alone, one cannot tell whether its error against the true value is $10^{-16}$ or $100\%$.
5. **Working against hardware energy:** on a modern PC, moving data across motherboard wiring and to and from DRAM is **about 1,000 times more expensive** in energy than computing in the arithmetic unit (FPU).

### 1.2 Core definition of R_Psi v10.0
$\mathbb{R}_\Psi$ v10.0 is built on the philosophy: **"Do not fight the hardware; absorb the existing FPU silicon as error-free components, while certifying mathematical enclosure for every result."**

> **Core definition:**  
> In $\mathbb{R}_\Psi$ v10.0, a finite real value is a closed ball $B(c, r) = \{x \in \mathbb{R} : |x - c| \le r\}$.  
> - **Center $c$:** a $\{2, 3, 5\}$-rational $c = n \cdot 2^a 3^b 5^d$ (Cold exchange layer), or a `binary64` center combined with one of the 65 phases of $\mathcal{F}_{65}$ (Hot compute layer).  
> - **Radius $r$:** a rigorous upper bound on the absolute error, in the same unit as the number itself ($r = 0$ means a point with zero error).  
> - **Contract:** when an operation is computed with every admissible true input value, the actual mathematical result is always contained in the output ball $B(c, r)$; otherwise, the reason why enclosure cannot be guaranteed is returned as a status code kept separate from the number.

---

## 2. Hardware technology and physical grounds (from electrons to silicon)

Analyzing the physical layers of a personal computer at the level of electrons makes the grounds for the dual-layer design of $\mathbb{R}_\Psi$ v10.0 clear.

### 2.1 Latency and energy per physical layer (approximate figures for one 64-bit operation)

| Physical layer | Electronic / electromagnetic mechanism | Typical latency | Energy | Dominant physical bottleneck |
| :--- | :--- | :---: | :---: | :--- |
| **DRAM (1T1C cell)** | Destructive read of a $10\text{–}30\text{ fF}$ capacitor, sense-amplifier amplification, periodic refresh | $50\text{–}100\text{ ns}$ | **$500\text{–}2{,}000\text{ pJ}$** | Long PCB trace capacitance ($C$), I/O drivers |
| **Motherboard copper traces** | Electromagnetic wave propagation from changing charge density (about $15\text{ cm/ns}$ on FR-4), $E = \frac{1}{2}CV^2$ per transition | $2\text{–}5\text{ ns}$ | $100\text{–}500\text{ pJ}$ | Parasitic capacitance $C_{\text{trace}}$, switching activity $\alpha$ |
| **L3 / L2 cache (6T SRAM)** | Bistable cross-coupled inverters, RC delay of long on-chip metal wires | $4\text{–}15\text{ ns}$ | $20\text{–}100\text{ pJ}$ | Charging and discharging long metal interconnects |
| **L1 data cache** | Tag comparison and access to a very short-range SRAM array | $\sim 1\text{ ns}$ | $5\text{–}10\text{ pJ}$ | Cache-line (64B) alignment, hardware prefetcher limits |
| **64-bit FPU (FMA)** | Exponent-alignment barrel shifter, 53-bit carry propagation, rounder | $1\text{–}2\text{ ns}$ | $2\text{–}10\text{ pJ}$ | Global carry propagation and repeated normalization |
| **Local integer/CSA operation** | 2–3 stages of switching of adjacent FinFET/GAAFET gates ($\text{aF–fF}$) | **$\sim 0.1\text{ ns}$** | **$\sim 0.02\text{ pJ}$** | No global communication |

### 2.2 Five architectural principles derived from the physical layers
1. **Separating Cold (exchange) and Hot (compute):** using 32-byte fixed records directly in RAM and caches inflates bandwidth 4× compared with `f64` (8B). The **Cold format (32B)** for disk and network exchange is therefore separated from the **Hot format (8B contiguous `f64` + separate metadata)** for in-memory computation.
2. **Metadata elision bitmap:** if an entire 64-element block consists of pure `f64` points ($r=0, \text{phase}=0$), the metadata stream is neither allocated in memory nor read from DRAM, achieving **0% memory overhead**.
3. **Turning the existing FPU silicon into error-free components:** instead of discarding the AVX2/AVX-512/NEON FMA units already built into the CPU, use them for fast center and radius computation in the regions that pass the environment guard (RNE, FTZ/DAZ disabled) and the exponent lower-bound guard.
4. **A 32-term algebraic dam in front of the global accumulator (U9 reduction):** instead of writing every term straight into the exact integer accumulator, cancel common factors, center significands and group locally in 32-term blocks, reducing the number of global writes by up to 32×.
5. **Redundant 48-bit limbs with deferred carries:** the exact integer accumulator is built from **48 bits of payload + a 16-bit carry guard** instead of dense 64-bit words, suppressing inter-word carry ripple to zero for up to 16,384 accumulations.

---

## 3. Mathematical definitions, theory and rigorous proofs

### 3.1 Numerical definition of the Cold reference profile
The reference representation of a finite ball $B(c, r)$ is as follows.

* **Center $c$:**
  $$c = n \cdot 2^a 3^b 5^d, \qquad 0 < |n| \le 2^{113}-1, \qquad \gcd(|n|, 30) = 1, \qquad a, b, d \in [-4096, 4096] \cap \mathbb{Z}$$
  The zero center is uniquely normalized as $n = a = b = d = 0$ with sign bit `0`. By the uniqueness of prime factorization, every representable $\{2,3,5\}$-rational has a unique canonical representation. $7/10$, with a 7 in the numerator, can be a point; $1/7$, with a 7 left in the denominator, becomes a ball enclosed by a center and a radius.
* **Radius $r$:**
  $$r = H \cdot 2^{t - 31}, \qquad 2^{31} \le H < 2^{32}, \qquad t \in [-30000, 30000] \cap \mathbb{Z}$$
  A zero radius is marked by $H = 0, t = -32768$, strictly distinguished from the tiniest positive radius ($2^{-30000}$).
* **Special sets:** **Empty** ($\varnothing$), which admits no value, and **Entire** ($\mathbb{R}$), which admits every finite real. (`±Inf` and `NaN` are not elements of real balls; they are classified as `InvalidInput` at the input boundary.)

### 3.2 Theorem 1: deterministic `pack(L, U)` enclosure theorem (113 bits guaranteed over the whole range)
Define a single function $\operatorname{pack}(L, U)$ that closes exact rational endpoints $L \le U$ into a storable ball $B(c, r)$.

1. **Exact-center check:** if the midpoint $m = (L + U)/2$ fits §3.1 exactly, take $c = m$.
2. **Pure integer search over three candidate families (when an exact representation is impossible):**
   Put `0` into the candidate set and generate center candidates for the following three phases $(b, d)$ ($D(z) = \min(4096, \max(-4096, z))$).
   * **Family A:** $(b, d) = (0, 0)$ (standard binary approximation)
   * **Family B:** $(b, d) = (D(v_3(m)), D(v_5(m)))$ (preserves the algebraic factors 3 and 5)
   * **Family C (magnitude-correcting phase — pure integer approximation):** when $e_{\text{mag}} = \lfloor \log_2 |m| \rfloor$ leaves $[-4096, 4096]$ (for example $m = 3^{3000}+1$ or $1/(5^{2000}+1)$), compute deterministically, to offset the excess exponent $\Delta = e_{\text{mag}} - D(e_{\text{mag}})$, using **fixed integer rational approximations** ($L_5 = 2{,}321{,}928{,}095,\; L_3 = 1{,}584{,}962{,}501,\; S_L = 10^9$) instead of floating-point `log2`.
     $$d^* = D\!\left(\operatorname{round}\!\left(\frac{\Delta \cdot S_L}{L_5}\right)\right), \qquad b^* = D\!\left(\operatorname{round}\!\left(\frac{\Delta \cdot S_L - d^* L_5}{L_3}\right)\right)$$
     *(If $|e_{\text{mag}}| > 16003$ exceeds the format's maximum magnitude, family C adds the extreme phases $(\pm 4096, \pm 4096)$.)*
   For each candidate phase, take the unit $g = 2^a 3^b 5^d$ ($a = D(\lfloor \log_2(|m|/(3^b 5^d)) \rfloor - 112)$), normalize the 6 steps on either side of the nearest even integer $k$ ($[k-6, k+6] \cap [1, 2^{113}-1]$), and choose the $c$ that is the lexicographic minimum of $(|m-c|, |c|, c)$.
3. **Rounding the radius up:** compute $z = \max(c - L, U - c)$ exactly. If $z = 0$, the radius is zero; if $0 < z < 2^{-30000}$, $r = 2^{-30000}$; otherwise round up with $t = \lfloor \log_2 z \rfloor$, $H = \lceil z \cdot 2^{31-t} \rceil$ (if $H = 2^{32}$, then $t \leftarrow t+1, H \leftarrow 2^{31}$). If $t > 30000$, return `Value(Entire)` with a `RangeWidened` diagnostic.

**Proof:** in every case $r \ge z = \max(c - L, U - c)$, so $c - r \le L \le U \le c + r$ holds unconditionally. Moreover, only integer arithmetic is used, without floating-point `libm`, so every CPU produces bit-identical results. $\blacksquare$

### 3.3 Theorem 2: the 65-phase fundamental domain ($\mathcal{F}_{65}$) and Diophantine folding
By Kronecker's approximation theorem, $\log_2 3$ and $\log_2 5$ are $\mathbb{Q}$-linearly independent, so $\{2^a 3^b 5^d\}$ is dense in $\mathbb{R}_{>0}$. The matrix formed by the two folding vectors $\mathbf{u}_1 = (8, 1)$, $\mathbf{u}_2 = (-1, 8)$ has determinant $\det \begin{pmatrix} 8 & -1 \\ 1 & 8 \end{pmatrix} = 65$.

* **Unique representative table:** for each of the 65 equivalence classes of $\phi(b, d) = (8b + d) \bmod 65$, fix as its representative the pair $(b_0, d_0)$ in $[-4, 4]^2$ that is the lexicographic minimum of $(b^2 + d^2, b, d)$.
* **Exhaustively verified figures:** the worst relative distance to the nearest point within the octave $[1, 2)$ is $\max \frac{q-p}{q+p} = \frac{1}{161}$ (gap $[160/81, 2]$), and the largest integer promotion constant is $\max I(b_0, d_0) = \max 3^{b_0+4}5^{d_0+4} = 854{,}296{,}875 < 2^{30} < 2^{53}$.
* **Exact folding identity:** when $(b, d) = (b_0, d_0) + k_1 \mathbf{u}_1 + k_2 \mathbf{u}_2$:
  $$3^b 5^d = 3^{b_0} 5^{d_0} \cdot 2^{15k_1 + 17k_2} \left(\frac{32{,}805}{32{,}768}\right)^{k_1} \left(\frac{390{,}625}{393{,}216}\right)^{k_2}$$
  As soon as a deferred exponent leaves $[-64, 64]$, the Hot compute layer folds it into $\mathcal{F}_{65}$ with this identity, preventing an explosion into 32,000-bit scalar additions.

### 3.4 Theorem 3: soundness guard for the FMA error-free transformation (EFT)
In IEEE 754 `binary64` RNE mode, for $p = \mathrm{RN}(ab),\; e = \mathrm{fma}(a, b, -p)$ to satisfy the exact identity $ab = p + e$, **not only the product $p$ but also the residual $e$ must not underflow.**
* **Counterexample:** if $a = b = (1 + 2^{-52})2^{-511}$, then $p = 2^{-1022} + 2^{-1073}$ is normal, but $ab - p = 2^{-1126} < 2^{-1074}$, so the hardware FMA returns $e = 0$ and soundness breaks.
* **v10.0 guard:** `TwoProd` is admitted only when **RNE is active, FTZ/DAZ are disabled, both inputs are normal ($\exp(a), \exp(b) \ge -1022$), and $-969 \le \exp(a) + \exp(b) \le +970$**. Otherwise it is routed to the Layer 1 exact integer path.

### 3.5 Theorem 4: the 90-limb redundant exact integer accumulator (`ExactIntAcc`)
The smallest unit of a finite `binary64` input is $2^{-1074}$, so the product of two numbers is always an integer multiple of the common unit $Q = 2^{-2148}$. If the raw exponent field is $E = 0$, decompose as $M = \text{frac},\; q = -1074$; if $1 \le E \le 2046$, as $M = 2^{52} + \text{frac},\; q = E - 1075$.

* **Required bit width:**
  * Dot product of pure `binary64` points ($K$ terms): $W_{\text{bin}}(K) = 1 + 4196 + \lceil \log_2 K \rceil$ bits. (At most $4261$ bits for $K < 2^{64}$)
  * Dot product with mixed $\mathcal{F}_{65}$ phases (promoted by $I(b_0, d_0) < 2^{30}$): $W_{\text{phase}}(K) = 1 + 4226 + \lceil \log_2 K \rceil$ bits. (At most $4291$ bits for $K < 2^{64}$)
* **90-limb redundant structure (combined with the U9 radix $2^{48}$):**
  Since $90 \times 48 = 4320\text{ bits} \ge 4291\text{ bits}$, an array of signed 64-bit integers `limb[90]` (720 bytes, each a 48-bit payload + a 16-bit carry guard) plus one 128-bit active bitmap covers **both pure binary and mixed 65-phase dot products** without overflow. A balanced carry normalization (`flush`) runs only once every 16,384 contributions, so there is no carry propagation between limbs in the hot loop.

### 3.6 Theorem 5: safe range of the U9 32-term algebraic block reduction
When a 32-term block of normal numbers (`E >= 1`) with the same phase is aligned to a common unit $2^L$, giving $x_i = A + u_i,\; y_i = B + v_i$ ($0 \le x_i, y_i, A, B < 2^{54}$, $|u_i|, |v_i| < 2^{24}$):
$$N = A \sum_{i=1}^{32} \sigma_i y_i + B \sum_{i=1}^{32} \sigma_i u_i + \sum_{i=1}^{32} \sigma_i u_i v_i$$
The three partial sums are below $2^{59}, 2^{29}, 2^{53}$ respectively and fit safely in `i64`. Promoting to `i128` right before the correcting products keeps every intermediate value below $2^{114}$, so the 32 full-width products are compressed without overflow into **32 small difference products + 2 correcting products**. Adjacent-number cancellation is computed directly as the integer significand difference `(M2 << (q2 - q1)) - M1` instead of a bit-exponent formula, which rules out the negative-boundary (`nextUp(-1)`) error at the source.

### 3.7 Theorem 6: a-posteriori certified mixed-precision GEMM radius theorem
For the matrix product $[C] = [A][B]$ with centers $A, B$, radii $S, T \ge 0$, $u_{64} = 2^{-53}$ and $u_{32} = 2^{-24}$:
1. By Higham's theorem, if $N u_{64} < 1$, the center FMA error for any summation order is bounded by $g = \frac{N u_{64}}{1 - N u_{64}}$, and the componentwise total radius bound is:
   $$R_C \le (S + g|A|)(|B| + T) + |A|T + 2N \cdot 2^{-1074}$$
2. When the radius terms are normalized by the row and column maximum exponents and computed with fast AVX2 `f32` FMA, applying the dynamic upward factor $\mu(N) = \frac{1}{1 - (N+4)u_{32}}$ ($N < 2^{22}$, computed once with `f64` upward rounding) and a lower bound that prevents positive underflow (rounding up to $2^{-55}$, or a sparse low-band split for rows whose dynamic range exceeds $2^{50}$) makes every component contain the true value 100% of the time.

---

## 4. Dual-layer memory and wire architecture (Cold vs. Hot)

### 4.1 Cold / wire standard format (`RPS10`)
For disk storage, network transfer and exchange between languages, a **little-endian fixed byte layout** independent of host padding and bit fields is used.

* **32-byte fixed value record:**
  * `[0..1]` `kind: u8` (`0=Finite, 1=Empty, 2=Entire`), `sign: u8` (`0=NonNeg, 1=Neg`). For `Empty`/`Entire`, the other 31 bytes are all `0`.
  * `[2..7]` `a, b, d: i16` each (range $[-4096, 4096]$ checked).
  * `[8..23]` `|n|: u128` (top 15 bits `0`; if non-zero, $\gcd(|n|, 30) = 1$).
  * `[24..29]` `t: i16`, `H: u32` (zero marker `(-32768, 0)` or a normalized positive radius).
  * `[30..31]` 2 reserved bytes (must be `0`; rejected as `InvalidInput` if non-zero).
* **Frame of at most 4096 bytes:**
  * 32B header: magic `RPSX` (`4B`) + major version `10` (`1B`) + mode (`1B`: `0=RawBall [mandatory]`, `1=SubAnchorGray [optional]`, `3=SymTile [optional]`) + count $k \le 127$ (`u16`) + payload length (`u32`) + CRC-32/ISO-HDLC (`u32`, header `0..11` + payload) + reserved `16B` (`0`).
  * On decoding, the records are released all at once only after the header, the length, the CRC and the canonicality of every record pass.

### 4.2 Hot / compute in-memory format (64-element block AoSoA)
To prevent bandwidth inflation in RAM, caches and registers, data is laid out in units of 64 elements.

* **Block metadata elision bitmap (`is_pure_f64_block`):** if all 64 elements of a block are pure `f64` points ($r=0, b=d=0$), it is marked with 1 bit and Stream B is neither allocated nor loaded at all (**0% memory overhead**).
* **Stream A (`h: [f64; 64]`):** a standard contiguous IEEE 754 array (512B/block).
* **Stream B (metadata, impure blocks only):**
  * `R_f32[64]` + block exponent bias (`i16`): tiny positive radii below the block's minimum resolution are **never truncated to zero**; they are rounded up to the block's smallest positive value or promoted to the sideband `R_ex`, keeping soundness.
  * `phase_u8[64]` ($\mathcal{F}_{65}$ index + special states), `prov_u8[64]` (4-bit provenance tag: `0=Exact, 1=InputDominated, 2=RoundingDominated, 3=CancellationDominated, 4=FoldedPhase, 5=RangeWidened, 6=BudgetExhausted`).
* **Optional Stream C (residuals for high precision $s > 53$):** a sorted sparse list of `(u8 local_idx, f64 l)` per 64-element block.
* **View contract for external libraries:**
  * `ExactPointView`: a zero-copy loan only when every element has $r=0$, canonical `+0.0`, finiteness, and an actual center equal to the bits of Stream A.
  * `CandidateView`: a loan for computing center candidates. For asynchronous GPU DMA, the source is pinned until the `FenceToken` completes, and a returned candidate `H` must pass the `isfinite(H)` check and then the Layer 0/1 verifier.

---

## 5. Four-layer execution pipeline and state machine

### 5.1 Return state machine (6 states + three-valued comparison)
Every API call keeps the number and the diagnostics apart and returns one of `Value(B)`, `DomainError`, `PartialDomain`, `InvalidInput`, `Unsupported`, `ResourceLimit` and `Inconclusive`.
* **Precedence of special values:** format and dimension checks $\to$ `Empty` propagation (`Value(Empty)`) $\to$ domain checks of division and square root (`DomainError` / `PartialDomain`) $\to$ `Entire` propagation (`Entire * 0 = 0`).
* **Observation (`collapse(mode)`):** round each of the two exact endpoints of an immutable snapshot in the given mode (`RNE`, `RU`, `RD`, `RZ`); if they agree return `Unique`, otherwise return `Ambiguous` with the outer bounds.

### 5.2 Four-layer execution flow
1. **Layer 0 (controlled FMA-SIMD & a-posteriori certified GEMM):**
   * Runs its own AVX2/NEON FMA kernels after checking RNE active, FTZ/DAZ disabled and the exponent guard.
   * Dual-band FP32 radius computation based on the dynamic factor $\mu(N)$.
   * **Per-tile early-exit guard:** for a tile whose $O(N^2)$ norm outer product or direct radius lower bound already exceeds the target width, skip the exact center recomputation immediately and return the valid wide ball.
2. **Layer 0.5 (adaptive U9 32-term algebraic reducer):**
   * When $N \ge 32$ and a cancellation/exact path is entered, a 2-bit saturating-counter predictor adjusts the check period ($1 \leftrightarrow 4 \leftrightarrow 16$) while performing adjacent-number cancellation, $\Delta e \le 1$ significand centering and narrow exponent grouping, reducing Layer 1 writes by up to 32×.
3. **Layer 1 (dual-channel 90-limb `ExactIntAcc`):**
   * Center channel: a 90-limb (720B, radix $2^{48}$) exact integer accumulator (deferred carry normalization every 16,384 contributions; on `merge`, the counter sum is checked and a normalization done beforehand).
   * Radius channel: for non-zero input radii, $|A|T + S|B| + ST$ is accumulated simultaneously in a separate upward channel.
4. **Layer 2 (non-destructive observation & `Replayable` / `OneShot` stream management):**
   * `ReplayableStream` recovers from cancellation at the end by rolling back with $O(\log T)$ amortized binary checkpoints.
   * `OneShotStream` disables rollback and uses Layer 1 directly from the start when deep cancellation is expected.

---

## 6. Transcendental functions, complex numbers, higher-level solvers and the C99 FFI ABI

1. **Transcendental functions and domain rules:**
   * `sqrt(X)`: $u < 0 \to \text{DomainError}$, $l < 0 \le u \to \text{PartialDomain}$, $l \ge 0 \to [\lfloor \sqrt{l} \rfloor, \lceil \sqrt{u} \rceil]$.
   * `exp`, `ln`: using monotonicity, compute the minimal radius at the two interval endpoints $[C-R, C+R]$ with range reduction + table polynomials + a rigorous tail bound.
   * `sin`, `cos`: $\pi/2$ range reduction + a check for whether quadrant extrema are included + a derivative bound.
2. **Complex balls (`ComplexBall`):**
   * Supports both the rectangular form $(B_{\text{re}}, B_{\text{im}})$ and the rotation-invariant disk form $(c_{\text{re}}, c_{\text{im}}, r_{\text{disk}})$, applying the 3-multiplication Gauss–Karatsuba method and rigorous disk-radius propagation to multiplication.
3. **Higher-level numerical solvers and symbolic prover:**
   * **Linear systems (Krawczyk):** once $q \ge \sup\|I - YA\|_\infty < 1$ is verified, return an enclosure with $d \ge h/(1-q)$. If $q \ge 1$, return the structured diagnostic `Inconclusive(q_bound, residual_norm, suggested_bits)`.
   * **Sparse SPD:** propose $\alpha$ automatically from an `f64` Gershgorin/inverse-power estimate, then certify $\lambda_{\min} > \alpha$ with guaranteed symmetry + an outward-rounded sparse Cholesky.
   * **Symbolic prover (`OpTicks`):** control the budget with a **word-weighted logical cost (`words(a) * words(b)`)** that reflects the bit lengths of big integers, guaranteeing a 100% deterministic stop. Combines GCD $k$-th roots + PSLQ + decomposition of disconnected domains into connected components.
4. **Standard C99 FFI ABI:**
   * Forbids exceptions and panics across language boundaries (C/Rust/Python), and enforces the convention of flat status-code returns (`rpsi10_status_t`) + output pointers (`rpsi10_val_t*`, `rpsi10_diag_t*`).

---

## 7. The evolution from v1.0 to v10.0 and the record of the 30 defects fixed from v9.0 to v10.0

### 7.1 Summary of the generations (v1.0 $\to$ v10.0)
* **v1.0 – v2.0:** devised the dense $\{2,3,5\}$ lattice $\mathcal{F}_{65}$ and the integer accumulator from an analysis of the physics of electrons and wiring. (Hit the speed wall of software integer emulation.)
* **v3.0 – v4.0:** switched to a symbiotic architecture, absorbing the IEEE 754 FMA of existing CPUs as an error-free transformation (EFT) component.
* **v5.0 – v7.0:** integrated U9 v9.0 (32-term algebraic reduction) and Ball v7.0 (closed-ball enclosure, FP32-radius GEMM, binary checkpoints) and fixed about 60 system defects.
* **v8.0 (external audit):** completed mathematical soundness with the `TwoProd` $2^{-1126}$ residual-underflow counterexample, the 6-state machine, the 32B wire ABI and a 66-word exact integer accumulator, but introduced the `pack` $3^{3000}+1$ bug, a 4× bandwidth inflation from 32B records, and a dead $\mathcal{F}_{65}$.
* **v9.0:** recombined the safety mechanisms of v8.0 with the fast Hot engine of v7.0/U9/Ball v7, and introduced the magnitude-correcting phase in `pack`.
* **v10.0 (this specification):** reached completion at the specification level after taking v9.0 through the three rounds (30 defects) of in-depth fix loops below.

### 7.2 Record of the three verification rounds from v9.0 to v10.0 (30 items resolved)

#### Round 1 (v9.0 $\to$ v9.1): `pack` determinism, Hot/Cold soundness, accumulator width (10 items)
1. Floating-point `log2` nondeterminism in `pack` family C $\to$ made 100% deterministic with fixed integer rational approximations ($L_5, L_3, S_L$).
2. Extreme values $|e_{\text{mag}}| > 16003$ unhandled in `pack` $\to$ added an up-front exponent boundary check and extreme-phase candidates.
3. Tiny radii truncated to 0 inside a block in Hot `Stream B` `R_f32` (breaks soundness) $\to$ rounded up to the block's smallest positive value or promoted to the sideband `R_ex`.
4. Subnormal inputs missing from the `TwoProd` exponent guard $\to$ stated the condition that both inputs are normal ($\exp \ge -1022$).
5. 30-bit overflow of mixed $\mathcal{F}_{65}$ ($<2^{30}$) in the 66-word `ExactIntAcc` $\to$ reflected `W_phase(K)` (finally unified into 90 limbs).
6. Missing path for non-zero radii $R$ on the `Layer 1` fallback $\to$ formalized dual-channel center/radius accumulation.
7. Subnormal and negative-boundary errors in the U9 $\Delta e \le 1$ reduction $\to$ restricted to normal numbers and replaced with direct integer significand differences.
8. Silent overflow of the `i8` deferred folding of Hot $\mathcal{F}_{65}$ $\to$ enforced an immediate ball-correcting fold beyond `[-64, 64]`.
9. Risk of `-0.0` in `ExactPointView` and of `NaN` entering through `CandidateView` $\to$ added `+0.0` normalization and a mandatory `isfinite(H)` guard.
10. Mismatch between the Cold `RPS9` frame modes and `TilePack_v9` $\to$ stated `Mode 0 (mandatory) / 1, 3 (optional)` in the `RPS10` header.

#### Round 2 (v9.1 $\to$ v9.2): dynamic GEMM bounds, 90-limb redundant accumulation, 0%-overhead memory (10 items)
1. Forced dependence of the GEMM $g$ bound on the `k` order $\to$ stated Higham's order-independent theorem + standardized intrinsics with `FP_CONTRACT OFF`.
2. Breakdown of the FP32 radius factor $\mu = 1 + 8(N+4)u_{32}$ for $N > 1024$ $\to$ introduced the dynamic upward factor $\mu(N) = \frac{1}{1-(N+4)u_{32}}$.
3. 49% boundary waste of the GEMM majority-of-all-tiles early exit $\to$ refined into immediate per-tile skipping based on input lower bounds.
4. Inter-word carry propagation delay of the 67-word `ExactIntAcc` $\to$ fully replaced with U9's **90-limb radix-$2^{48}$ redundant accumulator** (16,384 accumulations without carries).
5. Needless memory waste of Hot `Stream B` for pure `f64` arrays $\to$ achieved 0% overhead with the **64-element block elision bitmap (`is_pure_f64_block`)**.
6. Overflow from an unspecified $K$ when merging multithreaded `ExactIntAcc`s $\to$ added a counter-sum check before merging and a dynamic top-extension rule.
7. Collapse of `TilePack` Mode 1 Gray differences under alternating-sign oscillation $\to$ automatic fallback to Mode 0 after a one-pass variance check.
8. `collapse()` limited to the single RNE mode $\to$ extended with an explicit `RNE`/`RU`/`RD`/`RZ` rounding-mode parameter.
9. Linear-search delay over sparse `l` residuals in `Stream C` $\to$ made merges $O(1)$ with a sorted `(u8, f64)` list per 64-element block.
10. Distorted big-integer operation costs in `OpTicks` $\to$ corrected with a **word-weighted logical cost (`words(a) * words(b)`)**.

#### Round 3 (v9.2 $\to$ v9.3 / v10.0): higher-level solvers, transcendental functions, complex numbers, FFI ABI completed (10 items)
1. No diagnostics on Krawczyk failure $\to$ structured return `Inconclusive(q_bound, residual_norm, suggested_bits)`.
2. Manual choice of $\alpha$ in the shifted sparse SPD Cholesky $\to$ automatic `f64` Gershgorin/inverse-power estimate + outward-rounded certification.
3. Insufficient Hot/Cold specification of the transcendental functions (`exp`, `ln`, `sin`, `cos`) $\to$ standardized monotone endpoint evaluation and quadrant tail bounds.
4. Status unspecified for `sqrt` straddling negative numbers $\to$ completed the `DomainError` / `PartialDomain` mapping.
5. Misuse of binary checkpoints for one-shot streams $\to$ separated the `ReplayableStream` / `OneShotStream` types.
6. Memory-release race of the asynchronous GPU `CandidateView` $\to$ enforced the `FenceToken` synchronization contract.
7. Ambiguous forward compatibility of the reserved bytes of Cold records $\to$ `RPS10` magic + strict rejection of non-zero reserved bytes.
8. Ambiguous distinction of error causes in the `Provenance Tag` $\to$ fixed a standard provenance enumeration of 7 kinds (`0..6`).
9. No specification for complex balls $\to$ defined the rectangular/disk `ComplexBall` and the 3-multiplication Gauss–Karatsuba method.
10. Exception conflicts in multi-language FFI $\to$ fixed a flat C99 status-code + output-pointer ABI.

---

## 8. Limits and dead ends (reasons for stopping and fundamental walls)

On entering the fourth review, the iteration reached **4 empirical/engineering walls** and **6 fundamental physical/mathematical walls** that can no longer be solved just by fixing the formulas or rules of a paper specification. The iteration was therefore stopped and v10.0 finalized.

### 8.1 New dead ends met in the fourth round (limits of revising the specification)
1. **Empirical tuning wall:** the optimal U9 block size (32 vs 64 terms), AoSoA width (64 vs 128 elements) and Layer 0 $\to$ Layer 1 switching threshold depend on the L1d latency and the number of execution ports of Intel/AMD/Apple Silicon, so they cannot be fixed without profiling on real silicon.
2. **Formal verification wall:** to rule out 100% of all possible 1-bit errors in `pack`, the 90-limb carry normalization and the directed-rounding boundaries, the code must be verified with a mechanical proof assistant such as Lean 4 or Coq/Rocq, beyond proofs on paper.
3. **Compiler IR optimization wall:** to enforce 100% that the aggressive optimizations (LTO, inlining) of ordinary C/C++/Rust compilers (LLVM/GCC) do not destroy the EFTs (`TwoProd`/`FastTwoSum`), a dedicated MLIR dialect or assembly kernels are needed.
4. **Board power measurement wall:** how far the reduction in logical bit transitions ($\alpha$) translates into savings in joules on real laptop and desktop boards cannot be guaranteed without measurements with RAPL and external power meters.

### 8.2 Six fundamental walls of physics, information theory and mathematics
1. **Asymmetry of silicon primitives:** on current CPUs without dedicated ISA instructions (`VBALLFMA`, `VEXACTACC`), certified arithmetic cannot reach the same 1.0x clock as uncertified raw AVX2 FMA ($0.135\text{ ns/term}$).
2. **Shannon entropy lower bound:** maximum-entropy random data cannot be compressed; uncompressed pass-through is the theoretical limit.
3. **Sequential scalar dependence (Amdahl's law):** in a sequential recurrence such as $x_{n+1} = a x_n^2 + b$, 32-term block reduction and SIMD parallelization are impossible.
4. **Richardson's theorem and computability:** deciding in finite time whether an arbitrary opaque transcendental expression is 0 is impossible; returning `Inconclusive` when `OpTicks` runs out is the logical limit.
5. **Causality of one-shot streams:** deep cancellation in a non-replayable external stream cannot be restored backward with checkpoints.
6. **Incompleteness of a finite prime basis:** $\{2, 3, 5\}$ is the Pareto optimum for decimals and thirds, but $1/7$, $\pi$ and $e$ must still be represented as balls.

---

## 9. Final conclusion

$\mathbb{R}_\Psi$ **v10.0** is **the specification-level culmination of a real-arithmetic architecture on current personal computers (x86_64/ARM64/GPU)**, completed by starting from the electronic physics of the hardware and going through ten generations of evolution, an external adversarial audit, and more than 130 defect fixes in total.

* **Mathematical integrity:** every finite operation returns a closed ball $B(c, r)$ that contains the true value, or returns the reason for failure separately as a clear 6-state code.
* **Hardware efficiency:** through the separation of Cold (32B `RPS10`) and Hot (8B contiguous `f64` + a 0%-overhead elision bitmap), the U9 32-term algebraic reduction, the 90-limb redundant accumulator, and controlled FMA + dynamic FP32-radius GEMM, it maximizes the balance between speed, memory efficiency and mathematical certification.

Progress beyond this point will come not from further revisions of the document but from the execution stage: **production C/Rust reference kernels, silicon power and performance benchmarks, and formal verification in Lean 4**.
