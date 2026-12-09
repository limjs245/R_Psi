# $\mathbb{R}_\Psi$ v10.0 Rust 코드 작성용 완전 명세서

> **대상 크레이트:** `rpsi10` (Rust Edition 2021+, `no_std` + `alloc` 호환, 외부 필수 의존성 0개)
> **목적:** Rust 개발자 또는 코딩 AI가 외부 문헌이나 추가 질문 없이 본 명세서만으로 $\mathbb{R}_\Psi$ v10.0의 참조 구현과 고속 SIMD/FFI 엔진을 100% 결정론적으로 작성·검증할 수 있도록 모든 타입, 불변식, 알고리즘, 테스트 벡터를 규정한다.

---

## 1. 크레이트 구조 및 빌드 계약

### 1.1 권장 모듈 트리

```text
rpsi10/
├── Cargo.toml
└── src/
    ├── lib.rs          # 공개 API 재수출 및 글로벌 불변식 선언
    ├── status.rs       # 6상태 기계, 3값 논리(TriBool), 진단(DiagInfo), Provenance
    ├── bigint.rs       # 내부 정확 연산용 경량 BigInt / BigRat (외부 크레이트 무의존)
    ├── phase.rs        # F_65 65-위상 정규 대표표(const) 및 디오판토스 접기
    ├── cold.rs         # ColdRecord(32B), RPS10 프레임(최대 4096B), CRC-32/ISO-HDLC
    ├── pack.rs         # 결정론적 pack(L, U) (순수 정수 3-후보군 탐색)
    ├── hot.rs          # 64원소 AoSoA HotTensor, 생략 비트맵, ExactPointView/CandidateView
    ├── fpu_guard.rs    # 하드웨어 RNE/FTZ/DAZ 검사 및 TwoProd 지수 가드
    ├── acc.rs          # Layer 1: 90-림 기수 2^48 잉여 정확 정수 누산기 (ExactIntAcc)
    ├── u9.rs           # Layer 0.5: 32항 대수적 블록 축약기 + 2-비트 예측기
    ├── gemm.rs         # Layer 0: 통제 FMA GEMM + 동적 FP32 반경 + 타일 조기 종료
    ├── ops.rs          # 사칙연산, sqrt, 초월함수, ComplexBall, collapse()
    ├── stream.rs       # ReplayableStream(이항 체크포인트) vs OneShotStream
    └── ffi.rs          # C99 호환 평탄 FFI ABI (패닉 금지)
```

### 1.2 컴파일러 및 빌드 금지 사항

* **금지 플래그:** `-C target-feature` 외에 부동소수점 재결합이나 `fast-math`를 활성화하는 어떠한 옵션도 금지한다.
* **FMA 수축 방지:** `a * b - p`가 컴파일러에 의해 단일 FMA로 합쳐지거나 반대로 `f64::mul_add`가 분리되지 않도록, EFT 연산에서는 반드시 `core::hint::black_box` 또는 명시적 `f64::mul_add`(하드웨어 FMA 타겟 검증 후)만 사용한다.
* **패닉 금지 계약:** 공개 API와 `ffi.rs`의 모든 함수는 잘못된 입력, 오버플로, 메모리 한도 초과 시 절대 `panic!`하지 않고 `RPsiStatus` 에러 코드로 반환한다.

---

## 2. 핵심 타입 및 상태 기계 (`status.rs`)

```rust
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RPsiStatus {
    Ok = 0,
    DomainError = 1,    // 모든 입력 조합에서 미정의 (예: 분모 == 점 0)
    PartialDomain = 2,  // 정의/미정의 혼재 (예: 분모 공이 0을 가로지름)
    InvalidInput = 3,   // 형식·차원·비정규 바이트·NaN/Inf 입력 위반
    Unsupported = 4,    // 현재 프로필 미지원 기능
    ResourceLimit = 5,  // 메모리·정수 비트·OpTicks 예산 초과
    Inconclusive = 6,   // 상위 검증기 인증 조건 미달 (거짓이 아님)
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
    Rne = 0, // 최근접 짝수
    Ru = 1,  // +Inf 방향
    Rd = 2,  // -Inf 방향
    Rz = 3,  // 0 방향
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
    pub value: Option<T>, // status == Ok 일 때만 Some
    pub diag: DiagInfo,
}
```

### 2.1 정밀도 판정 함수 불변식

* **절대 기준 (`tau: &BigRat`):** 유한 공 $B(c, r)$에 대해 $r \le \tau$.
* **상대 기준 (`s: u32`):** $r = 0$이면 무조건 `true`(정확한 0 포함). $r > 0$이면 반드시 $|c| > r$ 이고 $2^s \cdot r \le |c| - r$일 때만 `true`.
* `Entire`는 모든 유한 정밀도 목표에서 `false`, `Empty`는 판정 비적용(`precision_met = false`).

---

## 3. Cold / Wire 표준 형식 (`cold.rs`)

### 3.1 32바이트 고정 레코드 (`ColdRecord`)

C 구조체 패딩에 의존하지 않고 `[u8; 32]` 바이트 배열로 직접 직렬화/역직렬화한다. 모든 다바이트 정수는 **리틀엔디언(Little-Endian)**, 부호 있는 정수는 2의 보수다.

| 바이트 오프셋 | Rust 타입 | 필드명 | 유효성 검사 불변식 (위반 시 `InvalidInput`) |
| :--- | :--- | :--- | :--- |
| `0` | `u8` | `kind` | `0` (Finite), `1` (Empty), `2` (Entire) 외 거부 |
| `1` | `u8` | `sign` | `Finite`일 때 `0`(비음수) 또는 `1`(음수). `Empty`/`Entire`는 바이트 `1..32` 전체 `0` |
| `2..4` | `i16` | `a` | `-4096..=4096` (영 중심일 때 `0`) |
| `4..6` | `i16` | `b` | `-4096..=4096` (영 중심일 때 `0`) |
| `6..8` | `i16` | `d` | `-4096..=4096` (영 중심일 때 `0`) |
| `8..24` | `u128` | `n_abs` | 상위 15비트 `0` (`n_abs < (1u128 << 113)`). `n_abs == 0`이면 `sign=a=b=d=0`. `n_abs > 0`이면 `n_abs % 2 != 0 && n_abs % 3 != 0 && n_abs % 5 != 0` |
| `24..26` | `i16` | `t` | 영 반경 표식 `(-32768, 0)` 또는 `-30000..=30000` |
| `26..30` | `u32` | `h` | 영 반경일 때 `0`, 양의 반경일 때 `h >= (1u32 << 31)` |
| `30..32` | `[u8; 2]` | `reserved` | 반드시 `[0, 0]` |

### 3.2 최대 4096바이트 프레임 (`RPS10`)

* **헤더 (32바이트):**
  * `0..4`: `b"RPSX"` (ASCII 매직)
  * `4`: `10u8` (주 버전)
  * `5`: `mode: u8` (`0 = RawBall` 필수, `1 = SubAnchorGray` 선택, `3 = SymTile` 선택)
  * `6..8`: `count: u16` (`0..=127`)
  * `8..12`: `payload_len: u32` (`Mode 0`일 때 반드시 `count as u32 * 32`)
  * `12..16`: `crc32: u32` (CRC-32/ISO-HDLC: 반사 다항식 `0xEDB8_8320`, 초기값 `0xFFFF_FFFF`, 최종 XOR `0xFFFF_FFFF`, 입력 = `header[0..12]` 이어 붙인 `payload`)
  * `16..32`: `[0u8; 16]` (예약 영역, 비영 시 거부)
* **디코드 원자성:** 헤더, 총길이(잔여 바이트 거부), CRC-32, 전 레코드의 정규성을 모두 통과한 뒤에만 `Vec<ColdRecord>`를 반환한다.

---

## 4. 65-위상 대표표 및 접기 (`phase.rs`)

```rust
#[derive(Clone, Copy, Debug)]
pub struct PhaseEntry {
    pub b0: i8,        // -4..=4
    pub d0: i8,        // -4..=4
    pub int_mul: u32,  // 정확한 정수 3^(b0+4) * 5^(d0+4) <= 854_296_875
}
```

* **대표표 생성 규칙:** `b in -4..=4`, `d in -4..=4` (81쌍)을 순회하며 `idx = (8 * b + d).rem_euclid(65) as usize`를 계산한다. 같은 `idx`에 여러 쌍이 매핑되면 `(b*b + d*d, b, d)`가 사전식으로 가장 작은 쌍을 유일 대표 `(b0, d0)`로 고정한다.
* **접기 함수 (`fold_phase`):**
  임의의 `(b, d): (i32, i32)`에 대해 대표 `(b0, d0)`를 찾고, $db = b - b_0,\; dd = d - d_0$에 대해:
  $$k_1 = \frac{8 \cdot db + dd}{65}, \qquad k_2 = \frac{-db + 8 \cdot dd}{65}$$
  는 항상 정확한 정수다. 지수 이동량은 $\Delta a = 15 k_1 + 17 k_2$이며, 보정 배율은 $(32805/32768)^{k_1} (390625/393216)^{k_2}$다. Hot 계층은 `b.abs() > 64 || d.abs() > 64`일 때 즉시 접기를 호출해 반올림 오차를 반경 $R$에 흡수한다.

---

## 5. 결정론적 `pack(L, U)` 알고리즘 (`pack.rs`)

`pack(l: &BigRat, u: &BigRat) -> RPsiOutcome<ColdRecord>`는 부동소수점 `libm` 없이 순수 정수 연산으로 구현한다.

1. **중점 정확 검사:** `m = (l + u) / 2`를 기약분수로 만든 뒤 분자·분모에서 2, 3, 5 인수를 모두 추출해 `(sign, n_abs, a, b, d)`를 얻는다. 분모가 `1`이고 `n_abs < (1 << 113)` 및 `a, b, d in -4096..=4096`이면 `c = m`으로 확정하고 3단계로 이동한다.
2. **3-후보군 생성:**
   * 후보 목록에 `BigRat::ZERO`를 넣는다.
   * `clamp4096(z) = z.clamp(-4096, 4096)`.
   * **후보군 A:** `(0, 0)`.
   * **후보군 B:** `(clamp4096(v3(m)), clamp4096(v5(m)))`.
   * **후보군 C (크기 보정 — 순수 정수):** `e_mag = floor_log2_abs(&m)`이 `-4096..=4096` 밖이면:
     * 상수: `const L5: i64 = 2_321_928_095; const L3: i64 = 1_584_962_501; const SL: i64 = 1_000_000_000;`
     * `delta = (e_mag - clamp4096(e_mag)) as i64;`
     * `d_star = clamp4096(div_round_i64(delta * SL, L5));`
     * `b_star = clamp4096(div_round_i64(delta * SL - d_star as i64 * L5, L3));`
     * `|e_mag| > 16003`이면 극단 위상 `(4096, 4096)` 또는 `(-4096, -4096)`도 후보에 추가한다.
   * 각 후보 위상 `(b, d)`에 대해 $S = 3^b 5^d$, $a = \text{clamp4096}(\lfloor \log_2(|m|/S) \rfloor - 112)$, $g = 2^a S$를 구하고, $|m|/g$의 최근접 짝수 정수 `k`를 `[0, 2^113 - 1]`로 클램핑한 뒤 `j in (k.saturating_sub(6))..=(k.saturating_add(6))` ($j \ge 1$)에 대해 `sign(m) * j * g`를 정규화해 유효한 후보만 모은다.
   * `(|m - c|, |c|, c)`의 사전식 최솟값 `c`를 선택한다.
3. **반경 올림:** `z = max(c - l, u - c)`.
   * `z == 0` $\implies$ `t = -32768, h = 0`.
   * `0 < z < 2^-30000` $\implies$ `t = -30000, h = 1u32 << 31`.
   * 그 외: `t = floor_log2_pos(&z)`, `h = ceil(z * 2^(31 - t))`. `h == (1u64 << 32)`이면 `t += 1; h = 1 << 31`.
   * `t > 30000`이면 `ValueKind::Entire`와 `Provenance::RangeWidened`를 반환한다.

---

## 6. Hot / Compute 인메모리 구조 (`hot.rs`)

```rust
#[repr(C, align(64))]
pub struct HotMetaBlock64 {
    pub r_f32: [f32; 64],     // 256B: 블록 지수 바이어스 적용 반경 (0 절단 금지!)
    pub phase_idx: [u8; 64],  // 64B: 0..64 (F_65), 65..127 특수 상태
    pub prov_flags: [u8; 64], // 64B: 상위 4b Provenance, 하위 4b flags
    pub block_r_exp: i16,     // 블록 공통 반경 지수 바이어스
    pub has_sideband: u8,     // 극소/극대 반경이 r_f32 범위를 넘으면 1
    pub _pad: [u8; 5],
}

pub struct HotTensor {
    pub len: usize,
    pub stream_a: Vec<f64>,                   // 항상 연속 (8B/원소)
    pub pure_f64_bitmap: Vec<u64>,            // 1비트 = 64원소 블록 전체가 순수 f64 점
    pub stream_b: Vec<Option<HotMetaBlock64>>,// 순수 블록은 None (메모리 0B)
    pub sideband_r: Vec<(usize, i16, u32)>,   // r_f32 표현 불가 극소/극대 반경
    pub stream_c: Vec<Vec<(u8, f64)>>,        // 블록별 정렬된 희소 저위 잔차 l (s > 53)
    pub epoch: core::sync::atomic::AtomicU64, // 뷰 안전성 세대 번호
}
```

* **반경 상향 올림 불변식:** `HotMetaBlock64`에 양의 반경 $r > 0$을 기록할 때, `block_r_exp` 기준 `f32` 최소 양수보다 작으면 **절대 `0.0f32`로 내리지 않고** 최소 양수로 상향 올림하거나 `sideband_r`에 기록한다.
* **`ExactPointView<'a>`:** `pure_f64_bitmap`이 전 구간 `1`이고 모든 `stream_a` 원소가 유한하며 `-0.0`이 없을 때만 `&'a [f64]`를 제로-카피로 대여한다.
* **`CandidateView<'a>`:** 중심 후보 계산용 `&'a [f64]` 대여. GPU 등 비동기 장치 사용 시 `FenceToken` 완료 전까지 `epoch` 잠금을 유지하며, 반환된 후보 `H`는 반드시 `H.is_finite()` 검사 후 검증기를 통과해야 한다.

---

## 7. 4계층 실행 파이프라인 구현 규격

### 7.1 Layer 0: FPU 가드 (`fpu_guard.rs`) 및 사후 인증 GEMM (`gemm.rs`)

* **FPU 환경 검사 (`check_fpu_env() -> bool`):**
  * x86_64: `_mm_getcsr()`에서 반올림 모드 비트가 `00`(RNE)이고 FTZ(bit 15)·DAZ(bit 6)가 모두 `0`인지 확인.
  * AArch64: `FPCR` 레지스터에서 RMode(bits 23:22) == `00`이고 FZ(bit 24) == `0`인지 확인.
* **`TwoProd` 지수 가드 (`two_prod_guarded(a: f64, b: f64) -> Option<(f64, f64)>`):**
  * `ea = exp(a)`, `eb = exp(b)`에 대해 `ea >= -1022 && eb >= -1022` (두 입력 모두 정상수) 이고 `-969 <= ea + eb && ea + eb <= 970`일 때만 `p = a * b; e = a.mul_add(b, -p); Some((p, e))`를 반환한다. 그 외에는 `None`을 반환해 Layer 1로 라우팅한다.
* **인증 GEMM (`gemm.rs`):**
  * `N * 2^-53 < 1.0` 조건에서 Higham 상계 $g = \frac{N u_{64}}{1 - N u_{64}}$ (상향 반올림 1회 계산)를 구한다.
  * 반경 항 $(S + g|A|)(|B| + T) + |A|T + 2N \cdot 2^{-1074}$은 행·열 최대 지수로 정규화한 뒤 FP32 FMA로 누적하고, 동적 상향 배수 $\mu(N) = \frac{1}{1 - (N + 4)u_{32}}$ ($N < 2^{22}$)를 곱한다.
  * **타일별 조기 종료:** 타일의 입력 반경 하한이 이미 호출자의 목표 폭을 초과하면 정확 중심 폴백을 생략하고 유효한 넓은 공을 즉시 반환한다.

### 7.2 Layer 0.5: U9 32항 대수적 블록 축약기 (`u9.rs`)

```rust
pub struct U9Predictor {
    pub state: u8, // 2-비트 포화 카운터 (0..=3) -> 검사 주기 16, 4, 1 동적 조절
    pub skip_left: u8,
}
```

1. **진입 조건:** 남은 길이 $\ge 32$, 모든 32항이 동일 위상이며 유한 정상수(`E >= 1`)일 때만 시도한다.
2. **인접수·공통 인수 상쇄:** 두 항의 부호가 반대이고 한 인수가 비트 동일하며 다른 두 인수가 인접할 때, 지수 공식 대신 정수 가수 차분 `(m2 << (q2 - q1)) - m1`으로 정확히 계산해 음수 경계(`nextUp(-1)`) 오류를 차단한다.
3. **$\Delta e \le 1$ 정렬 가수 중심화:**
   * 블록 내 지수 차가 1 이하이면 큰 지수의 가수를 1비트 좌시프트(`54비트` 이내).
   * 첫 항의 양의 가수를 `A, B`로 잡고 `u_i = x_i - A`, `v_i = y_i - B`가 모두 `|u_i| < (1 << 24) && |v_i| < (1 << 24)`를 만족하면:
     * `sum_y: i64`, `sum_u: i64`, `sum_uv: i64`를 `i64`로 안전하게 누적.
     * **필수 승격:** `let n: i128 = (A as i128) * (sum_y as i128) + (B as i128) * (sum_u as i128) + (sum_uv as i128);`
   * 최종 `(n, common_exp)`를 Layer 1(`ExactIntAcc`)에 단 1회 주입한다.

### 7.3 Layer 1: 90-림 잉여 정확 정수 누산기 (`acc.rs`)

```rust
pub const NUM_LIMBS: usize = 90; // 90 * 48 = 4320 bits >= 4291 bits (혼합 F_65 K < 2^64)
pub const LIMB_BITS: u32 = 48;
pub const LIMB_MASK: i64 = (1i64 << 48) - 1;

#[repr(C, align(64))]
pub struct ExactIntAcc {
    pub limbs: [i64; NUM_LIMBS], // 각 48비트 유효 + 16비트 부호·캐리 가드 (720B)
    pub active_lo: u64,          // 림 0..64 활성 비트맵
    pub active_hi: u64,          // 림 64..90 활성 비트맵
    pub pending_ops: u32,        // 16,384 도달 시 flush()
    pub radius_upper: f64,       // 비영 반경 입력 시 상향 누적 채널
}
```

* **주입 (`add_u128_at_bit`):** 106비트(또는 위상 승격 시 136비트) 정수 곱을 `bit_pos = qx + qy + 2148` 위치에서 `limb_idx = bit_pos / 48`, `shift = bit_pos % 48`로 분해해 최대 4개 인접 림에 가산하고 `active_lo`/`active_hi` 비트를 켠다.
* **지연 캐리 정리 (`flush`):** `pending_ops >= 16_384`일 때만 90개 림을 한 번 순회하며 `carry = v >> 48; limbs[i] = v & LIMB_MASK`로 정리하고 `pending_ops = 0`으로 초기화한다.
* **병렬 병합 (`merge`):** `self.pending_ops + other.pending_ops >= 16_384`이면 병합 전 양쪽을 `flush()`한 뒤 림별 가산을 수행해 결합법칙과 비트 동일성을 보장한다.
* **비파괴 관측 (`collapse(&self, mode: RoundingMode)`):** `self`를 수정하지 않고 로컬 복사본에서 최종 부호·절댓값을 정규화한 뒤, 양 끝점을 `mode`로 반올림해 `Unique` / `Ambiguous`를 판정한다.

---

## 8. C99 FFI ABI 규격 (`ffi.rs`)

외부 언어(C/C++/Python) 연동 시 패닉이나 언어별 예외를 금지하고 평탄한 C99 시그니처를 제공한다.

```rust
#[repr(C)]
pub struct RPsi10Val {
    pub bytes: [u8; 32], // ColdRecord 와이어 형식과 100% 동일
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

## 9. 필수 구현 검증 테스트 스위트 (`tests/`)

구현 완료 후 아래 8개 회귀 테스트를 **전부 통과**해야 v10.0 규격 준수로 인정한다.

| 테스트 ID | 검증 대상 및 입력 | 필수 통과 조건 |
| :--- | :--- | :--- |
| **T1 (FMA 반례)** | $a = b = (1 + 2^{-52})2^{-511}$ | `two_prod_guarded(a, b)`가 `None`을 반환하고 Layer 1이 정확한 $2^{-1022} + 2^{-1073} + 2^{-1126}$을 복원 |
| **T2 (`pack` 극단값)** | $m_1 = 3^{3000} + 1$, $m_2 = 1 / (5^{2000} + 1)$ | 후보군 C가 동작해 상대 오차 $\le 2^{-112}$ 이내로 포장 (100% 오차 버그 재발 0) |
| **T3 (십진 상쇄)** | `decimal("1e16") + decimal("0.1") + decimal("0.2") - decimal("1e16")` | 정확히 $n=3, a=-1, b=0, d=-1, r=0$ (`3/10`) 반환 |
| **T4 (`1/7` 포함)** | `ratio(1, 7)` | $c - r \le 1/7 \le c + r$ 이고 $r > 0$ |
| **T5 (와이어 CRC)** | 십진 `0.1` 1원소 프레임 | 32B 레코드 16진수 일치, CRC-32 검증 통과, 임의 1비트 변조 64건 및 예약 비트 비영 100% 거부 |
| **T6 (U9 음수 경계)** | `a1 = -1.0`, `a2 = next_up(-1.0)` 상쇄 쌍 | 정확히 $2^{-53} \cdot b$로 소거 (2배 간격 오류 0) |
| **T7 (90-림 한계)** | `(M, M), (M, -M), (eta, eta), (1, 1)` 24가지 순열 ($M=$ `f64::MAX`, $\eta = 2^{-1074}$) | 모든 순열에서 정확히 $1 + 2^{-2148}$과 일치 |
| **T8 (상태 기계)** | `1 / [0, 0]`, `1 / [-1, 1]`, `sqrt([-1, 1])`, `Entire * 0` | 각각 `DomainError`, `PartialDomain`, `PartialDomain`, `Value(0, r=0)` 반환 |