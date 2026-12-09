# rpsi10 사용 가이드

[English](../en/GUIDE.md) | **한국어**

`rpsi10`의 핵심 개념, Rust API 사용법, 직렬화 형식, `no_std`, 성능, 검증 방법을 자세히 설명합니다.
- 처음이라면 [README의 빠른 시작](README.md#2-빠른-시작)부터 보십시오.
- C에서 쓰려면 [C API 문서](C_API.md)를 보십시오.

모든 예제는 `std` 기능(기본값)을 가정하고, 실제로 컴파일·실행해 확인했습니다. 주석의 출력값은 그 실행 결과입니다.

## 목차

1. [핵심 개념](#1-핵심-개념)
   - [1.1 공 산술과 포함성](#11-공-산술과-포함성) · [1.2 Cold 형식](#12-cold-형식-235-유리수-레코드) · [1.3 결과: 상태 + 값 + 진단](#13-결과-상태--값--진단) · [1.4 특수값과 우선순위](#14-특수값과-우선순위)
   - [1.5 관측과 3값 논리](#15-관측과-3값-논리) · [1.6 결정론적 pack](#16-결정론적-pack) · [1.7 Hot 계층과 F₆₅ 위상](#17-hot-계층과-f₆₅-위상) · [1.8 FPU 환경 가드](#18-fpu-환경-가드)
2. [사용 가이드 (Rust)](#2-사용-가이드-rust)
   - [2.1 값 만들기](#21-값-만들기) · [2.2 산술과 초월함수](#22-산술과-초월함수) · [2.3 정밀도 확인](#23-정밀도-확인) · [2.4 오류 처리 패턴](#24-오류-처리-패턴)
   - [2.5 인증 내적](#25-인증-내적-dot_f64) · [2.6 정확 누산기](#26-정확-누산기-exactintacc) · [2.7 스트림](#27-스트림-layer-2) · [2.8 Hot 텐서](#28-hot-텐서)
   - [2.9 GEMM](#29-gemm) · [2.10 솔버](#210-솔버) · [2.11 복소수](#211-복소수)
3. [직렬화 형식](#3-직렬화-형식)
4. [no_std 환경](#4-no_std-환경)
5. [성능 상세](#5-성능-상세)
6. [검증과 테스트](#6-검증과-테스트)

---

## 1. 핵심 개념

### 1.1 공 산술과 포함성

모든 유한 값은 닫힌 공 `B(c, r)`입니다. 연산 `f`는 입력 공 안의 **모든** 점 `x, y`에 대해 `f(x, y)`를 포함하는 공을 돌려줍니다.

```text
입력:  X = B(1, 0.5) = [0.5, 1.5],   Y = B(2, 0) = {2}
X · Y  ⊇ { x·2 : x ∈ [0.5, 1.5] } = [1, 3]   →  B(2, 1) 또는 그보다 약간 넓은 공
```

Cold 계층의 각 연산은 정확한 유리수 구간 상(image) `[L, U]`를 계산한 뒤, 결정론적 [`pack`](#16-결정론적-pack)으로 표현 가능한 가장 좋은 공에 담습니다. 그래서 반경이 넓어지는 원인은 입력 반경, 출력 형식의 반올림, 범위 초과뿐입니다. 원인은 [`Provenance`](#13-결과-상태--값--진단)로 보고됩니다.

### 1.2 Cold 형식: {2,3,5}-유리수 레코드

Cold 레코드(`ColdRecord`, 32바이트)는 다음 값을 표현합니다.

```text
중심   c = (−1)^sign · n · 2^a · 3^b · 5^d
반경   r = h · 2^(t − 31)          (또는 (t, h) = (−32768, 0)이면 r = 0)
```

| 필드 | 타입 | 범위 / 규칙 |
|---|---|---|
| `kind` | `ValueKind` | `Finite`, `Empty`(공집합), `Entire`(실수 전체) |
| `sign` | `u8` | 0 또는 1 |
| `n_abs` | `u128` | `n < 2^113`, `gcd(n, 30) = 1`(2·3·5의 배수가 아님). `n = 0`이면 `sign = a = b = d = 0` |
| `a`, `b`, `d` | `i16` | `\|a\|, \|b\|, \|d\| ≤ 4096` |
| `t` | `i16` | `−30000 ≤ t ≤ 30000`, 또는 `T_ZERO = −32768`(반경 0) |
| `h` | `u32` | `t ≠ T_ZERO`이면 `2^31 ≤ h < 2^32`(정규화), `t = T_ZERO`이면 0 |

이 규칙을 모두 지키는 레코드만 **정규(canonical)**입니다(`ColdRecord::is_canonical()`). 모든 연산은 비정규 입력을 `InvalidInput`으로 거부합니다. 관측 함수(`contains`, `collapse` 등)는 비정규 레코드를 "정보 없음"(`Unknown`/`Entire`)으로 처리합니다.

**정확히 표현되는 값**은 `n·2^a 3^b 5^d` 꼴입니다. 십진 소수(`0.1 = 2^-1·5^-1`), `1/3 = 3^-1`, `1/60` 등이 반경 0으로 표현됩니다. `1/7`처럼 분모에 다른 소인수가 있으면 113비트 중심과 작은 반경을 가진 공이 됩니다.

```rust
use rpsi10::{ops, RoundingMode};

let third = ops::ratio(1, 3).value.unwrap();
assert!(third.is_point() && third.b == -1);           // 1/3 = 1·3^-1, 정확

let one = ops::mul(&third, &ops::decimal("3").value.unwrap()).value.unwrap();
assert!(one.is_point());                               // (1/3)·3 = 1, 정확

let seventh = ops::ratio(1, 7);
assert_eq!(seventh.diag.provenance, rpsi10::Provenance::RoundingDominated);
println!("{:?}", ops::collapse(&seventh.value.unwrap(), RoundingMode::Rne)); // Unique(0.14285714285714285)
```

**표현 범위**

| 항목 | 값 |
|---|---|
| 유한 중심의 최대 크기 | `\|c\| < 2^20212` (약 10^6084) |
| 0이 아닌 중심의 최소 크기 | 약 `2^-20099` (`n = 1`, `a = b = d = −4096`) |
| 반경 | 0, 또는 `2^-30000 ≤ r < 2^30001` |
| `\|x\| ≥ 2^30002` | 감쌀 유한 공이 없으므로 `Entire` (`RangeWidened`, `OVERFLOW`) |
| `0 < \|x\| < 2^-30000` | 중심 0, 반경 `2^-30000` (`UNDERFLOW`) |

### 1.3 결과: 상태 + 값 + 진단

모든 API는 숫자와 진단을 분리해 반환합니다.

```rust,ignore
pub struct RPsiOutcome<T> {
    pub status: RPsiStatus,   // 성공/실패 이유
    pub value: Option<T>,     // status == Ok 일 때만 Some
    pub diag: DiagInfo,       // 출처(provenance), 정밀도 충족 여부, 플래그
}
```

**`RPsiStatus`** (`u8`, C ABI와 동일한 번호)

| 값 | 이름 | 의미 | 예 |
|---|---|---|---|
| 0 | `Ok` | 성공. `value`가 있음 | |
| 1 | `DomainError` | 모든 입력 조합에서 정의되지 않음 | `1 / 0`, `sqrt([-5, -3])`, `ln([-2, -1])` |
| 2 | `PartialDomain` | 정의되는 입력과 정의되지 않는 입력이 섞임 | `1 / [-1, 1]`, `sqrt([-1, 4])`, `ln([-1, 1])` |
| 3 | `InvalidInput` | 형식·차원·비정규 바이트·NaN/Inf 입력 위반 | `decimal("abc")`, `from_f64(NaN)`, 손상된 프레임 |
| 4 | `Unsupported` | 현재 프로필에서 지원하지 않음 | FPU 환경 검사 실패 시 솔버, 선택 프레임 모드 |
| 5 | `ResourceLimit` | 메모리·정수 비트·예산 초과 | 큰 SPD 행렬, C 버퍼 용량 부족 |
| 6 | `Inconclusive` | 상위 검증기의 인증 조건 미달(**거짓이라는 뜻이 아님**) | 특이에 가까운 행렬의 Krawczyk |

**`Provenance`**: 반경의 주된 원인. 값이 클수록 "나쁜" 원인입니다. `ColdRecord`는 출처를 저장하지 않으므로 연산마다 새로 판정합니다. 여러 단계로 된 연산(예: `ComplexBall`)은 단계별 진단 중 가장 나쁜 출처를 보고합니다.

| 값 | 이름 | 의미 |
|---|---|---|
| 0 | `Exact` | 반경 0, 정확한 값 |
| 1 | `InputDominated` | 입력 공의 반경이 결과 반경을 지배 |
| 2 | `RoundingDominated` | 출력 형식으로의 반올림(`pack`)이 지배 |
| 3 | `CancellationDominated` | 상쇄: 결과 크기가 피연산자 크기보다 2^10배 이상 작음 |
| 4 | `FoldedPhase` | Hot 계층의 위상 접기(Diophantine fold)를 거침 |
| 5 | `RangeWidened` | 표현 범위를 넘어 `Entire` 등으로 넓어짐 |
| 6 | `BudgetExhausted` | 계산 예산 소진 |

**`DiagInfo`**

- `precision_met`: 기본 목표인 **상대 정밀도 53비트**(binary64 수준)를 충족했는지 나타냅니다. 다른 목표는 [`precision_met_abs` / `precision_met_rel`](#23-정밀도-확인)로 직접 확인합니다.
- `flags`: 비트 0 `INEXACT`, 비트 1 `OVERFLOW`, 비트 2 `UNDERFLOW`, 비트 3 `INVALID`, 비트 4 `DIV_BY_ZERO` (`rpsi10::status::flags`).

### 1.4 특수값과 우선순위

`ValueKind`는 `Finite`, `Empty`, `Entire` 세 가지입니다. 이항 연산은 다음 순서로 판정합니다.

1. **형식 검사**: 비정규 레코드 → `InvalidInput`
2. **`Empty` 전파**: 어느 쪽이든 `Empty`면 결과도 `Empty`
3. **정의역 검사**: 나눗셈·`sqrt`·`ln`의 `DomainError` / `PartialDomain`
4. **`Entire` 전파**: `Entire`를 흡수하되 **`Entire · 0 = 0`** (점 0과의 곱은 정확히 0)

### 1.5 관측과 3값 논리

공을 f64로 바꾸는 것은 *관측*입니다. `collapse(x, mode)`는 원본을 바꾸지 않고 다음 중 하나를 돌려줍니다.

| `Collapse` | 의미 |
|---|---|
| `Unique(v)` | 공의 양 끝점이 모드 `mode`로 반올림하면 같은 f64 `v`가 됨. 공 안의 어떤 값이 정답이어도 f64로는 `v` |
| `Ambiguous { lo, hi }` | 끝점의 반올림 결과가 다름. 바깥쪽 경계 `RD(lo) ≤ x ≤ RU(hi)` |
| `Empty` / `Entire` | 공집합 / 실수 전체 |

`RoundingMode`는 `Rne`(최근접 짝수), `Ru`(+∞ 방향), `Rd`(−∞ 방향), `Rz`(0 방향)입니다.

비교와 포함 검사는 **3값 논리** `TriBool`(`False`, `True`, `Unknown`, `EmptyInput`)을 씁니다.

```rust
use rpsi10::bigint::BigRat;
use rpsi10::{ops, TriBool};

let zero = ops::decimal("0").value.unwrap();
let e = ops::exp(&ops::decimal("-1000").value.unwrap()).value.unwrap();
assert_eq!(ops::cmp_lt(&zero, &e), TriBool::True);    // exp(−1000) > 0 증명 (f64로는 0)

let x = ops::interval(&BigRat::from_i64(1), &BigRat::from_i64(3)).value.unwrap();
let two = ops::decimal("2").value.unwrap();
assert_eq!(ops::cmp_lt(&x, &two), TriBool::Unknown);  // [1,3]과 2는 겹침
```

### 1.6 결정론적 pack

`pack(L, U)`는 정확한 유리수 구간 `[L, U]`를 감싸는 **가장 좋은** Cold 공을 고릅니다.
- 후보 중심을 세 계열(A/B/C)에서 만듭니다.
- 키 `(거리, |c|)`의 사전식 최소를 선택합니다.
- 반경은 그 중심에서 필요한 거리 `z = max(c − L, U − c)`를 위로 반올림해 인코딩합니다.

정수 연산만 쓰므로 어떤 CPU에서도 같은 레코드가 나옵니다(Theorem 1: `c − r ≤ L ≤ U ≤ c + r`). 크기만으로 결과가 정해지는 입력([§1.2 표현 범위](#12-cold-형식-235-유리수-레코드))은 지름길로 즉시 처리합니다. 예를 들어 `decimal("1e-100000")`은 `10^100000`을 만들지 않고 지수만 보고 판정합니다.

### 1.7 Hot 계층과 F₆₅ 위상

Hot 계층은 대량 연산을 위한 **인메모리 형식**입니다.

```text
값 = B((h + lo) · φ, r)        φ = 3^b0 · 5^d0  (F₆₅의 65개 대표 위상 중 하나, φ = 1이면 순수 binary64)
```

- `h`: f64 중심(위상 단위)
- `lo`: 선택적 저위 잔차(Stream C, 53비트를 넘는 정밀도)
- `r`: **절대 반경**(수와 같은 단위). 위상 인수 `φ`는 중심에만 곱하고, 반경에는 곱하지 않습니다. `HotTensor`의 FP32 레인과 sideband에 저장된 반경도 같은 절대 단위입니다(정오표 E4, 테스트 `hot::tests::radii_are_absolute_units`).
- `phase`: 0–64는 위상 번호, 65는 `Empty`, 66은 `Entire`

위상을 쓰면 `1/3`, `1/5` 같은 값을 f64 하나로 정확히 담을 수 있습니다.

```rust
use rpsi10::bigint::BigRat;
use rpsi10::hot::HotScalar;
use rpsi10::phase::{phase_factor, phase_index};

let third = BigRat::ratio(1, 3).unwrap();
let p = phase_index(-1, 0) as u8;                       // 3^-1 5^0 의 위상 번호 (= 57)
assert_eq!(phase_factor(p), third);
let h = HotScalar::from_exact(&third, &BigRat::zero(), p).unwrap();
assert_eq!((h.h(), h.radius()), (1.0, 0.0));            // 1 · (1/3), 반경 0
```

위상끼리 곱해 생긴 지수 `(b, d)`가 대표 위상이 아니면 **디오판토스 접기**로 대표 위상, 2의 거듭제곱, 정확한 보정 인수로 분해합니다(폴딩 벡터 `u1 = (8, 1)`, `u2 = (−1, 8)`, `det = 65`). 곱을 여러 번 이어 붙이는 `HotLazy`는 지수가 `±64`를 넘을 때까지 접기를 미룹니다.

```text
3^b · 5^d = 3^b0 · 5^d0 · 2^(15·k1 + 17·k2) · (32805/32768)^k1 · (390625/393216)^k2
```

### 1.8 FPU 환경 가드

하드웨어 부동소수점 빠른 경로(TwoProd/TwoSum EFT, FMA GEMM, 상향 반올림 헬퍼의 하드웨어 분기)는 다음 조건에서만 사용합니다.

- `check_fpu_env()`: 반올림 모드가 RNE이고, x86_64에서는 FTZ = DAZ = 0, aarch64에서는 FZ = 0
- TwoProd 지수 가드(Theorem 3): 두 입력이 정규수이고 `−969 ≤ exp(a) + exp(b) ≤ 970`

조건을 하나라도 어기면 결과를 정확 정수 계층(Layer 1)에서 다시 계산합니다.

FTZ/DAZ에서 비정규수를 0으로 오판하지 않도록, 0·부호 판정은 최적화기가 float 비교로 바꿀 수 없는 비트 검사로 합니다(`fpu_guard::opaque_bits`, 정오표 E11).

---

## 2. 사용 가이드 (Rust)

예제의 `.value.unwrap()`은 짧게 쓰려는 것입니다. 실제 코드에서는 `status`를 확인하십시오([§2.4](#24-오류-처리-패턴)).

### 2.1 값 만들기

| 함수 | 결과 |
|---|---|
| `ops::from_f64(x)` | f64의 정확한 공(반경 0). NaN/Inf → `InvalidInput` |
| `ops::decimal("1.25e-3")` | 십진 리터럴의 정확한 값(또는 가장 좋은 포함 공) |
| `ops::ratio(p, q)` | `p / q` (`q = 0` → `DomainError`) |
| `ops::from_rat(&BigRat)` | 유리수의 정확한(또는 가장 좋은) 공 |
| `ops::interval(&lo, &hi)` | 구간 `[lo, hi]`를 감싸는 공 |
| `pack(&lo, &hi)`, `pack::pack_point(&x)` | `interval` / `from_rat`의 저수준 형태 |
| `ColdRecord::zero()`, `empty()`, `entire()` | 특수값 |
| `ColdRecord::from_exact(&c)` | `c`가 형식에 정확히 맞으면 점 레코드, 아니면 `None` |

`BigRat`은 `BigRat::from_i64`, `ratio`, `pow2`, `pow235(a, b, d)`, `from_f64`, `from_decimal_str`로 만들고 `+ − × ÷`(`checked_div`), 비교, `to_f64(mode)`, `Display`를 지원합니다.

### 2.2 산술과 초월함수

| 함수 | 정의역 규칙 |
|---|---|
| `neg`, `abs`, `add`, `sub`, `mul` | 항상 정의 |
| `div(a, b)` | `b`가 점 0 → `DomainError`(`INVALID \| DIV_BY_ZERO`), `b`가 0을 가로지름 → `PartialDomain` |
| `sqrt(a)` | `u < 0` → `DomainError`, `l < 0 ≤ u` → `PartialDomain`. 결과는 140비트에서 바깥쪽 반올림(완전제곱은 정확) |
| `exp(a)` | 항상 정의. 단조 끝점 평가 + 엄밀한 꼬리 상계 |
| `ln(a)` | `u ≤ 0` → `DomainError`, `l ≤ 0 < u` → `PartialDomain` |
| `sin(a)`, `cos(a)` | 항상 정의. π/2 축약, 극값 포함, 테일러 꼬리 상계 |

초월함수는 `libm` 없이 **고정소수점 급수**로 계산합니다.
- 하한 계산에는 `floor`, 상한 계산에는 `ceil`을 써서 각 부분합이 정확값의 한쪽에 머물게 합니다.
- 작업 정밀도는 160비트 이상입니다.
- π는 소수부 4 414비트를 16진 상수 표(`PI_WORDS`)로 내장합니다. 이 표는 Machin 공식으로 4 480비트까지 계산한 엄밀한 구간에서 잘라 만들었습니다(66비트 여유, [§6.2](#62-검증-방법)). 4 414비트를 넘는 정밀도가 필요할 때만 Machin 공식으로 직접 계산합니다.

```rust
use rpsi10::{ops, RoundingMode};

let x = ops::decimal("1").value.unwrap();
let s = ops::sin(&x);
let rec = s.value.unwrap();
let (lo, hi) = rec.endpoints().unwrap();               // 정확한 BigRat 끝점
println!("sin(1) ∈ [{}, {}]", lo.to_f64(RoundingMode::Rd), hi.to_f64(RoundingMode::Ru));
// sin(1) ∈ [0.8414709848078965, 0.8414709848078966]   (반경 약 2^-114)
assert!(ops::precision_met_rel(&rec, 100));            // 상대 100비트 이상
```

### 2.3 정밀도 확인

| 함수 | 의미 |
|---|---|
| `rec.center()`, `rec.radius()`, `rec.endpoints()` | 정확한 `BigRat` 중심·반경·끝점(`Finite`만) |
| `ops::precision_met_abs(&rec, &tau)` | `r ≤ tau` |
| `ops::precision_met_rel(&rec, s)` | `r = 0`, 또는 `\|c\| > r`이고 `2^s · r ≤ \|c\| − r` |
| `ops::contains(&rec, &x)` | `x ∈ B` (`TriBool`) |
| `ops::cmp_lt(&a, &b)` | `a < b` (`TriBool`) |
| `ops::collapse(&rec, mode)` | f64로 관측 |

### 2.4 오류 처리 패턴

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

// 권장 패턴: status로 분기
match ops::div(&one, &around_zero) {
    out if out.is_ok() => println!("{:?}", out.value),
    out => match out.status {
        RPsiStatus::PartialDomain => { /* 분모 구간을 나눠 다시 시도 */ }
        RPsiStatus::DomainError => { /* 수학적으로 정의되지 않음 */ }
        other => panic!("unexpected: {other:?}"),
    },
}
```

### 2.5 인증 내적 (`dot_f64`)

f64 벡터의 내적을 **정확히** 계산합니다. 32항 블록마다 U9 대수 축약을 시도하고, 실패하면 Layer 1 정확 누산기로 처리한 뒤 `pack`합니다.

```rust
use rpsi10::{ops, Collapse, RoundingMode};

let a = [1e100, 1.0, -1e100];
let b = [1.0, 1.0, 1.0];
let naive: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
assert_eq!(naive, 0.0);                                         // f64: 상쇄로 1을 잃음

let out = ops::dot_f64(&a, &b);
let rec = out.value.unwrap();
assert_eq!(ops::collapse(&rec, RoundingMode::Rne), Collapse::Unique(1.0));
assert_eq!(out.diag.provenance, rpsi10::Provenance::Exact);
```

### 2.6 정확 누산기 (`ExactIntAcc`)

유한한 binary64 곱은 모두 `Q = 2^-2148`의 정수배입니다. `ExactIntAcc`는 이를 90개 림(각 48비트 + 16비트 캐리 여유)의 잉여 표현으로 더합니다.
- 16 384회 주입 동안 림 간 캐리가 필요 없습니다(`FLUSH_INTERVAL`).
- 그 뒤에는 자동으로 정규화(flush)합니다.
- `merge`는 결합적이고 비트 단위로 같은 결과를 내므로 병렬 리덕션에 쓸 수 있습니다.

```rust
use rpsi10::bigint::BigRat;
use rpsi10::{ExactIntAcc, RoundingMode};

let mut acc = ExactIntAcc::new();
acc.add_product(1e308, 1e308).unwrap();   // f64로는 inf
acc.add_product(1.0, 1.0).unwrap();
acc.add_product(-1e308, 1e308).unwrap();
assert_eq!(acc.value(), BigRat::one());   // 정확히 1 (f64로 계산하면 NaN)

let mut other = ExactIntAcc::new();
other.add_f64(0.5).unwrap();
acc.merge(&other);                        // 병렬 부분합 병합
let ball = acc.to_ball().value.unwrap();  // Cold 공으로
assert!(ball.is_point());                 // 정확한 값이므로 반경 0
println!("{:?}", acc.collapse(RoundingMode::Rne)); // Unique(1.5)
```

| 메서드 | 내용 |
|---|---|
| `add_product(x, y)`, `add_f64(x)` | 정확 주입(NaN/Inf → `Err(InvalidInput)`) |
| `add_product_phase(x, idx, y)` | F₆₅ 위상이 붙은 곱(누산기를 `3^4·5^4 = 50 625`배 스케일로 승격) |
| `add_radius(r)` | 입력 반경 기여를 상향 채널에 더함 |
| `merge(&other)`, `flush()`, `reset()` | 병합 / 정규화 / 초기화(`new()`와 구분 불가) |
| `value()`, `to_bigint()`, `enclosure()` | 정확한 값 / 정수 / 반경 포함 구간 |
| `to_ball()`, `collapse(mode)`, `abs_to_f64_up()` | Cold 공 / 관측 / `\|값\|`의 상향 f64 |

### 2.7 스트림 (Layer 2)

**`ReplayableStream`**: 원본 슬라이스에 다시 접근할 수 있을 때 씁니다.
- `O(log T)`개의 체크포인트 구간마다 빠른 EFT 요약 `(hi, lo)`와 엄밀한 오차 상계를 유지합니다.
- `collapse`에서 끝부분 상쇄로 빠른 상계가 너무 넓으면, 문제 구간만 되돌려 Layer 1로 **정확히 재생**합니다.
- 관측은 비파괴적이므로, 중간에 관측한 뒤에도 계속 진행할 수 있습니다.

**`OneShotStream`**: 데이터를 한 번만 볼 수 있을 때 씁니다.
- `new(false)`(Fast)는 인증된(넓을 수 있는) 반경을 냅니다.
- `new(true)`(Exact)는 깊은 상쇄가 예상될 때 처음부터 Layer 1을 씁니다.

```rust
use rpsi10::stream::{OneShotStream, ReplayableStream};
use rpsi10::{ops, Collapse, RPsiStatus, RoundingMode};

let n = 10_000;
let a: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1e16 + i as f64 } else { -1e16 }).collect();
let b = vec![1.0; n];

let mut s = ReplayableStream::new(&a, &b).value.unwrap();
s.advance(5_000);
let prefix = s.collapse(53).value.unwrap();          // 상대 53비트 목표로 중간 관측
assert_eq!(ops::collapse(&prefix, RoundingMode::Rne), Collapse::Unique(6_247_500.0));
s.finish_all();
let all = s.collapse(53).value.unwrap();
assert_eq!(ops::collapse(&all, RoundingMode::Rne), Collapse::Unique(24_995_000.0));

let mut one = OneShotStream::new(true);              // 깊은 상쇄 예상 → Exact 모드
for i in 0..n {
    assert_eq!(one.push(a[i], b[i]), RPsiStatus::Ok);
}
assert_eq!(ops::collapse(&one.collapse().value.unwrap(), RoundingMode::Rne), Collapse::Unique(24_995_000.0));
```

### 2.8 Hot 텐서

`HotTensor`는 64원소 블록 단위의 AoSoA 구조입니다.

| 스트림 | 내용 | 할당 |
|---|---|---|
| Stream A | 모든 원소의 f64 중심 | 항상 |
| Stream B | 블록 메타데이터: 블록 지수로 편향된 FP32 반경 레인, 위상 번호, 출처 | 비순수 블록에만, 지연 할당(`Box`) |
| Stream C | 저위 잔차 `lo` | 필요한 원소만 |
| sideband | FP32 레인에 담기지 않는 큰 반경 | 필요한 원소만 |

블록의 모든 원소가 순수 binary64 점이면 생략 비트맵에 **순수(pure)**로 표시합니다. 이때 메타데이터는 0바이트이고, `dot`은 U9 + Layer 1 빠른 경로를 탑니다. 반경은 FP32로 저장할 때 항상 **위로만** 반올림합니다(0으로 잘리지 않음).

```rust
use rpsi10::hot::{HotScalar, HotTensor};
use rpsi10::{ops, Collapse, Provenance, RPsiStatus, RoundingMode};

let xs: Vec<f64> = (0..200).map(|i| 1.0 + i as f64).collect();
let ys: Vec<f64> = (0..200).map(|i| 1.0 / (1.0 + i as f64)).collect();
let mut a = HotTensor::from_f64(&xs).value.unwrap();
let b = HotTensor::from_f64(&ys).value.unwrap();
assert_eq!(a.is_pure_block(0), Some(true));
assert_eq!(a.meta_bytes(), 0);                        // 순수 텐서: 부가 메타데이터 0 B

// 3번 원소를 공 5 ± 0.25 로 교체
let ball = HotScalar::new(5.0, 0.0, 0.25, 0, Provenance::InputDominated).unwrap();
assert_eq!(a.set(3, ball), RPsiStatus::Ok);
assert_eq!(a.is_pure_block(0), Some(false));

let d = a.dot(&b);                                    // 정확 누산 + 반경 상계 → Cold 공
match ops::collapse(&d.value.unwrap(), RoundingMode::Rne) {
    Collapse::Ambiguous { lo, hi } => println!("dot ∈ [{lo}, {hi}]"), // [200.1875, 200.3125] 부근
    other => println!("{other:?}"),
}
```

**`HotScalar`**

- 생성: `new(h, lo, r, phase, prov)`(검증, 잘못되면 `None`), `point(h)`, `from_exact(&c, &r, phase)`, `empty()`, `entire()`
- 연산: `add`, `mul`, `neg`
- 변환: `to_exact()`, `to_cold()`, `from_cold()`
- 위상 곱을 여러 번 이어 붙일 때는 `HotLazy`를 씁니다. 위상 지수를 지연시켰다가 범위를 넘을 때만 접습니다.

**뷰(view)**

| 메서드 | 용도 |
|---|---|
| `exact_point_view()` | 모든 원소가 정확한 f64 점일 때만 `Some(&[f64])`(제로 카피) |
| `candidate_view()` | 동기 후보 계산용 차용. `certify_dot(&other, h)`는 외부에서 계산한 후보 `h ≈ Σ xᵢ·yᵢ`를 받아 `\|정확값 − h\| ≤ r`인 `B(h, r)`를 돌려줌 |
| `begin_async()` | GPU/DMA 같은 비동기 장치용 **배타적** 차용. `(AsyncBorrow, FenceToken)` 반환 |

```rust
use rpsi10::hot::HotTensor;

let xs: Vec<f64> = (0..200).map(|i| 1.0 + i as f64).collect();
let ys: Vec<f64> = (0..200).map(|i| 1.0 / (1.0 + i as f64)).collect();

// (1) 외부(예: GPU)에서 계산한 근사 내적을 사후 인증
let t = HotTensor::from_f64(&xs).value.unwrap();
let candidate: f64 = xs.iter().zip(&ys).map(|(x, y)| x * y).sum();
let cert = t.candidate_view().certify_dot(&ys, candidate).value.unwrap();
println!("{} ± {:e}", cert.h(), cert.radius());       // 200 ± 9.7e-16 부근

// (2) 비동기 장치에 중심 배열을 빌려줌: 빌린 동안 텐서는 읽기·쓰기 불가(컴파일 오류)
let mut t = HotTensor::from_f64(&xs).value.unwrap();
let (borrow, token) = t.begin_async();
let device_copy = borrow.as_slice().to_vec();          // 장치로 전송했다고 가정
token.signal();                                        // 장치가 다 읽음
borrow.wait(&token).map_err(|_| ()).unwrap();          // 다른 토큰이거나 미완료면 Err
assert_eq!(device_copy.len(), 200);
```

`AsyncBorrow`를 `wait` 없이 드롭하면, 펜스가 신호될 때까지 드롭이 **기다립니다**. 장치가 읽는 도중에 텐서가 바뀌는 일은 일어날 수 없습니다.

### 2.9 GEMM

`gemm_certified(&A, &B, &opts)`는 공 행렬의 곱 `[C] = [A][B]`를 인증합니다.

- 중심은 FP64 FMA로 계산합니다(x86_64 + `std` + AVX2/FMA면 SIMD 커널).
- 반경은 행·열을 2의 거듭제곱으로 정규화한 데이터에 대해 **FP32**로 계산합니다. 근거는 Higham 상계(Theorem 6)입니다.

  ```text
  R_C ≤ (S + g|A|)(|B| + T) + |A|T + 2N·2^-1074,   g = N·u / (1 − N·u)
  ```

  모든 입력은 위로 변환하고, 합에는 `μ(N) = 1/(1 − (N+4)·u32)`를 곱합니다.
- `target_radius: Some(τ)`를 주면 반경이 `τ`를 넘는 원소의 중심을 정확 재계산합니다. 타일 단위 조기 종료 가드가 불필요한 재계산을 건너뜁니다.
- 오버플로한 원소는 목표 반경과 무관하게 항상 정확 재계산합니다. 그래도 표현할 수 없으면 정규형 `Entire` `(+0.0, +∞)`가 됩니다. `BallMatrix::valid()`는 이 쌍을 입력으로 받습니다.
- FPU 가드 실패, `std` 없음, `N ≥ 2^22`이면 모든 원소를 Layer 1 정확 경로로 계산합니다(`GemmPath::ExactOnly`).

```rust
use rpsi10::gemm::{gemm_certified, BallMatrix, GemmOptions, GemmPath};

// 행 우선(row-major). A의 (0,1) 원소만 반경 1e-12
let a = BallMatrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0], vec![0.0, 1e-12, 0.0, 0.0]).unwrap();
let b = BallMatrix::from_points(2, 2, vec![0.5, -1.0, 0.25, 2.0]).unwrap();

let (c, report) = gemm_certified(&a, &b, &GemmOptions::default()).value.unwrap();
let (c00, r00) = c.at(0, 0);
println!("C[0][0] = {c00} ± {r00:e}");               // 1 ± 2.5e-13
assert_eq!(report.path, GemmPath::Layer0);

let opts = GemmOptions { target_radius: Some(0.0), ..Default::default() };
let (_, report) = gemm_certified(&a, &b, &opts).value.unwrap();
assert_eq!(report.elements_recomputed, 4);           // 반경 > 0인 원소의 중심을 정확 재계산
```

| `GemmOptions` 필드 | 기본값 | 의미 |
|---|---|---|
| `target_radius` | `None` | 원소별 목표 반경. 넘으면 중심을 정확 재계산 |
| `tile` | 32 | 조기 종료 가드의 출력 타일 변 길이 |
| `allow_simd` | `true` | AVX2/FMA 중심 커널 허용 |

`GemmReport`는 `path`(`Layer0`/`ExactOnly`), `simd`, `tiles_total`, `tiles_skipped`, `elements_recomputed`를 알려 줍니다.

### 2.10 솔버

#### Krawczyk 선형계 검증

`krawczyk_solve(&A, n, &b)`(행 우선 `n × n`)는 근사 해 `x̃`와 공통 성분별 반경 `d ≥ ‖x* − x̃‖∞`를 증명합니다.
- 근사 역행렬 `Y`에 대해 `q ≥ ‖I − YA‖∞`이고 `q < 1`이면 `A`는 정칙이고, `‖x* − x̃‖∞ ≤ ‖Y(b − Ax̃)‖∞ / (1 − q)`입니다.
- `I − YA`와 `b − Ax̃`는 Layer 1에서 **정확히** 계산하고, 마지막 노름만 위로 반올림합니다.
- 실패하면 `Inconclusive`와 함께 `(q_bound, residual_norm, suggested_bits)` 진단을 돌려줍니다.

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
assert_eq!(singular.outcome.status, RPsiStatus::Inconclusive); // 거짓이 아니라 "증명 못 함"
```

#### 희소 SPD 인증

`certify_spd(&A, alpha)`는 대칭 행렬에 대해 **`λ_min(A) > α`**를 증명합니다. `certify_spd_ball(&C, &R, alpha)`는 `|A − C| ≤ R`인 **모든** 대칭 `A`에 대해 같은 것을 증명합니다.
- 방식은 Rump 방식의 사후 Cholesky입니다. `C − βI ≈ LLᵀ`를 envelope(프로파일) 저장으로 분해하고, 잔차 `E = (C − βI) − LLᵀ`를 정확히 계산합니다.
- `‖E‖∞ + ‖R‖∞ < β − α`가 성립하면 인증됩니다(Weyl 부등식 + Perron–Frobenius).
- 행렬은 하삼각 `(i, j, v)`(`i ≥ j`) 목록으로 주고, 최대 크기는 `SPD_MAX_N = 2048`입니다.

> **주의:** 인증되는 명제는 "SPD"가 아니라 **`λ_min > α`**입니다. `alpha: None`이면 α를 자동 제안합니다(추정 고유값의 절반 정도). 부정부호 행렬에서는 음수 α가 제안되어 `Ok`가 나올 수 있습니다. 양의 정부호를 증명하려면 **`Some(0.0)`을 주거나, 결과의 `alpha ≥ 0`을 확인**하십시오.

```rust
use rpsi10::solver::{certify_spd, SparseSym};
use rpsi10::RPsiStatus;

// 삼중대각 tridiag(−1, 2, −1), n = 100 (λ_min ≈ 9.67e-4)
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
assert!(cert.alpha > 0.0);                           // λ_min > 4.8e-4 > 0 → SPD 증명
println!("{cert:?}");

let pd = certify_spd(&m, Some(0.0));                 // "λ_min > 0"을 직접 요청
assert_eq!(pd.status, RPsiStatus::Ok);

let mut indefinite = m.clone();
indefinite.lower[0].2 = -2.0;
assert_eq!(certify_spd(&indefinite, Some(0.0)).status, RPsiStatus::Inconclusive);
```

`SpdCertificate`의 필드는 다음과 같습니다.
- `alpha`: 인증된 하계
- `estimate`: 중심 행렬 `λ_min`의 f64 추정(휴리스틱)
- `gershgorin_lower`: 아래로 반올림한 Gershgorin 하계
- `radius_norm`: `‖R‖∞`의 상계
- `residual_norm`: `‖E‖∞`의 상계

두 솔버 모두 FPU 환경 검사에 실패하면 `Unsupported`를 반환합니다. 입력 오류(`InvalidInput`, `ResourceLimit`)는 그보다 먼저 판정하므로 플랫폼과 관계없이 같은 상태가 나옵니다.

`solver::OpTicks`는 결정론적 논리 비용 예산(`words(a) · words(b)`) 도구입니다. 같은 입력이면 항상 같은 지점에서 `ResourceLimit`으로 멈춥니다.

### 2.11 복소수

`ComplexBall { re, im }`은 직사각형 복소 공입니다. `mul`은 정확한 끝점에서 직접식 `re = ac − bd`, `im = ad + bc`를 계산합니다. 각 변수가 성분마다 한 번씩만 나타나므로 직사각형 입력에 대해 **최적 폭**을 얻고, `pack`도 2회면 됩니다. 3-곱 가우스–카라추바 형태는 비교용으로 `mul_karatsuba`에 남아 있습니다(최대 2배 넓음).

```rust
use rpsi10::bigint::BigRat;
use rpsi10::{pack, ComplexBall};

let x = pack(&BigRat::ratio(1, 2).unwrap(), &BigRat::ratio(3, 2).unwrap()).value.unwrap(); // [0.5, 1.5]
let z = ComplexBall::new(x, x);
let sq = z.mul(&z).value.unwrap();
let (lo, hi) = sq.re.endpoints().unwrap();
assert_eq!((lo, hi), (BigRat::from_i64(-2), BigRat::from_i64(2)));   // 직접식: [−2, 2]
let k = z.mul_karatsuba(&z).value.unwrap();
let (klo, khi) = k.re.endpoints().unwrap();
assert_eq!((klo, khi), (BigRat::from_i64(-4), BigRat::from_i64(4))); // 카라추바: [−4, 4]
```

`DiskBall { c_re, c_im, r }`은 회전 불변인 원판 형태입니다(`mul`, `add`, `normalize`, `to_rect`, `contains`). `ComplexBall::to_disk()`로 변환합니다.

## 3. 직렬화 형식

### 3.1 레코드

`ColdRecord::to_bytes` / `from_bytes`: 32바이트, 리틀 엔디언.

| 오프셋 | 크기 | 필드 |
|---|---|---|
| 0 | 1 | `kind` (0 Finite, 1 Empty, 2 Entire) |
| 1 | 1 | `sign` |
| 2 | 2 | `a` (i16) |
| 4 | 2 | `b` (i16) |
| 6 | 2 | `d` (i16) |
| 8 | 16 | `n_abs` (u128) |
| 24 | 2 | `t` (i16) |
| 26 | 4 | `h` (u32) |
| 30 | 2 | 0 (예약) |

`Empty`/`Entire`는 0번 바이트만 쓰고 나머지 31바이트는 0입니다. `from_bytes`는 엄격합니다. 비정규 바이트 패턴은 모두 `InvalidInput`입니다.

### 3.2 RPS10 프레임

`encode_frame` / `decode_frame`.

| 오프셋 | 크기 | 필드 |
|---|---|---|
| 0 | 4 | 매직 `"RPSX"` |
| 4 | 1 | 버전 `10` |
| 5 | 1 | 모드: 0 `RawBall`(필수). 1 `SubAnchorGray`, 3 `SymTile`은 선택이며 디코드 시 `Unsupported` |
| 6 | 2 | 레코드 수 (u16, 최대 127) |
| 8 | 4 | 페이로드 길이 (u32) |
| 12 | 4 | CRC-32/ISO-HDLC (헤더 0–11바이트 + 페이로드) |
| 16 | 16 | 0 (예약) |
| 32 | 32·k | 레코드 |

프레임 최대 크기는 4 096바이트입니다. 인코더는 항상 모드 0을 씁니다. 디코드는 **원자적**입니다. 헤더, 정확한 총 길이, CRC, 모든 레코드의 정규성을 통과해야만 결과를 돌려줍니다.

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
assert_eq!(decode_frame(&corrupted).status, RPsiStatus::InvalidInput); // CRC 불일치
```

---

## 4. no_std 환경

```toml
[dependencies]
rpsi10 = { git = "https://github.com/limjs245/R_Psi", default-features = false }
```

- `alloc`이 필요합니다. 전역 할당자는 사용하는 쪽에서 제공합니다.
- 하드웨어 FMA(`f64::mul_add`)가 없으므로 `fpu_guard::fma`가 `None`을 반환합니다. TwoProd EFT를 쓰는 빠른 경로는 모두 Layer 1 정확 경로로 바뀝니다. GEMM은 항상 `ExactOnly`입니다.
- 결과는 `std` 빌드와 똑같이 **건전**합니다. 다만 빠른 경로가 없으므로 대량 연산이 느립니다. Cold 연산은 원래 정수 전용이므로 결과가 비트 단위로 같습니다.
- `check_fpu_env()`는 x86_64/aarch64에서 그대로 동작합니다(인라인 어셈블리). 그 밖의 아키텍처에서는 `false`이므로 솔버가 `Unsupported`를 반환합니다.
- C ABI 크레이트는 `catch_unwind` 때문에 `std`가 필요합니다.

---

## 5. 성능 상세

`cargo bench --bench core`의 측정 방식은 다음과 같습니다(의존성 없는 자체 하네스).
- 각 경우를 배치당 40 ms 이상이 되도록 보정합니다.
- 7개 배치의 **중앙값**을 단위(항, 곱셈-덧셈, 연산, 호출)당 시간으로 보고합니다.
- 하이브리드 CPU(성능 코어 + 저전력 코어)에서는 운영체제가 벤치마크를 저전력 코어로 옮길 수 있습니다. 그러면 정수 연산 위주 경로가 3배 이상 느려집니다(측정 예: Layer 1이 8 → 27 ns/항, f64 단순 합은 0.47 → 0.59 ns/항). 아래 수치는 프로세스를 성능 코어(CPU 0–3)에 고정해 측정했습니다. Windows에서는 `cmd /c start /affinity F /b /wait <벤치 실행 파일> --bench`처럼 고정할 수 있습니다.

아래 수치의 측정 환경은 다음과 같습니다. 기기와 컴파일러 버전에 따라 달라집니다.

| 항목 | 값 |
|---|---|
| CPU | Intel Core Ultra 5 226V (AVX2/FMA, `simd = true`) |
| OS | Windows 11 |
| 컴파일러 | rustc 1.100.1, 타깃 `x86_64-pc-windows-msvc` |
| 프로필 | `bench` (`opt-level = 3`) |

**내적 (N = 4096)**

| 경로 | 잘 조건화된 데이터 | 상쇄가 심한 데이터(지수 ±300) | U9 블록 중심화 | U9 인접 상쇄 | 같은 크기 쌍 `a·b − a·b` |
|---|---|---|---|---|---|
| f64 단순 합(기준, 인증 없음) | 0.48 ns/항 | 0.46 ns/항 | — | — | — |
| Layer 1 `ExactIntAcc::add_product` | 7.88 ns/항 | — | 7.52 ns/항 | 7.72 ns/항 | 8.62 ns/항 |
| Layer 0.5+1 `u9::dot_into` | 6.93 ns/항 | 7.76 ns/항 | **2.97 ns/항** | **5.68 ns/항** | 8.88 ns/항 |
| `ops::dot_f64`(정확 `pack` 포함) | 9.23 ns/항 | 11.0 ns/항 | — | — | — |
| `HotTensor::dot`(순수 블록) | 8.40 ns/항 | — | — | — | — |

U9 열의 입력은 다음과 같습니다(명세 §3.6의 두 패턴과 그 경계).
- **블록 중심화:** 32항 블록의 인수가 공통값에서 2^20 ulp 이내입니다(커널은 2^24 ulp 미만을 받음). 블록 하나를 정수 한 번으로 축약해 한 번만 주입합니다.
- **인접 상쇄:** `a·b − nextUp(a)·b`처럼 |x|가 정확히 1 ulp 차이 나는 쌍입니다. 두 곱을 정수 하나로 줄여 한 번만 주입합니다.
- **같은 크기 쌍:** `a·b − a·b`는 인접 상쇄 패턴이 아닙니다(|x| 차이 0). |y|가 같아 쌍 검사까지는 가지만 거절되므로, U9이 가장 손해를 보는 경우입니다(Layer 1 대비 약 +3%).

패턴이 없는 블록은 |y| 비트 비교로 먼저 걸러 32개 곱을 순서대로 바로 주입합니다. 그래서 일반 데이터에서도 U9 경로가 Layer 1 단독 루프보다 느리지 않습니다.

**GEMM**

| 크기 | f64 단순 3중 루프 | `gemm_certified`(점) | `gemm_certified`(공, `r = 1e-12·\|c\|`) |
|---|---|---|---|
| 64×64·64×64 | 0.65 ns/madd | 0.71 ns/madd (1.1×) | 0.81 ns/madd (1.3×) |
| 128×128·128×128 | 0.65 ns/madd | 0.65 ns/madd (1.0×) | 0.90 ns/madd (1.4×) |
| 256×256·256×256 | 0.63 ns/madd | 0.47 ns/madd (0.7×) | 0.44 ns/madd (0.7×) |

비교 대상은 단순한 스칼라 3중 루프입니다(BLAS가 아님). 인증 GEMM은 중심을 AVX2 4열 커널로, 반경을 FP32 8레인 커널로 계산하므로 이 기준보다 빠를 수 있습니다.

**Cold 스칼라 연산과 솔버**

| 연산 | 시간 |
|---|---|
| `pack(1/7)` | 4.0 µs |
| `ops::add(0.1, 0.2)`(정확한 점) | 29 ns |
| `ops::mul(0.1, 1/7 ± r)` | 7.7 µs |
| `ops::exp(0.5)` | 13 µs |
| `ops::sin(1)` | 32 µs |
| `encode_frame` / `decode_frame`(CRC + 정규성 검사) | 64 / 64 ns/레코드 |
| `krawczyk_solve`, n = 32 | 0.23 ms |
| `certify_spd`, 삼중대각 n = 200 | 52 µs |

**비트 동일한 최적화**

위 수치에 반영된 최적화는 모두 결과(값, 상태, 진단)를 비트 단위로 바꾸지 않습니다. 근거는 다음 세 가지입니다.
- 같은 정확값을 올바르게 반올림하면 결과는 하나뿐입니다. 누산기의 활성 창 처리, 256비트 소구간 내적, 지수 필드 재작성 스케일링이 여기에 해당합니다.
- 같은 정수 연산을 다른 저장 방식으로 수행합니다. 고정 용량(1 024비트) 자연수로 계산하는 `exp`/`sin`/`cos` 급수, π 표의 앞쪽 워드만 읽기가 여기에 해당합니다.
- 원소마다 연산 순서를 그대로 유지한 채 열 방향으로 벡터화합니다. GEMM 중심·반경 커널이 여기에 해당합니다.

정확한 점끼리의 덧셈·뺄셈·곱셈은 결과가 표현 가능하면 `pack`을 거치지 않고 정규 레코드를 직접 만듭니다. `pack`의 13후보 창은 닫힌 형태로 고릅니다. 내적의 상쇄 판정은 binary64 합과 엄밀한 오차 한계로 먼저 결정하고, 판정이 안 될 때만 정확 계산으로 넘어갑니다.

**극단 입력** (리뷰 M4 조치 후 release에서 측정, 이번 최적화 전 값)

| 입력 | 시간 |
|---|---|
| `decimal("1e-100000")`, `decimal("1e100000")` | 약 0.2 µs (크기만으로 판정) |
| `decimal("1e-6000")` / `decimal("1e6000")` | 3.7 ms / 2.2 ms |
| `exp(-14000)` | 0.14 ms |
| `sin(1e300)` | 0.72 ms |

**성능 팁**

- 대량 데이터는 Cold 스칼라 연산을 반복하지 말고 `dot_f64`, `HotTensor::dot`, `gemm_certified`, 스트림을 쓰십시오. Cold 연산은 한 번마다 정확 유리수 계산과 `pack`을 거칩니다.
- `HotTensor`는 순수 블록이 많을수록 빠릅니다. 반경이 없는 원소는 `HotScalar::point`로 넣으십시오.
- GEMM의 `target_radius`는 필요한 원소만 정확 재계산합니다. `Some(0.0)`은 반경이 0이 아닌 모든 원소의 중심을 정확하게 만듭니다.
- 큰 인자의 `sin`/`cos`는 π 축약에 인자의 지수(크기의 로그)만큼 추가 정밀도가 필요해 느려집니다(`sin(1e300)`은 약 1 000비트 추가).

---

## 6. 검증과 테스트

### 6.1 테스트 스위트

| 위치 | 개수 | 내용 |
|---|---|---|
| `src/**` 단위 테스트 | 74 (no_std 71) | 모듈별 정리(theorem)와 경계 사례, 구 구현과의 비트 동일성 대조, 무작위 대조 |
| [`tests/spec_tests.rs`](../../tests/spec_tests.rs) | 8 | 명세 §9 필수 적합성 테스트 T1–T8 |
| [`tests/review_regressions.rs`](../../tests/review_regressions.rs) | 9 | 코드 리뷰 지적 사항의 회귀 테스트(H1, H2, M1–M4, L13). FTZ/DAZ를 실제로 켜고 검사하는 테스트 포함 |
| `capi/src/lib.rs` | 5 | ABI 레이아웃, null 포인터, 크기 조회, 오류 경로, ABI 버전 |

**명세 적합성 테스트 T1–T8**

| ID | 검사 내용 |
|---|---|
| T1 | FMA 반례 `a = b = (1 + 2^-52)·2^-511`. 하드웨어 EFT는 `2^-1126` 잔차를 잃고, 가드가 이를 거부하며, Layer 1이 정확값을 복원 |
| T2 | `pack` 극단값 `3^3000 + 1`, `1/(5^2000 + 1)` |
| T3 | 십진 상쇄 `1e16 + 0.1 + 0.2 − 1e16 = 3/10` 정확 |
| T4 | `1/7` 포함 |
| T5 | 와이어 CRC(십진 0.1, 1레코드 프레임) |
| T6 | U9 음수 경계 `a1 = −1.0`, `a2 = next_up(−1.0)` |
| T7 | 90 림 한계: `(M,M), (M,−M), (η,η), (1,1)`의 24개 순열 |
| T8 | 상태 기계(6상태)와 특수값 우선순위 |

### 6.2 검증 방법

- **구 구현과 비트 동일:** `pack`은 명세를 그대로 옮긴 참조 구현(`pack::reference`, 테스트 전용)과 무작위 300건 + 경계 사례에서 비트 단위로 같습니다.
- **독립 계산과 대조:**
  - Lehmer gcd ↔ 유클리드 호제법
  - 내장 π 표(소수부 4 414비트) ↔ Machin 공식으로 4 480비트까지 계산한 구간. 66비트 여유는 구간의 양 끝이 표의 마지막 비트에서 같은 값으로 잘림을 확인하기 위한 것입니다
  - 누산기의 `abs_to_f64_up` ↔ `BigRat` 경로(400건)
  - `add_up`/`mul_up` ↔ `BigRat` 정확값(4 000건, 비정규수 위주)
- **빠른 경로 ↔ 일반 경로(비트 동일):**
  - 누산기 곱 주입 ↔ 일반 주입(4만 건, 림·비트맵·카운터 전체 비교)
  - 창 기반 `to_bigint` ↔ 림 합
  - 256비트 소구간 내적 ↔ `ExactIntAcc`(4 000건)
  - 점 `add`/`sub`/`mul` ↔ `pack` 경로(3 000쌍)
  - 내적 상쇄 판정 ↔ 정확 규칙
  - GEMM AVX2 커널 ↔ 스칼라 커널
  - 스케일링 지름길 ↔ 방향 반올림(지수 경계)
  - `pack` 닫힌 형태 ↔ 13후보 순회
  - `center()` ↔ 일반 유리수 곱
  - `exp`/`sin`/`cos` 고정 용량 경로 ↔ `BigInt` 경로
  - π 표 앞 워드 ↔ 전체 표
  - U9 블록 중심화·인접 상쇄 판정 ↔ 정의(정리 5, 명세 §3.6)와 정확 합(한계값 `2^24 − 1`/`2^24` ulp, 이진 구간 경계, 비정규수 포함)
  - `u9::dot_into` ↔ Layer 1 단독 루프
- **FPU 환경 테스트:** x86_64에서 MXCSR에 FTZ|DAZ를 실제로 켜고 상향 헬퍼가 상계를 유지하는지 확인합니다. 단언은 MXCSR을 복원한 뒤에 합니다.
- **CI:** [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)
  - stable과 MSRV 1.88 × Linux·Windows·macOS(aarch64)
  - i686, no_std, clippy, rustdoc
  - Miri(C ABI 크레이트)
- **정적 분석:** [CodeQL](../../.github/workflows/codeql.yml)이 Rust 코드와 GitHub Actions 워크플로를 분석합니다.

### 6.3 실행

```sh
cargo test --workspace --release
cargo test --workspace            # debug, 약 2분
cargo test --no-default-features --lib
```
