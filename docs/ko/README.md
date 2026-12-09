# rpsi10 — R_Psi v10.0 인증 실수 연산 (Rust 참조 구현)

[English](../../README.md) | **한국어**

**rpsi10**은 *R_Psi v10.0: 이중 계층 공생형 인증 실수 연산 체계(Dual-Layer Symbiotic Certified Real Arithmetic)* 명세의 Rust 참조 구현입니다.

모든 수는 **공(ball)** `B(c, r) = { x : |x − c| ≤ r }`으로 다룹니다. 모든 연산은 두 결과 중 하나를 냅니다.
- 수학적으로 정확한 결과를 **반드시 포함하는** 공
- 포함을 보장할 수 없는 이유를 담은 **상태 코드**

부동소수점처럼 "대체로 맞는" 값을 내지 않습니다. 틀린 값을 조용히 돌려주는 경로도 없습니다.

```text
f64      : 0.1 + 0.2                      = 0.30000000000000004
rpsi10   : decimal("0.1") + decimal("0.2") = 정확히 3/10 (반경 0, Provenance::Exact)

f64      : 1e100·1 + 1·1 + (−1e100)·1     = 0
rpsi10   : dot_f64([1e100, 1, −1e100], [1, 1, 1]) = 정확히 1

f64      : exp(−1000)                     = 0 (언더플로)
rpsi10   : cmp_lt(0, exp(−1000))          = TriBool::True (양수임을 증명)
```

| 문서 | 내용 |
|---|---|
| **docs/ko/README.md** (이 문서) | 개요, 빠른 시작, 빌드, 아키텍처, 성능 요약, 제한 사항. 영문판은 [README.md](../../README.md) |
| [**docs/ko/GUIDE.md**](GUIDE.md) | 핵심 개념, Rust API 사용법(예제 포함), 직렬화 형식, `no_std`, 성능 상세, 검증 방법 |
| [**docs/ko/C_API.md**](C_API.md) | C ABI: 빌드·링크, 규약, 함수 목록, C 예제 |

모든 문서는 영문판(기본)과 한국어판이 있습니다. 영문 문서는 `docs/en/`(최상위의 `README.md`, `SECURITY.md` 포함)에, 한국어 문서는 같은 파일 이름으로 `docs/ko/`에 있습니다. R_Psi v10.0 명세는 원래 한국어로 작성되었습니다. `docs/ko/spec/`에 원본을 그대로 두었고, `docs/en/spec/`에 영문 번역을 두었습니다. 소스 코드 주석 일부(`cargo doc` API 문서 일부 포함)는 아직 한국어입니다.

---

## 목차

1. [특징](#1-특징)
2. [빠른 시작](#2-빠른-시작)
3. [설치와 빌드](#3-설치와-빌드)
4. [핵심 개념 요약](#4-핵심-개념-요약)
5. [아키텍처](#5-아키텍처)
6. [성능 요약](#6-성능-요약)
7. [테스트](#7-테스트)
8. [제한 사항과 주의점](#8-제한-사항과-주의점)
9. [관련 문서](#9-관련-문서)
10. [저장소 구조](#10-저장소-구조)
11. [저자와 라이선스](#11-저자와-라이선스)

---

## 1. 특징

| 특징 | 내용 |
|---|---|
| **포함성(Enclosure)** | 반환된 공은 허용되는 모든 입력에 대해 정확한 결과를 포함합니다. 보장할 수 없으면 값 없이 상태 코드만 반환합니다. |
| **결정론(Determinism)** | Cold 프로필(`ops`, `pack`, 와이어 형식)은 정수 연산만 씁니다. `libm`도 FPU 상태도 쓰지 않으므로 모든 CPU에서 **비트 단위로 같은** 결과가 나옵니다. |
| **패닉 대신 상태** | 잘못된 입력, 정의역 오류, 오버플로, 자원 초과는 모두 [`RPsiStatus`](GUIDE.md#13-결과-상태--값--진단)로 보고됩니다. 공개 API로 만들 수 있는 값은 전부 검증됩니다. |
| **fast-math 금지** | FP 재결합이나 암묵적 FMA 축약에 기대지 않습니다. 오차 없는 변환(EFT)은 FPU 환경 가드(RNE, FTZ = DAZ = 0)와 지수 가드를 통과한 뒤에만 `mul_add`를 씁니다. |
| **정규 0** | 0인 중심은 항상 `+0`입니다. `-0.0`은 어떤 뷰로도 새어 나가지 않습니다. |
| **외부 의존성 0개** | 다중 정밀 정수(`BigInt`/`BigRat`), 초월함수, CRC-32를 모두 직접 구현했습니다. |
| **`no_std + alloc`** | 코어 크레이트는 `std` 없이도 빌드됩니다. FMA가 필요한 빠른 경로는 정확 정수 경로로 자동 대체됩니다. |
| **C ABI** | 별도 크레이트 `rpsi10-capi`가 C99 헤더와 `cdylib`/`staticlib`을 제공합니다. 모든 진입점은 패닉 방화벽(`catch_unwind`) 안에서 실행됩니다. |

이 구현은 **참조 구현**입니다. 최고 속도보다 명세 정합성과 검증 가능성을 우선합니다.
- Cold 스칼라 연산은 마이크로초 단위입니다.
- 대량 연산은 Layer 0–1과 Hot 계층을 쓰면, 벡터화하지 않은 단순 f64 루프 대비 정확 내적은 약 6–24배, GEMM은 0.7–1.4배의 시간으로 인증됩니다([§6 성능 요약](#6-성능-요약)).

---

## 2. 빠른 시작

이 크레이트는 crates.io에 게시되어 있지 않습니다(`publish = false`). `Cargo.toml`에 git 의존성으로 추가합니다.

```toml
[dependencies]
rpsi10 = { git = "https://github.com/limjs245/R_Psi" }
```

저장소를 직접 클론했다면 경로 의존성(`rpsi10 = { path = "../R_Psi" }`)도 됩니다.

```rust
use rpsi10::bigint::BigRat;
use rpsi10::{ops, Collapse, RPsiStatus, RoundingMode, TriBool};

let a = ops::decimal("0.1").value.unwrap();
let b = ops::decimal("0.2").value.unwrap();

let out = ops::add(&a, &b);
assert_eq!(out.status, RPsiStatus::Ok);
let sum = out.value.unwrap();

// {2,3,5}-유리수 형식이라 0.1, 0.2, 0.3이 모두 정확히 표현됩니다
let exact = BigRat::from_decimal_str("0.3").unwrap();
assert_eq!(ops::contains(&sum, &exact), TriBool::True);
assert!(sum.is_point()); // 반경 0

match ops::collapse(&sum, RoundingMode::Rne) {
    Collapse::Unique(x) => println!("0.1 + 0.2 = {x}"), // 0.1 + 0.2 = 0.3
    Collapse::Ambiguous { lo, hi } => println!("[{lo}, {hi}] 안의 값"),
    Collapse::Empty | Collapse::Entire => unreachable!(),
}
```

세 가지를 기억하면 됩니다.

1. **모든 호출은 [`RPsiOutcome`](GUIDE.md#13-결과-상태--값--진단)을 반환합니다.** `value`는 `status == Ok`일 때만 `Some`입니다.
2. **결과는 공(`ColdRecord`)입니다.** f64가 필요하면 [`collapse`](GUIDE.md#15-관측과-3값-논리)로 *관측*합니다. 관측은 원본을 바꾸지 않습니다.
3. **비교는 3값입니다.** 공끼리의 `<`는 `True`/`False`/`Unknown`(겹침)을 돌려줍니다.

다음 단계로 볼 곳:
- 오류 처리, 초월함수, 내적, 스트림, Hot 텐서, GEMM, 솔버 예제: [docs/ko/GUIDE.md §2](GUIDE.md#2-사용-가이드-rust)
- C에서 쓰기: [docs/ko/C_API.md](C_API.md)

---

## 3. 설치와 빌드

### 3.1 요구 사항

| 항목 | 값 |
|---|---|
| Rust | **1.88 이상**(`rust-version = "1.88"`). `<[T]>::as_chunks`(1.88), `f64::next_up`(1.86), `is_multiple_of`(1.87)를 씁니다. |
| 외부 크레이트 | 없음 |
| 플랫폼 | 어디서나 빌드됩니다. FPU 환경 검사는 x86_64(MXCSR)와 aarch64(FPCR)에서 동작하고, 그 밖의 아키텍처는 항상 "검사 실패"로 간주해 정확 경로를 씁니다. AVX2 GEMM 커널은 x86_64 + `std`에서 실행 시점에 감지합니다. |

### 3.2 워크스페이스 구성

```text
R_Psi/             ← 저장소 루트 = 코어 크레이트 `rpsi10` (rlib, no_std 가능)
└── capi/          ← C ABI 크레이트 `rpsi10-capi` (cdylib + staticlib + rlib)
```

루트 `Cargo.toml`이 워크스페이스를 겸합니다(`members = [".", "capi"]`). `default-members = ["."]`이므로, 루트에서 `cargo build`를 실행하면 코어만 빌드됩니다.

### 3.3 자주 쓰는 명령

```sh
cargo build --release
cargo test --workspace --release
```

| 목적 | 명령 |
|---|---|
| 코어 빌드 | `cargo build --release` |
| 전체 테스트(코어 + C ABI) | `cargo test --workspace --release` (약 30초) |
| debug 테스트 | `cargo test --workspace` (약 2분) |
| no_std 빌드 | `cargo build --no-default-features --lib` |
| no_std 테스트 | `cargo test --no-default-features --lib` |
| C 라이브러리 빌드 | `cargo build --release -p rpsi10-capi` |
| 벤치마크 | `cargo bench --bench core` |
| 린트 | `cargo clippy --workspace --all-targets`, `cargo clippy --no-default-features --lib` |
| API 문서 | `cargo doc --workspace --no-deps --open` |

### 3.4 기능 플래그

| 플래그 | 기본 | 내용 |
|---|---|---|
| `std` | 켜짐 | 하드웨어 FMA(`f64::mul_add`), 실행 시점 CPU 기능 감지, AVX2 GEMM 커널, 스레드를 쓰는 테스트. 끄면 `no_std + alloc`이 되고, FMA에 의존하는 빠른 경로는 모두 정확 정수 계층으로 대체됩니다(항상 건전하며 더 느림). |

`no_std`로 쓰려면 `default-features = false`를 지정합니다. 자세한 동작 차이는 [docs/ko/GUIDE.md §4](GUIDE.md#4-no_std-환경)에 있습니다.

### 3.5 빌드 프로필

- `[profile.release]`는 `opt-level = 3`, `lto = false`, **`panic = "unwind"`**입니다. C ABI의 `catch_unwind` 방화벽이 동작하려면 unwind가 필요하므로 `"abort"`로 바꾸지 마십시오.
- fast-math 계열 옵션은 어디에서도 켜지 않습니다.

---

## 4. 핵심 개념 요약

자세한 설명은 [docs/ko/GUIDE.md §1](GUIDE.md#1-핵심-개념)에 있습니다.

- **Cold 레코드(32바이트):**
  - 중심은 `c = (−1)^sign · n · 2^a 3^b 5^d`(`n < 2^113`, `|a|, |b|, |d| ≤ 4096`)입니다.
  - 반경은 `r = h · 2^(t − 31)`입니다.
  - 십진 소수와 `1/3` 같은 값은 반경 0으로 정확히 표현됩니다. `1/7`은 113비트 중심과 작은 반경을 가진 공이 됩니다.
  - `|x| ≥ 2^30002`는 `Entire`, `2^-20099`보다 작은 값은 0을 중심으로 한 공이 됩니다.
- **결과 = 상태 + 값 + 진단:** 모든 호출이 `RPsiOutcome { status, value, diag }`를 반환합니다.
  - 상태는 `Ok`, `DomainError`, `PartialDomain`, `InvalidInput`, `Unsupported`, `ResourceLimit`, `Inconclusive` 7가지입니다.
  - `diag`는 반경의 원인(`Provenance`), 53비트 정밀도 충족 여부, 플래그를 담습니다.
- **특수값:** `Empty`(공집합)와 `Entire`(실수 전체)가 있습니다. 판정 순서는 형식 검사 → `Empty` 전파 → 정의역 검사 → `Entire` 전파(`Entire · 0 = 0`)입니다.
- **관측과 3값 논리:**
  - `collapse(x, mode)`는 원본을 바꾸지 않고 `Unique(v)`, `Ambiguous { lo, hi }`, `Empty`, `Entire` 중 하나를 돌려줍니다.
  - 비교·포함 검사는 `TriBool`(`True`, `False`, `Unknown`, `EmptyInput`)입니다.
- **결정론적 `pack`:** 정확한 구간 `[L, U]`를 감싸는 가장 좋은 Cold 공을 정수 연산만으로 고릅니다. 모든 Cold 연산은 "정확한 구간 계산 → `pack`"입니다.
- **Hot 계층:** 대량 연산용 인메모리 형식입니다. 값은 `B((h + lo)·φ, r)`이고, `φ = 3^b0 5^d0`은 65개 대표 위상(F₆₅) 중 하나입니다. 반경 `r`은 항상 절대 단위입니다.
- **FPU 환경 가드:** 하드웨어 빠른 경로는 RNE이고 FTZ = DAZ = 0일 때만 씁니다. 그렇지 않으면 정확 정수 경로로 다시 계산합니다.

---

## 5. 아키텍처

```text
                      ┌──────────────────────────────────────────────┐
  사용자 / C ABI ───▶ │  ops (Cold 연산)  ·  solver  ·  ComplexBall  │
                      └───────┬───────────────────────┬──────────────┘
                              │ 정확 구간 [L, U]      │ 대량 데이터
                              ▼                       ▼
            ┌──────────────────────────┐   ┌───────────────────────────────┐
  Cold      │ pack (결정론적 공 선택)  │   │ Hot: HotTensor / HotScalar    │
            │ cold (32B 레코드·프레임) │   │      phase (F₆₅ 위상, 접기)   │
            └──────────────────────────┘   └──────────────┬────────────────┘
                                                          ▼
            ┌──────────────────────────────────────────────────────────────┐
  Layer 2   │ stream: ReplayableStream / OneShotStream (비파괴 관측, 재생) │
  Layer 1   │ acc: ExactIntAcc (90 림 × 48비트 정확 정수 누산기)           │
  Layer 0.5 │ u9: 32항 대수적 블록 축약 + 2비트 예측기                     │
  Layer 0   │ fpu_guard (가드된 FMA EFT) · gemm (사후 인증 혼합 정밀 GEMM) │
            └──────────────────────────────────────────────────────────────┘
```

| 계층 | 모듈 | 역할 |
|---|---|---|
| 0 | `fpu_guard`, `gemm` | FPU 환경·지수 가드를 통과한 FMA EFT, 사후 인증 혼합 정밀 GEMM(FP64 중심 + FP32 반경) |
| 0.5 | `u9` | 32항 블록을 대수적으로 한 번에 축약(Theorem 5), 실패를 학습하는 2비트 예측기 |
| 1 | `acc` | 모든 binary64 곱이 `2^-2148`의 정수배임을 이용한 90 림 × 48비트 잉여 정확 누산기 |
| 2 | `stream` | 체크포인트(이항 카운터) 기반 재생 가능 스트림, 1회성 스트림 |
| Cold | `cold`, `pack` | 32바이트 와이어 레코드, RPS10 프레임(CRC-32), 결정론적 `pack` |
| Hot | `hot`, `phase` | 64원소 AoSoA 텐서, 생략(elision) 비트맵, F₆₅ 위상 |
| 상위 | `ops`, `ops::transc`, `solver` | 사칙연산·초월함수·복소수, Krawczyk 선형계, 희소 SPD 인증 |
| 기반 | `bigint`, `status` | 무의존 `BigInt`/`BigRat`, 상태·진단 타입 |

**언제 무엇을 쓰나**

| 상황 | 권장 API | 가이드 |
|---|---|---|
| 스칼라 몇 개를 정확하게 | `ops::*` (Cold) | [§2.1–2.4](GUIDE.md#21-값-만들기) |
| f64 벡터 내적을 정확하게 | `ops::dot_f64` | [§2.5](GUIDE.md#25-인증-내적-dot_f64) |
| 사용자 정의 정확 누산 | `ExactIntAcc` | [§2.6](GUIDE.md#26-정확-누산기-exactintacc) |
| 끝을 모르는 스트림의 합 | `stream::ReplayableStream`(원본 재접근 가능) / `OneShotStream`(불가) | [§2.7](GUIDE.md#27-스트림-layer-2) |
| 공(반경 있는 값) 벡터의 대량 내적 | `HotTensor::dot` | [§2.8](GUIDE.md#28-hot-텐서) |
| 행렬곱 | `gemm::gemm_certified` | [§2.9](GUIDE.md#29-gemm) |
| 선형계 해의 검증, 양의 정부호성 증명 | `solver::krawczyk_solve`, `solver::certify_spd` | [§2.10](GUIDE.md#210-솔버) |
| 복소수 | `ComplexBall`, `DiskBall` | [§2.11](GUIDE.md#211-복소수) |
| 저장·전송 | `ColdRecord::to_bytes`, `encode_frame` | [§3](GUIDE.md#3-직렬화-형식) |
| C/C++에서 사용 | `rpsi10-capi` | [C_API.md](C_API.md) |

---

## 6. 성능 요약

측정 환경은 Intel Core Ultra 5 226V(AVX2/FMA), Windows 11, rustc 1.100.1(`x86_64-pc-windows-msvc`)입니다. 값은 `cargo bench --bench core`로 잰 7개 배치의 중앙값이고, 프로세스를 성능 코어에 고정해 측정했습니다. 기기에 따라 달라집니다.

| 작업 | 인증 경로 | 단순 f64(인증 없음) |
|---|---|---|
| 내적 N = 4096, 잘 조건화된 데이터 (`ops::dot_f64`, 정확 `pack` 포함) | 9.2 ns/항 | 0.48 ns/항 |
| 내적 N = 4096, 상쇄가 심한 데이터 (`ops::dot_f64`) | 11.0 ns/항 | 0.46 ns/항 |
| 내적, U9 블록 중심화가 적용되는 데이터 (`u9::dot_into`) | 3.0 ns/항 | — |
| GEMM 128×128·128×128 (`gemm_certified`, 점 입력) | 0.65 ns/madd | 0.65 ns/madd |
| GEMM 256×256·256×256 (`gemm_certified`, 점 입력) | 0.47 ns/madd | 0.63 ns/madd |
| `ops::add(0.1, 0.2)` / `ops::sin(1)` | 29 ns / 32 µs | — |
| `krawczyk_solve`, n = 32 | 0.23 ms | — |

- 비교 대상인 f64 GEMM은 단순한 스칼라 3중 루프입니다(BLAS가 아님). 인증 GEMM이 더 빠르게 나오는 것은 인증 경로가 AVX2로 벡터화되어 있기 때문이고, 인증 비용이 없다는 뜻은 아닙니다.
- 성능 최적화는 모두 **결과를 비트 단위로 바꾸지 않습니다**. 빠른 경로마다 원래 경로와 같은 값을 내는지 단위 테스트로 대조합니다([docs/ko/GUIDE.md §6.2](GUIDE.md#62-검증-방법)).

계층별 내적, GEMM 크기별 수치, 프레임 인코딩, 극단 입력, 성능 팁은 [docs/ko/GUIDE.md §5](GUIDE.md#5-성능-상세)에 있습니다.

---

## 7. 테스트

```sh
cargo test --workspace --release
cargo test --no-default-features --lib
```

| 스위트 | 개수 | 내용 |
|---|---|---|
| `src/**` 단위 테스트 | 74 (no_std 71) | 모듈별 정리와 경계 사례, 구 구현과의 비트 동일성 대조, 무작위 대조 |
| [`tests/spec_tests.rs`](../../tests/spec_tests.rs) | 8 | 명세 필수 적합성 테스트 T1–T8 |
| [`tests/review_regressions.rs`](../../tests/review_regressions.rs) | 9 | 코드 리뷰 회귀 테스트(FTZ/DAZ를 실제로 켜는 테스트 포함) |
| `capi/src/lib.rs` | 5 | ABI 레이아웃, null 포인터, 크기 조회, 오류 경로, ABI 버전 |

CI([`.github/workflows/ci.yml`](../../.github/workflows/ci.yml))는 다음을 검사합니다.
- stable과 MSRV 1.88 × Linux·Windows·macOS(aarch64)
- i686, no_std, clippy, rustdoc, Miri(C ABI 크레이트)

[CodeQL](../../.github/workflows/codeql.yml)은 Rust 코드와 GitHub Actions 워크플로를 정적 분석합니다.

T1–T8의 내용과 독립 계산 대조 방법은 [docs/ko/GUIDE.md §6](GUIDE.md#6-검증과-테스트)에 있습니다.

---

## 8. 제한 사항과 주의점

- **결정론의 범위:** 비트 단위 동일성은 Cold 프로필(`ops`, `pack`, 와이어 형식)과 정확 누산 결과에 대한 보장입니다. GEMM Layer 0의 중심값은 SIMD 사용 여부에 따라 합산 순서가 달라 기기 간에 비트 단위로 같지 않을 수 있습니다. **포함성은 항상 보장**됩니다.
- **표현 범위:** `|x| ≥ 2^30002`는 `Entire`가 됩니다. `2^-20099`보다 작은 값은 0을 중심으로 한 공이 됩니다. 예: `exp(-14000) ≈ 2^-20198`은 `[-r, r]`로 나오며, 양수라는 정보는 잃습니다.
- **`Inconclusive`는 "거짓"이 아닙니다.** 주어진 방법과 정밀도로 증명하지 못했다는 뜻입니다.
- **SPD 인증의 의미:** `λ_min > α`를 증명합니다. 양의 정부호는 `alpha ≥ 0`일 때만 따라옵니다([가이드 §2.10](GUIDE.md#희소-spd-인증)).
- **FPU 환경:** 프로세스가 FTZ/DAZ나 비RNE 반올림 모드로 바뀌어 있어도 결과는 건전합니다. 대신 빠른 경로가 꺼져 느려지고, 솔버는 `Unsupported`를 반환합니다.
- **f64 입력은 정확한 값으로 해석됩니다.** `from_f64(0.1)`은 `0.1000000000000000055511151231257827…`이지 1/10이 아닙니다. 십진 값을 의도했다면 `decimal("0.1")`을 쓰십시오.
- **Hot 반경 저장:** FP32 레인에 저장되는 반경은 위로 반올림됩니다. `get(i)`로 읽은 반경은 `set`할 때보다 약간 클 수 있습니다(절대 작아지지 않음).
- **패닉:** 공개 API는 잘못된 입력에 패닉하지 않습니다. 단, 호출자의 범위 밖 슬라이스 인덱싱(예: `HotTensor::stream_a()[i]`)은 Rust의 일반 규칙대로 패닉할 수 있습니다.
- **상수 시간 아님:** 실행 시간이 입력 값에 의존합니다. 암호용으로 설계되지 않았습니다.
- **검증한 플랫폼:** 로컬 개발과 벤치마크는 x86_64 Windows 한 대에서 했습니다. MSRV 1.88 빌드(Linux·Windows·macOS), i686(빠른 경로가 모두 꺼지는 32비트), aarch64(Apple Silicon, FPCR 검사)는 [CI](../../.github/workflows/ci.yml)에서 테스트가 통과했습니다. Miri는 C ABI 크레이트(`rpsi10-capi`)의 테스트에만 돌립니다. 그 밖의 아키텍처(RISC-V, 빅엔디언 등)는 아직 테스트하지 않았습니다.
- **퍼징:** 아직 `cargo fuzz` 대상이 없습니다(`decode_frame`, `from_bytes`, `from_decimal_str`, C 진입점이 우선 후보).

---

## 9. 관련 문서

| 문서 | 내용 |
|---|---|
| [docs/ko/GUIDE.md](GUIDE.md) | 사용 가이드: 핵심 개념, Rust API 예제, 직렬화 형식, `no_std`, 성능 상세, 검증 |
| [docs/ko/C_API.md](C_API.md) | C ABI 레퍼런스 |
| [docs/ko/spec/r_psi_v10_0_standalone_specification.md](spec/r_psi_v10_0_standalone_specification.md) | R_Psi v10.0 독립 명세: 체계의 수학적 정의와 정리 |
| [docs/ko/spec/r_psi_v10_0_rust.md](spec/r_psi_v10_0_rust.md) | R_Psi v10.0 Rust 명세: 크레이트 구조, 타입, 적합성 테스트 T1–T8 |
| [docs/ko/SPEC_ERRATA.md](SPEC_ERRATA.md) | 위 두 명세의 정오표 E1–E13(구현과 테스트로 확인한 수정 사항과 근거 테스트) |
| [docs/ko/CODE_REVIEW.md](CODE_REVIEW.md) | 코드 리뷰(H1–H3, M1–M6, L1–L16)와 §9 조치 현황 |
| [docs/ko/SECURITY.md](SECURITY.md) | 보안 정책: 지원 버전, 비공개 취약점 보고 방법, 범위 |
| `cargo doc --open` | 모듈·함수 단위 API 문서와 각 정리(Theorem)의 증명 요지 |

`docs/ko/spec/`의 두 명세는 v10.0 원본 그대로이고, `docs/en/spec/`에 절 번호가 같은 영문 번역이 있습니다. 구현은 원본에 [SPEC_ERRATA.md](SPEC_ERRATA.md)의 E1–E13을 적용한 내용을 따릅니다. 둘이 다르면 정오표가 우선합니다. 코드 안의 정리 번호(Theorem 1, 3, 5, 6)와 절 번호(§)는 이 두 명세를 가리킵니다.

---

## 10. 저장소 구조

```text
R_Psi/
├── Cargo.toml              워크스페이스 + 코어 크레이트 매니페스트
├── Cargo.lock              의존성 잠금 파일(작업 공간 크레이트 둘뿐)
├── README.md               영문 README
├── SECURITY.md             보안 정책(취약점 보고, 영문)
├── LICENSE-MIT             MIT 라이선스 전문
├── LICENSE-APACHE          Apache License 2.0 전문
├── .github/workflows/
│   ├── ci.yml              CI 매트릭스(테스트, i686, 린트, Miri)
│   └── codeql.yml          CodeQL 정적 분석
├── .gitignore              빌드 산출물(target/), 프로파일링 출력, 로컬 설정 제외
├── docs/
│   ├── en/                 영문 문서(기본): ko/와 같은 구성(README.md, SECURITY.md는 최상위에)
│   │   └── spec/           R_Psi v10.0 명세의 영문 번역
│   └── ko/                 한국어 문서
│       ├── README.md       이 문서(한국어 README)
│       ├── SECURITY.md     보안 정책
│       ├── GUIDE.md        사용 가이드
│       ├── C_API.md        C ABI 레퍼런스
│       ├── SPEC_ERRATA.md  명세 정오표 E1–E13
│       ├── CODE_REVIEW.md  코드 리뷰와 조치 현황
│       └── spec/           R_Psi v10.0 명세 원본 (독립 명세, Rust 명세)과 저자·라이선스 안내
├── src/
│   ├── lib.rs              크레이트 문서, 전역 불변식, 재수출
│   ├── status.rs           RPsiStatus, Provenance, DiagInfo, RPsiOutcome, Collapse 등
│   ├── bigint.rs           BigInt / BigRat, 십진 파서, 방향 반올림 변환
│   ├── cold.rs             ColdRecord(32B), 정규성 검사, RPS10 프레임, CRC-32
│   ├── pack.rs             결정론적 pack
│   ├── ops.rs              Cold 연산, 관측, 술어, dot_f64, ComplexBall, DiskBall
│   ├── ops/transc.rs       고정소수점 초월함수 커널과 π 표
│   ├── fpu_guard.rs        FPU 환경 검사, TwoProd/TwoSum, 상향 반올림 헬퍼
│   ├── acc.rs              Layer 1 ExactIntAcc
│   ├── u9.rs               Layer 0.5 U9 블록 축약 + 예측기
│   ├── stream.rs           Layer 2 ReplayableStream / OneShotStream
│   ├── gemm.rs             Layer 0 인증 GEMM (AVX2 커널 포함)
│   ├── phase.rs            F₆₅ 위상표, 디오판토스 접기
│   ├── hot.rs              HotScalar, HotLazy, HotTensor, 뷰, 비동기 차용
│   └── solver.rs           Krawczyk, 희소 SPD 인증, OpTicks
├── tests/
│   ├── spec_tests.rs       명세 T1–T8
│   └── review_regressions.rs   리뷰 회귀 테스트
├── benches/
│   └── core.rs             무의존 벤치마크 하네스
└── capi/
    ├── Cargo.toml          rpsi10-capi (cdylib + staticlib + rlib)
    ├── include/rpsi10.h    C99 헤더
    └── src/lib.rs          unsafe extern "C" 진입점, catch_unwind 방화벽
```

---

## 11. 저자와 라이선스

### 저자

- **저작권자:** limjs245
- **R_Psi v10.0 체계 구상:** limjs245, Google Gemini
- **Rust 구현:** Claude(Anthropic)가 limjs245의 요청과 검토에 따라 작성했습니다.

Google Gemini와 Claude는 AI 도구로 참여했으며 저작권자가 아닙니다.

### 라이선스

저장소 전체(코드, 문서, [`docs/ko/spec/`](spec/)의 명세 원본과 [`docs/en/spec/`](../en/spec/)의 영문 번역 포함)는 다음 둘 중 하나를 선택해 사용할 수 있습니다(`MIT OR Apache-2.0`).

- MIT 라이선스: [LICENSE-MIT](../../LICENSE-MIT)
- Apache License 2.0: [LICENSE-APACHE](../../LICENSE-APACHE)

별도로 밝히지 않는 한, 이 저장소에 포함되도록 의도적으로 제출된 기여는 Apache-2.0 라이선스의 정의에 따라 추가 조건 없이 위와 같은 이중 라이선스로 제공됩니다.
