# rpsi10 코드 리뷰 — R_Psi v10.0 Rust 구현

- **대상:** `rpsi10` 크레이트 전체. `src/` 16개 파일(약 6,500줄)과 `tests/`, `benches/`.
- **방법:**
  1. 전 모듈을 정독했습니다.
  2. 의심 지점은 별도 probe 크레이트(경로 의존성, release 빌드)로 직접 재현했습니다.
- **기준:** 구현이 내세우는 다섯 가지 전역 불변식([src/lib.rs](src/lib.rs) 5–19행: 포함성, 결정론, 공개 API 무패닉, fast-math 금지, 정규 0)과 명세 정합성, 성능, 유지보수성입니다.
- **리뷰 시점 상태:**
  - std: 단위 49개와 명세 T1–T8이 통과합니다.
  - no_std: 단위 48개가 통과합니다.
  - clippy(std)는 경고가 없습니다.
- **조치 후 상태(2026-12-09):** [§9 조치 현황](#9-조치-현황-2026-12-09) 참조. 단위 60 + 명세 8 + 리뷰 회귀 9 + capi 5개 통과, no_std 단위 58개 통과, clippy(std·no_std)·rustdoc 경고 0.

표기:
- ✅ 재현: probe로 실제 동작을 확인한 항목입니다.
- 📖 판독: 코드 분석으로 확인한 항목입니다.

---

## 0. 요약

수학적 핵심은 견고합니다. 다음 경로에서 포함성 위반은 찾지 못했습니다.
- 결정론적 `pack`
- 90-림 정확 누산기
- TwoProd 가드
- 고정소수점 초월함수
- SPD/Krawczyk 증명 경로

문제는 주로 그 바깥에서 나왔습니다.
- 조기 종료·폴백 같은 **경로 분기 로직**
- 공개 필드와 safe FFI 같은 **API 경계**
- **입력 크기에 비례하는 비용**

| ID | 심각도 | 제목 | 위치 | 확인 |
|---|---|---|---|---|
| H1 | 🔴 높음 | GEMM 타일 조기 종료가 오버플로 원소를 재계산하지 않음. 목표 반경을 주면 결과가 오히려 Entire/inf로 나빠짐 | `gemm.rs:371-379` | ✅ |
| H2 | 🔴 높음 | 공개 필드로 불변식 우회 가능. 무음 오답(반경 0.5 → 0)과 공개 API 패닉 발생 | `hot.rs`, `acc.rs` 구조체 정의, `hot.rs:239` | ✅ |
| H3 | 🔴 높음 | raw 포인터를 역참조하는 **safe** `pub extern "C" fn`. safe Rust에서 UB 유발 가능 | `ffi.rs:9-11` 외 전 진입점 | 📖 |
| M1 | 🟠 중간 | `HotLazy`가 Stream-C 잔차(`lo ≠ 0`) 피연산자를 만나면 체인 전체가 Entire로 붕괴 | `hot.rs:331-347` | ✅ |
| M2 | 🟠 중간 | FTZ/DAZ에서 건전하지 않은 상향 헬퍼(`add_up`/`mul_up`)가 환경 검사 없이 쓰이는 경로가 있음 | `acc.rs:228-263`, `hot.rs:747` 등 | 📖 |
| M3 | 🟠 중간 | 복소 곱(Gauss–Karatsuba)이 Cold 계층에서 직접식보다 **2배 넓고 3배 느림** | `ops.rs:435-451` | ✅ |
| M4 | 🟠 중간 | 짧은 입력으로 0.1–0.8초 지연 유발 가능(FFI 경유 DoS 표면) | `bigint.rs:1084-1088`, `pack.rs`, `transc.rs` | ✅ |
| M5 | 🟠 중간 | 솔버 비용 구조: 원소마다 누산기 생성과 BigRat 변환, SPD 밀집 저장과 O(n³) 추정 | `solver.rs:161-201, 246-333, 387-407` | 📖 |
| M6 | 🟠 중간 | `CandidateView`/`FenceToken`이 "펜스 완료 전 해제 불가"를 강제하지 못함 | `hot.rs:689-813` | 📖 |
| L1–L16 | 🟡 낮음 | 오버플로 가능 덧셈, MSRV 미선언, 중복 분기, 이중 평가 등 | §4 | 📖/✅ |

---

## 1. 잘된 점

- **증명과 코드가 붙어 있습니다.** 각 모듈 머리 주석에 정리(Theorem 1–6)와 가정이 적혀 있습니다. 예: SPD의 Weyl + Perron–Frobenius, Higham 상수, FP32 반경의 μ(N). 그래서 리뷰어가 코드와 증명을 줄 단위로 대조할 수 있습니다.
- **명세 버그를 숨기지 않고 정오표(E1–E7)로 문서화했습니다.** 각 항목마다 재현 테스트가 있습니다(예: `merge_flushes_before_limb_overflow`).
- **Cold 경로가 순수 정수 연산이라 결정론적입니다.**
  - `pack`
  - `ops`
  - 초월함수(고정소수점 directed 반올림 + 명시적 꼬리항)

  libm이나 FPU 상태에 의존하지 않습니다.
- **빠른 경로마다 정확 경로로 폴백합니다.**
  - TwoProd 지수 가드 + `check_fpu_env()`
  - 가드가 실패하면 Layer 1 정확 경로로 갑니다.

  no_std에서도 건전하게 동작합니다(테스트 48개 통과).
- **위험한 상수 처리가 의도적입니다.** NaN이 모든 인증 비교에서 실패하도록 `!(x < y)` 패턴을 일관되게 쓰고, `black_box`로 TwoProd 상수 접힘을 차단합니다.
- **unsafe가 최소화되어 있습니다.**
  - unsafe는 FFI, `stmxcsr`/`mrs`, AVX2 커널뿐입니다.
  - 모두 `// SAFETY:` 주석이 있고 `#![deny(unsafe_op_in_unsafe_fn)]`이 걸려 있습니다.
- **의존성 0과 자체 벤치 하네스**로 재현 가능한 성능 측정이 가능합니다.

---

## 2. 🔴 높음

### H1. GEMM 타일 조기 종료가 오버플로 원소를 방치함 ✅

**위치:** [src/gemm.rs:371-379](src/gemm.rs#L371)

```rust
let all_inf = need.iter().all(|&(i, j)| !out_r[i * p + j].is_finite());
if !all_inf && min_lb > target {
    report.tiles_skipped += 1; // a valid wide ball is already certified
    continue;
}
```

`need`에는 두 종류의 원소가 섞입니다.
- `out_r > target`인 원소
- FP32/FMA 경로에서 **오버플로한** 원소(`out_r = inf`, 중심은 `±inf` 또는 NaN)

**모두** inf가 아니면 타일 전체를 건너뛰므로, 섞여 있던 inf 원소가 재계산되지 않고 남습니다. 주석의 "a valid wide ball is already certified"는 inf 원소에는 거짓입니다.

**재현 (P1'):** A = `[[1e308 ± 1e300, 1e308]]`, B = `[[10, 1e-10], [-10, 0]]`.

| 옵션 | 중심 | 반경 | 진단 |
|---|---|---|---|
| `target_radius: None` | `[0.0, 1e298]` | `[1e301, 1.00000045e290]` | 정상 |
| `target_radius: Some(1.0)` | `[inf, 1e298]` | `[inf, 1.00000045e290]` | `tiles_skipped: 1`, `RangeWidened` |

- 정확한 값은 `1e309 - 1e309 = 0`입니다. 목표 반경을 주면 결과가 오히려 Entire로 퇴화합니다.
- 이 출력을 다시 `gemm_certified`에 넣으면 **`InvalidInput`**이 됩니다. `BallMatrix::valid()`([gemm.rs:53-55](src/gemm.rs#L53))가 inf 반경과 비유한 중심을 거부하기 때문입니다.

**같이 고칠 것:** 문서([gemm.rs:29](src/gemm.rs#L29))는 "`radius[i] = +inf` encodes an Entire element"라고 하지만, `valid()`는 이를 거부합니다. 출력 표현과 입력 검증이 불일치합니다.

**수정안:**
```rust
// 비유한 원소는 항상 정확 재계산하고, 조기 종료는 유한 반경 원소에만 적용
let (inf_elems, over): (Vec<_>, Vec<_>) =
    need.into_iter().partition(|&(i, j)| !out_r[i * p + j].is_finite());
let skip_over = !over.is_empty() && min_lb_over > target; // min_lb도 `over`에서만 계산
for (i, j) in inf_elems.into_iter().chain(if skip_over { vec![] } else { over }) { /* exact_element */ }
```
- Entire 표현은 둘 중 하나로 통일합니다.
  - (a) `valid()`가 `radius == +inf`(중심 0)를 허용하고 전파합니다.
  - (b) 출력에 inf를 절대 남기지 않습니다.
- 회귀 테스트: 위 P1' 입력에서 target 유무와 관계없이 중심 0과 유한 반경, 재입력 `Ok`를 확인합니다.

### H2. 공개 필드로 불변식 우회 — 무음 오답과 패닉 ✅

다음 필드가 전부 `pub`입니다. 이 라이브러리의 핵심 약속(포함성)이 필드 값의 일관성에 달려 있는데도 그렇습니다.
- `HotTensor`의 `pure_f64_bitmap`, `stream_b`, `stream_c`, `sideband_r`
- `ExactIntAcc`의 `limbs`, `pending_ops`, `active_*`
- `HotScalar`의 `phase`, `r`

**재현 (P5), 무음 오답:**
```rust
t.set(0, HotScalar { h: 1.0, lo: 0.0, r: 0.5, phase: 0, .. });
t.dot(&ones)               // 반경 1/2  (정상)
t.pure_f64_bitmap[0] = u64::MAX;
t.dot(&ones)               // 반경 0    ← 포함성 위반, 오류 없이 반환
```
원인은 두 경로가 서로 다른 신호를 본다는 점입니다.
- `dot`은 비트맵만 보고 순수 블록으로 처리합니다([hot.rs:713](src/hot.rs#L713)).
- `get`은 `stream_b`를 봅니다.

**재현 (P2), 패닉:** `HotScalar { phase: 100, .. }.mul(&x)`가 `PHASE_TABLE[self.phase]` 인덱스 범위 초과로 **패닉**합니다([hot.rs:239](src/hot.rs#L239)). 이는 lib.rs 불변식 3("No panics across the public API")에 위배됩니다.
- `is_empty`/`is_entire`는 65와 66만 검사합니다. 그래서 67–255는 유한 경로로 들어갑니다.
- `add`는 패닉 대신 phase 100인 쓰레기 값을 조용히 반환합니다(`to_exact()`가 `None`).

`ExactIntAcc`도 마찬가지입니다. 사용자가 `pending_ops = 0`으로 되돌리면 flush 예산이 깨집니다. 그러면 release 빌드에서 `i64` 림이 조용히 랩어라운드해 정확합이 틀어집니다.

**수정안:** API를 동결하기 전에 하는 것이 좋습니다(호환성을 깨는 변경이기 때문).
- 필드를 `pub(crate)`로 바꾸고 읽기 전용 접근자를 제공합니다(`stream_a() -> &[f64]`, `limbs() -> &[i64; 90]` 등).
- `#[repr(C, align(64))]` 레이아웃은 필드 가시성과 무관하게 유지됩니다.
- `HotScalar::new(h, lo, r, phase, prov) -> Option<Self>` 검증 생성자를 추가합니다.
- `mul`/`add` 첫 줄에 `if !self.valid() || !o.valid() { return HotScalar::entire(); }`를 넣고, 인덱싱은 `.get()`으로 바꿉니다.
- 같은 맥락에서 `BallMatrix::at`이나 `HotTensor::is_pure_block`의 범위 밖 인덱스 패닉은 슬라이스 관례로 볼 수 있습니다. 대신 lib.rs 불변식 3의 문구를 "데이터 오류는 상태로 보고하고, 인덱스 전제 위반은 슬라이스처럼 패닉"으로 정확히 고칠 것을 권합니다.

### H3. safe `extern "C" fn`이 raw 포인터를 역참조함 📖

**위치:** [src/ffi.rs:9-11](src/ffi.rs#L9)과 모든 `#[no_mangle] pub extern "C" fn`

```rust
#![allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn rpsi10_add(a: *const RPsi10Val, ...) -> u8 { ... read_unaligned(a) ... }
```
- 크레이트가 `rlib`로도 배포됩니다. 그래서 safe Rust 코드가 `rpsi10_add(0x1 as *const _, ...)`처럼 null이 아닌 댕글링 포인터를 `unsafe` 없이 넘길 수 있고, 그 즉시 UB가 됩니다.
- null 검사는 이를 막지 못합니다. clippy 경고는 `allow`로 꺼 두었습니다.
- C 사용자에게는 영향이 없지만, Rust 관점에서는 불건전(unsound) API입니다.

**수정안:**
- `pub unsafe extern "C" fn`으로 바꾸고 각 함수에 `/// # Safety` 계약을 적습니다.
- C ABI와 심볼, `include/rpsi10.h`는 **바뀌지 않습니다.**
- `allow` 줄은 삭제합니다.
- Rust 명세 §8의 예시 시그니처가 safe `pub extern "C" fn`이므로 정오표 E8로 기록합니다(§7).

---

## 3. 🟠 중간

### M1. `HotLazy`가 `lo ≠ 0` 피연산자에서 Entire로 붕괴 ✅

**위치:** [src/hot.rs:331-347](src/hot.rs#L331)

```rust
pub fn from_scalar(s: &HotScalar) -> Option<HotLazy> {
    if !s.is_finite() || s.lo != 0.0 { return None; }   // ← lo ≠ 0이면 None
...
let ol = match HotLazy::from_scalar(o) { Some(x) => x, None => { self.entire = true; return; } };
```

`HotScalar::from_exact`와 `from_cold`는 113비트 Cold 가수를 `h + lo` double-double로 보존합니다. 그래서 `lo ≠ 0`은 흔합니다.

**재현 (P3):** `s = from_exact(1 + 2⁻⁶⁰)`는 `h=1`, `lo≈8.67e-19`가 됩니다.
- `HotLazy(3).mul_assign(&s)`는 **`entire = true`**가 됩니다.
- 같은 입력으로 `HotScalar::mul`을 하면 유한하고 정확한 결과가 나옵니다.

건전성 문제는 아니지만, 지연 곱 체인이 아무 신호 없이 무한 구간으로 퇴화합니다.

**수정안:** `lo`를 절대 반경에 흡수합니다. 건전하며 정밀도는 53비트 이하로만 잃습니다.
```rust
let r = if s.lo == 0.0 { s.r } else { add_up(s.r, mul_up(s.lo.abs(), phi_up(s.phase))) };
```
단, 이 수정은 M2(FPU 상태 독립 헬퍼)가 먼저 되어 있어야 어디서 호출해도 안전합니다.

### M2. FTZ/DAZ 환경에서 상향 헬퍼가 상계가 아님 📖

`up(x) = next_up(x)` 자체는 모든 IEEE 반올림 모드에서 상계가 됩니다(RD/RZ 포함). 문제는 FTZ/DAZ입니다.

- `mul_up(a, b)`: 결과가 서브노멀 범위이면 FTZ가 0으로 플러시합니다. 그러면 `up(0) = 2⁻¹⁰⁷⁴`이 되어 정확값(예: 2⁻¹⁰³⁰)보다 **작습니다.**
- `add_up(a, b)`: 예를 들어 `a = 2⁻¹⁰⁰⁰`, `b`가 서브노멀(> ulp(a))이면 DAZ가 `b`를 0으로 읽습니다. 그러면 `up(a) = a + 2⁻¹⁰⁵²`인데, 이는 `a + b`보다 **작습니다.**

대부분의 호출부는 `check_fpu_env()`를 먼저 통과합니다. 예외는 다음과 같습니다.
- 반경 채널을 쓰는 [acc.rs:228-232](src/acc.rs#L228) `add_radius`와 [acc.rs:261-263](src/acc.rs#L261) `merge`
- [hot.rs:747](src/hot.rs#L747) `HotTensor::dot`의 반경 누적
- `stream.rs`의 collapse 경로

`-ffast-math`로 빌드된 공유 라이브러리가 로드 시 MXCSR의 FTZ/DAZ를 켜는 사례(crtfastmath)가 알려져 있습니다. 따라서 "사용자가 FPU를 건드리지 않는다"는 가정은 약합니다.

**수정안:** 헬퍼 자체를 FPU 상태와 무관하게 만듭니다. 분기 하나로 충분합니다.
- `add_up`: 피연산자가 음이 아닌 정규수이면 합도 정규수입니다. 따라서 **어느 한쪽이 서브노멀일 때만** 정수 경로를 씁니다(`decompose_f64` + `round_scaled_to_f64(Ru)`).
- `mul_up`: `exp_of(a) + exp_of(b) < -1021`이면 정수 경로를 씁니다.
- 이렇게 하면 FPU 환경 검사는 RNE에 의존하는 EFT(TwoProd/TwoSum)에만 남습니다.
- 테스트는 x86_64에서 `ldmxcsr`로 FTZ|DAZ를 켠 뒤 위 반례를 넣어 검증합니다(§5).

### M3. 복소 곱 Gauss–Karatsuba가 Cold 계층에서 손해 ✅

**위치:** [src/ops.rs:435-451](src/ops.rs#L435)

**재현 (P6):** `x = [0.5,1.5] + i[0.5,1.5]`로 `x·x`를 계산했습니다.

| 방식 | 실수부 | 시간 |
|---|---|---|
| Karatsuba(현재) | `[-4, 4]` | 88 µs |
| 직접식 `ac − bd` | `[-2, 2]` | 28 µs |

- Karatsuba의 `k1 − k3 = c(a+b) − b(c+d)`에서 `cb`와 `bc` 항이 구간 연산으로는 상쇄되지 않습니다(의존성 문제). 그래서 폭이 2배가 됩니다.
- Cold 연산은 "정확 유리수 + 연산마다 `pack` 1회" 구조입니다. 곱셈 1회를 아껴도 `pack`이 6회에서 8회로 늘어 오히려 느립니다.

**수정안:**
- 실수부와 허수부를 각각 **정확 끝점에서 한 번에** 계산하고 `pack`을 1회씩만 합니다.
- `ac − bd`와 `ad + bc`는 각 곱이 서로 다른 변수 쌍이라, 직사각형 입력에 대해 **정확한 hull**이 나옵니다(최적 폭).
- `pack`은 8회에서 2회로 줄어듭니다.
- 명세((S) §6 항목 2)가 3-곱셈을 지정하므로 정오표 E9로 남기고, Karatsuba는 Hot 경로 전용으로 한정합니다(§7).

### M4. 입력 크기에 비례하는 지연 (FFI DoS 표면) ✅

probe 측정치(release, 1회 예열 후 1회, 노이즈 있음):

| 입력 | 결과 | 시간 |
|---|---|---|
| `decimal("1e1000")` | Finite | 77 µs |
| `decimal("1e10000")` | Entire | 32 ms |
| `decimal("1e30000")` | Entire | 130 ms |
| `decimal("1e-30000")` | Finite | **533 ms** |
| `decimal("1e100000")` | Entire | **773 ms** |
| `exp(-14000)` | Finite | 101 ms |
| `sin(1e300)` | Finite | 6.3 ms |
| `sin(2^4090)` | Finite | 105 ms |

`rpsi10_from_decimal`은 4096바이트까지 받습니다. 따라서 **9바이트 입력으로 0.8초**를 쓸 수 있습니다. 원인은 다음과 같습니다.

1. **모든 `BigRat` 연산이 학교식 Euclid gcd로 정규화합니다**([bigint.rs:474-493](src/bigint.rs#L474)).
   - 거듭제곱 2 지름길은 있습니다.
   - 33만 비트 분모에서는 gcd 한 번이 수십–수백 ms입니다.
2. **`from_decimal_str`([bigint.rs:1084-1088](src/bigint.rs#L1084))이 `BigRat::new(n, 10^k)`로 범용 gcd를 호출합니다.** 분모가 `2^k·5^k`로 알려져 있으므로, `remove_factor(2)`와 `remove_factor(5)`만 하면 충분합니다.
3. **`pack`의 후보 탐색([pack.rs:105-175](src/pack.rs#L105))이 위상마다 `checked_div`, `mul_pow2`, 13개 거리 계산을 모두 정규화된 BigRat으로 합니다.**

**수정안 (효과가 큰 순서):**
- (a) `from_decimal_str`의 2·5 인수 제거.
- (b) `pack` 내부를 정규화되지 않은 `(num, den)` 정수 연산으로 바꿉니다.
  - 같은 위상의 후보는 `g`를 공유합니다. 그래서 `|num·2^-a − j·den|` 정수 비교로 충분합니다.
  - 13개 후보 중 사전식 최소는 `round(ratio)` 근방 1–2개뿐이므로 나머지는 조기 배제할 수 있습니다.
- (c) gcd를 Lehmer 또는 이진 gcd로 교체합니다.
- (d) Cold 표현 범위(대략 `2^±20211`)를 확실히 벗어나는 입력은 크기만 보고 미리 분류합니다. 단, `pack` 결과와 비트 단위로 같아야 하므로 **Entire로 확정되는 쪽에만** 적용합니다.
- (e) 솔버에만 있는 `OpTicks` 예산을 Cold API에도 선택적으로 노출합니다.

### M5. 솔버 비용 구조 📖

- **Krawczyk와 SPD 잔차**는 행렬 원소마다 다음을 반복합니다([solver.rs:161-201](src/solver.rs#L161), [387-407](src/solver.rs#L387)).
  - 새 `ExactIntAcc`를 만듭니다(720 B 0-초기화).
  - `value()`를 부릅니다. 90-림 `to_bigint`, 그다음 `BigRat::mul_pow2`, 그다음 `to_f64`를 거칩니다.

  n=32 Krawczyk가 약 12 ms인 것은 곱셈 주입이 아니라 이 **n²회의 BigRat 변환**이 지배하기 때문입니다.
  - 제안 1: `ExactIntAcc::reset()`을 둡니다. 활성 비트맵으로 쓰인 림만 0으로 만듭니다.
  - 제안 2: `abs_to_f64_up()`을 둡니다. flush한 뒤 최상위 비0 림 2–3개와 sticky 비트로 바로 RU 반올림합니다.

  추정 5–20배 단축입니다. `gemm::exact_element`와 `stream`에도 같은 이득이 있습니다.
- **SPD 저장 구조:** API는 희소(`SparseSym`)지만 내부는 밀집 n×n입니다.
  - 밀집 배열 `m`, `rad`, `seen`, `l`을 둡니다.
  - λ_min **추정 전용**으로 O(n³) `approx_inverse`를 돌립니다([solver.rs:319-333](src/solver.rs#L319)).

  `SPD_MAX_N = 2048`이면 밀집 배열 6개(약 170 MB)와 약 10¹⁰ flop이 증명이 아닌 휴리스틱에 쓰입니다.
  - 제안: 추정은 envelope Cholesky 성공 여부로 β를 이분 탐색하는 방식(인증에 쓰는 분해를 재사용)으로 바꿉니다.
  - 저장은 envelope/profile 형식으로 바꿉니다.

### M6. `CandidateView`/`FenceToken`이 고정(pinning)을 강제하지 못함 📖

**위치:** [src/hot.rs:689-813](src/hot.rs#L689)

`release(fence)`가 미완료 펜스에 대해 `Err(view)`를 돌려주는 설계입니다. 하지만 이 보장은 권고 수준에 그칩니다.
- 사용자가 `drop(view)`하면 빌림이 끝나고 텐서를 변경할 수 있습니다. 그동안 장치(GPU/DMA)는 이미 받은 raw 포인터로 계속 읽습니다. `Drop` 구현이 없습니다.
- `release`의 `Result`에 `#[must_use]`가 없어 결과를 무시해도 경고가 나오지 않습니다.
- `FenceToken`은 epoch 숫자로만 뷰와 연결됩니다. 그래서 같은 epoch의 다른 토큰으로도 해제됩니다.
- `certify_dot`의 epoch 비교는 사실상 항상 참입니다. `&` 빌림이 살아 있으면 `set`(`&mut`)을 호출할 수 없기 때문입니다.

**제안:**
- `begin_async(&mut self) -> AsyncBorrow<'_>`로 바꿔 배타 빌림을 잡습니다.
- `AsyncBorrow::wait(self, &FenceToken)`로만 해제되게 합니다.
- `Drop`에서 미완료 펜스를 감지하면 `debug_assert!`를 걸고, release에서는 스핀 대기 또는 abort로 처리합니다.
- 토큰마다 고유 ID를 둡니다.

---

## 4. 🟡 낮음 / 정리 항목

| ID | 위치 | 내용 | 제안 |
|---|---|---|---|
| L1 | [cold.rs:317](src/cold.rs#L317) | `FRAME_HEADER_BYTES + payload_len`. `payload_len`은 `u32`에서 온 `usize`라, 32비트 타깃에서 debug 빌드면 오버플로 패닉(release는 랩어라운드되지만 길이 비교로 거부되어 무해) | `checked_add` 사용 |
| L2 | `Cargo.toml` | MSRV 미선언. `as_chunks`(1.88), `f64::next_up`(1.86), `is_multiple_of`(1.87) 사용 | `rust-version = "1.88"` 추가 |
| L3 | [ops/transc.rs:407-409](src/ops/transc.rs#L407) | 점 입력(`l == u`)도 `trig_point`를 두 번 평가. `sin_iv`도 끝점마다 급수를 따로 돌림. `exp`/`ln`도 같음([ops.rs:312](src/ops.rs#L312), [332](src/ops.rs#L332)) | `l == u` 지름길. A/B 쌍 방식으로 하한·상한을 한 번에 계산 |
| L4 | [ops/transc.rs:297-306](src/ops/transc.rs#L297) | `pi_bounds`를 호출마다 Machin 급수로 재계산. 180비트에서 약 40 µs로 sin(1)의 15–30%. 4,270비트까지 필요 | π를 약 4,400비트 16진 상수로 내장하고 필요한 정밀도로 directed 절단. 결정론 유지, 의존성 0 |
| L5 | [hot.rs:700-702](src/hot.rs#L700) | `dot`의 `any_empty`가 비순수 블록이 하나라도 있으면 **모든 원소**에 `get()`을 호출 | 블록별 "특수 상태 개수" 카운터를 `set`에서 유지 |
| L6 | [hot.rs:730-734](src/hot.rs#L730) | 비순수 블록의 위상 0 원소도 `add_product_phase`로 가서 누산기를 승격(promote). 이후 순수 블록까지 136비트 주입 | 두 위상이 모두 0이면 `add_product` 사용 |
| L7 | [hot.rs:735-738](src/hot.rs#L735) | 비영 위상끼리의 곱이나 `lo ≠ 0`이면 `extra` BigRat에 원소마다 gcd 덧셈 | 결합 위상별 승격 누산기 또는 공통 분모 정수 누적 |
| L8 | [hot.rs:613-615](src/hot.rs#L613) | `block_r_exp`가 블록의 **첫** 반경으로 고정됨. 이후 2^±127 밖의 반경은 sideband로 가거나 `MIN_POSITIVE`로 부풀려짐. `has_sideband`는 리셋되지 않고 `prov_flags` 하위 4비트(flags)는 항상 0 | 블록 재지수화(rebias) 또는 문서화 |
| L9 | [bigint.rs:673-677](src/bigint.rs#L673) | `if s >= 128` 안에서 같은 조건을 다시 검사(죽은 분기) | 내부 분기 삭제 |
| L10 | [stream.rs:40-42](src/stream.rs#L40), [126](src/stream.rs#L126) | `let _ = acc.add_product(..)`로 오류 무시. 유한 입력에서는 사실상 실패하지 않지만 근거가 코드에 없음 | `debug_assert!(r.is_ok())`와 근거 주석, 또는 상태 전파 |
| L11 | [acc.rs:245](src/acc.rs#L245) | `merge`가 승격·flush가 필요 없어도 `other`를 항상 복제(720 B) | 필요할 때만 복제(`Cow`) |
| L12 | [acc.rs:285-287](src/acc.rs#L285) | `is_zero`가 비0 림이 있으면 `to_bigint()`를 수행 | flush한 복사본의 림 검사로 충분 |
| L13 | [ops.rs:103-128](src/ops.rs#L103) | `contains`, `collapse`, `precision_met_*`는 `is_canonical()`을 검사하지 않음(다른 연산은 검사). `unwrap_or_default()`가 `None`을 `(0,0)`으로 숨김 | 진입 검사 통일 |
| L14 | [ops.rs:487-500](src/ops.rs#L487) | `DiskBall::normalize`는 `pack` 실패 시 중심을 Cold 표현으로 맞추지 못한 채 `Ok`와 `RangeWidened`를 반환 | 명시적 오류 상태 또는 문서화 |
| L15 | [ffi.rs:243](src/ffi.rs#L243), [261-263](src/ffi.rs#L261) | 용량이 부족하면 `ResourceLimit`만 반환하고 필요한 크기는 `out_len`/`out_count`에 쓰지 않음. `vals == NULL`도 `InvalidInput`이 아니라 `ResourceLimit` | 필요 크기를 기록하는 C 관례(cap=0으로 크기 조회) 적용. null은 `InvalidInput` |
| L16 | [pack.rs:105-135](src/pack.rs#L105) | 위상당 13개 후보 × 최대 5위상의 BigRat 거리 계산. `pack(1/7)` 약 23–33 µs가 모든 Cold 연산의 바닥 비용 | M4-(b)와 같은 정수화 |

---

## 5. 테스트·검증 공백

현재 테스트는 명세 T1–T8과 모듈별 대표 사례를 잘 덮습니다. 다만 이번 리뷰에서 찾은 H1, H2, M1, M3은 **모두 테스트가 없는 경로**였습니다. 다음을 권합니다.

1. **회귀 테스트:**
   - H1: P1' 입력에서 target 유무 결과를 비교합니다.
   - H2: 잘못된 phase의 `HotScalar`에서 패닉이 없어야 합니다.
   - M1: `HotLazy`에 `lo ≠ 0` 피연산자를 넣어 유한한 결과를 확인합니다.
   - M3: 복소 곱의 폭을 확인합니다.
2. **속성 기반 포함성 테스트:** 무작위 공과 점에 대해 모든 `ops`/`HotScalar`/`gemm`/`stream` 결과가 BigRat 정확값을 포함하는지 확인합니다.
   - `proptest`는 **dev-dependency**로만 두면 런타임 의존성 0 정책과 충돌하지 않습니다.
   - 대안으로 자체 xorshift 루프도 가능합니다.
3. **FTZ/DAZ 모드 테스트:**
   - x86_64에서 `ldmxcsr`로 FTZ|DAZ를 켭니다.
   - 모든 빠른 경로가 거부하거나 폴백하는지, 그리고 M2 반례로 `add_up`/`mul_up`이 상계인지 확인합니다.
   - 현재 `exponent_helper` 테스트는 RNE만 단언합니다.
4. **퍼징(`cargo fuzz`):** `decode_frame`, `ColdRecord::from_bytes`, `BigRat::from_decimal_str`, FFI 진입점.
   - M4 같은 지연 입력도 타임아웃으로 잡힙니다.
5. **독립 구현과 교차 검증:** `bigint.rs` 사칙연산과 gcd, `round_scaled_to_f64`를 dev-dependency 빅넘버 라이브러리와 무작위 대조합니다.
   - 초월함수는 고정밀 기준값과 대조합니다. 지금은 항등식 검사와 libm 근사 일치만 있습니다.
6. **Miri:** FFI raw 포인터 경로와 `read_unaligned`/`write_unaligned`. AVX2 커널은 제외하고 스칼라 경로로 돌립니다.
7. **타깃 매트릭스(CI):**
   - aarch64: `check_fpu_env`의 `mrs fpcr` 분기가 현재 미검증입니다.
   - i686: 모든 빠른 경로가 꺼지는 경로이고, L1의 32비트 오버플로도 여기서 드러납니다.
   - `--no-default-features`.

---

## 6. 빌드·구성

- **cdylib과 no_std의 충돌:** `cargo clippy --no-default-features`는 cdylib에 할당자와 패닉 핸들러가 없어 실패합니다(현재 문서화로 회피 중).
  - C ABI를 별도 크레이트(`rpsi10-capi`, 워크스페이스)로 분리하는 것을 권합니다.
  - 그러면 코어 `rlib`은 순수 no_std 검사가 가능해집니다.
  - H3의 `unsafe extern`도 그 크레이트 안에 격리됩니다.
- **`[profile.release] lto = false`:** cdylib 배포본에는 `lto = "thin"`과 `codegen-units = 1`을 검토할 만합니다. TwoProd는 `black_box`로 보호되어 있어 LTO로 인한 건전성 위험은 없습니다.
- **MSRV:** L2 참조.

---

## 7. 명세 정오표 추가 제안

`SPEC_ERRATA.md`에 다음 항목을 추가할 것을 제안합니다. (→ E8–E10과 함께 E11–E13까지 반영됨, §9 참조)

| # | 위치 | 현재 명세 | 수정안 | 근거 |
|---|---|---|---|---|
| E8 | Rust 명세 §8 (`rpsi10_add` 예시) | safe `pub extern "C" fn` | `pub unsafe extern "C" fn` (C ABI 동일) | H3: safe Rust에서 댕글링 포인터로 UB |
| E9 | (S) §6 항목 2 `ComplexBall` | 3-곱 가우스–카라추바 | Cold: 정확 끝점 직접식 `ac−bd`, `ad+bc` (pack 2회). Karatsuba는 Hot 전용 | M3: 폭 2배, 시간 3배 |
| E10 | Rust 명세 §7.1 / (S) 타일별 조기 종료 가드 | "유효한 넓은 공을 즉시 반환" | 오버플로한 비유한 원소는 "유효한 넓은 공"이 아니므로 항상 정확 재계산하고, 조기 종료는 유한 반경 원소에만 적용(명세 보완) | H1 |

---

## 8. 권장 작업 순서

1. **H1, H2의 패닉 부분, M1**: 국소 수정과 회귀 테스트, 반나절 규모.
2. **M2**: `add_up`/`mul_up`의 서브노멀 정수 경로와 FTZ/DAZ 테스트.
3. **H3**: `unsafe extern "C"` 전환과 `# Safety` 문서. 가능하면 capi 크레이트로 분리합니다(§6).
4. **H2의 캡슐화**: API를 깨는 변경이므로 1.0 동결 전에 합니다.
5. **M3, M4(a)(b)**: 정밀도와 지연 개선. 체감 효과가 가장 큽니다.
6. **M5, L3, L4, L16**: 성능.
7. **§5 테스트 인프라**: 속성 테스트, 퍼징, CI 매트릭스.

---

## 9. 조치 현황 (2026-12-09)

가이드 `rpsi10 (1).md`의 4단계 계획(1: H1–H3·M1·M2, 2: 캡슐화·M6·워크스페이스 분리, 3: 성능, 4: L 항목·테스트·정오표)을 반영했습니다.
테스트 이름은 단위 테스트(모듈 경로 생략)와 [tests/review_regressions.rs](tests/review_regressions.rs)(접두어가 항목 번호)를 섞어 적었습니다.

### 9.1 항목별

| ID | 조치 | 위치 | 검증 |
|---|---|---|---|
| H1 | 비유한(오버플로) 원소는 목표 반경과 무관하게 항상 정확 재계산. 조기 종료는 유한 반경 원소에만. 표현 불가 원소는 정규형 Entire `(+0.0, +∞)`이고 `valid()`가 이를 받음 | [gemm.rs](src/gemm.rs) | `target_radius_triggers_exact_recompute`, `h1_gemm_target_radius_recomputes_overflowed_elements`, `h1_gemm_true_overflow_is_canonical_entire` |
| H2 | Hot 타입·`ExactIntAcc` 필드를 `pub(crate)`로, 접근자 추가. `is_pure_block -> Option<bool>`. 위조 값도 패닉 없이 Entire/`InvalidInput` | [hot.rs](src/hot.rs), [acc.rs](src/acc.rs) | `invalid_states_are_rejected_without_panics`, `h2_invalid_hot_values_are_rejected_without_panics` |
| H3 | C ABI를 [capi/](capi/) 크레이트(`rpsi10-capi`)로 분리. `pub unsafe extern "C" fn` + `# Safety`, 모든 진입점에 `catch_unwind` | [capi/src/lib.rs](capi/src/lib.rs) | `ffi_add_and_errors`, `ffi_null_pointers_are_invalid_input`, `abi_layout` |
| M1 | `HotLazy::from_scalar`가 잔차를 반경에 흡수: `r' = RU(r + \|lo\|·φ_up)` | [hot.rs](src/hot.rs) | `lazy_chain_absorbs_stream_c_residual`, `m1_lazy_chain_with_residual_stays_finite_and_sound` |
| M2 | 비정규·경계 피연산자는 정수 경로. **추가 발견(§9.3)**: 0/부호 판정을 최적화 장벽(`opaque_bits`) 뒤의 비트 검사로 통일 | [fpu_guard.rs](src/fpu_guard.rs) 외 | `m2_add_up_mul_up_are_tight_on_subnormals`, `m2_directed_helpers_are_sound_under_ftz_daz` |
| M3 | Cold 복소 곱을 정확 끝점 직접식으로(`pack` 2회). 카라추바는 `mul_karatsuba`로 보존 | [ops.rs](src/ops.rs) | `m3_complex_mul_direct_is_tight` |
| M4 | (a) 10진 리터럴은 지수로 크기 상하계를 먼저 구해 Entire/최소 공을 즉시 결정. (b) `pack` 후보 탐색을 정수 분수 비교로(BigRat gcd 제거). (c) Lehmer gcd | [bigint.rs](src/bigint.rs), [pack.rs](src/pack.rs) | `integer_pack_is_bit_identical_to_reference`(구 구현과 비트 동일), `decimal_parse_matches_gcd_reduction`, `lehmer_gcd_matches_euclid`, `m4_extreme_decimal_literals_are_decided_by_magnitude` |
| M5 | Krawczyk: 누산기 1개를 `reset()`으로 재사용, `abs_to_f64_up()`으로 BigRat 변환 제거. SPD: 프로파일(envelope) 저장 Cholesky, 역반복 추정(분해 1–2회) | [solver.rs](src/solver.rs), [acc.rs](src/acc.rs) | `abs_to_f64_up_matches_bigrat_path`, `reset_is_indistinguishable_from_new`, `spd_indefinite_with_negative_alpha`, `spd_dense_profile` |
| M6 | `begin_async(&mut self) -> (AsyncBorrow, FenceToken)`. `AsyncBorrow`의 `Drop`이 펜스 완료를 기다림. 빌린 동안 텐서 변경은 컴파일 오류 | [hot.rs](src/hot.rs) | `async_borrow_drop_waits_for_the_fence`, `candidate_view_rejects_nan_and_certifies` |
| L1 | `checked_add` | [cold.rs](src/cold.rs) | 기존 프레임 테스트 |
| L2 | `rust-version = "1.88"` | `Cargo.toml` | CI(로컬에 1.88 없음) |
| L3 | `l == u`면 `trig_point` 1회. `exp`/`ln`은 유지(§9.2-6) | [ops/transc.rs](src/ops/transc.rs) | 초월함수 테스트 |
| L4 | π를 4 414비트 16진 표로 내장(초과 정밀도만 Machin) | [ops/transc.rs](src/ops/transc.rs) | `pi_table_matches_machin` |
| L5 | 블록별 `special_count`로 `dot`의 특수 상태 검사 축소 | [hot.rs](src/hot.rs) | 기존 `dot` 테스트 |
| L6 | 두 위상이 0이면 `add_product`(승격 없음) | [hot.rs](src/hot.rs) | `dot_mixed_phases_and_residuals_is_exact` |
| L7 | 결합 위상별 정확 누산기(원소별 BigRat 제거) | [hot.rs](src/hot.rs) | 같음 |
| L8 | 정책 문서화(첫 반경으로 지수 결정, 범위 밖은 올림 또는 sideband). `has_sideband`는 매 `set`에서 재계산 | [hot.rs](src/hot.rs) | — |
| L9 | 죽은 분기 삭제 | [bigint.rs](src/bigint.rs) | — |
| L10 | `debug_assert!` + 실패 시 반경 `+∞`(건전한 퇴화) | [stream.rs](src/stream.rs) | — |
| L11 | 승격이 필요할 때만 `other` 복제 | [acc.rs](src/acc.rs) | `merge_of_mixed_modes_without_clone_is_exact` |
| L12 | 읽기 전용 캐리 전파로 판정 | [acc.rs](src/acc.rs) | 기존 테스트 |
| L13 | 비정규 레코드: 정밀도 술어 `false`, 3값 술어 `Unknown`, `collapse` Entire | [ops.rs](src/ops.rs) | `l13_non_canonical_records_give_no_information` |
| L14 | `normalize` 실패를 `ResourceLimit` + `OVERFLOW`로 보고 | [ops.rs](src/ops.rs) | — |
| L15 | 필요 크기 항상 기록, `buf = NULL, cap = 0` 크기 조회, null은 `InvalidInput` | [capi/src/lib.rs](capi/src/lib.rs) | `frame_size_query_reports_required_size` |
| L16 | M4(b)와 같음 | [pack.rs](src/pack.rs) | 같음 |

**§5 테스트 공백:** 1(회귀) ✅, 3(FTZ/DAZ) ✅. 2(속성)는 의존성 없이 자체 xorshift 대조로 부분 반영(`pack` 300건, 누산기 400건, `add_up`/`mul_up` 4 000건). 5(교차 검증)는 Lehmer↔Euclid, π 표↔Machin, `pack`↔구 구현으로 부분 반영. 4(퍼징)는 미착수. 6(Miri)·7(타깃 매트릭스)은 [.github/workflows/ci.yml](.github/workflows/ci.yml)에 작성했고, GitHub Actions에서 모두 통과했습니다([§9.4](#94-로컬에서-검증하지-못한-것)).

**§6 빌드:** 워크스페이스 분리 ✅(코어 `rlib`이 `--no-default-features`로 clippy 통과). `lto`는 그대로입니다.

**성능(release, 같은 기기, 결과 서명 동일):**

| 입력 | 전 | 후 |
|---|---|---|
| `decimal("1e-100000")` | 1.38 s | 0.2 µs |
| `decimal("1e-30000")` | 184 ms | 0.2 µs |
| `decimal("1e-6000")` / `("1e6000")` | 160 ms / 62 ms | 3.7 ms / 2.2 ms |
| `pack(1/7)` | 32 µs | 5.4 µs |
| `pack(1/3 + 2^-500)` | 90 µs | 9.0 µs |
| `pack(1/3 + 1e-6000)` | 41.5 ms | 2.4 ms |
| `exp(-14000)` | 60 ms | 0.14 ms |
| `sin(1e300)` / `sin(1/3)` | 3.2 ms / 182 µs | 0.72 ms / 64 µs |
| 복소 곱 | 66 µs(카라추바) | 24 µs(직접식) |

### 9.2 가이드와 다르게 처리한 부분

1. **M2 `a == 0.0` 검사:** DAZ에서는 비정규수도 `0.0`과 같다고 판정되므로 그 자체로 건전하지 않습니다. 비트 검사를 썼고, 그것도 §9.3 때문에 장벽 뒤로 옮겼습니다.
2. **M4 지름길 임계값(6100 / −9100):** 표현 범위와 맞지 않습니다. 올바른 경계는 `|x| ≥ 2^30002` → Entire, `|x| < 2^-30000` → 최소 공입니다(정오표 E13).
3. **M1 스케치의 필드 이름:** 실제 구조체와 달라 실제 필드에 맞췄습니다.
4. **FTZ/DAZ 테스트:** 스케치는 MXCSR을 켠 채 단언합니다. 실패하면 스레드에 FTZ가 남으므로 **복원한 뒤** 단언합니다.
5. **시간 단언(M4):** 기기·부하에 따라 흔들리므로 회귀 테스트는 기능만 단언하고, 시간은 벤치와 위 표로 남겼습니다.
6. **L3의 `exp`/`ln` 50% 절감:** 하한·상한 커널이 서로 다른 방향 반올림 평가라 한 번에 계산할 수 없어 유지했습니다(삼각함수의 `l == u` 지름길만 적용).
7. **`reset()` 스케치:** `phase_promoted`, `contributions` 초기화가 빠져 있어 모두 초기화하고 `new()`와 구분되지 않음을 테스트로 확인했습니다.
8. **SPD 고유값 이분법:** 약 50회 분해가 필요합니다. 역반복(1–2회 envelope 분해) + 최종 인증 분해 1회로 대체했습니다.
9. **크레이트 위치:** `crates/rpsi10-capi` 대신 `capi/`. 루트 패키지를 그대로 두어 기존 경로를 바꾸지 않기 위해서입니다.

### 9.3 새로 발견한 결함: LLVM이 비트 검사를 float 비교로 바꿈

M2 회귀 테스트(FTZ|DAZ 상태에서 `add_up`/`mul_up` 호출)가 실패했습니다. `add_up(3·2⁻¹⁰⁷⁴, 3·2⁻¹⁰⁷⁴)`이 정확값의 절반인 `3·2⁻¹⁰⁷⁴`을 반환했습니다.

- **원인:** `is_zero_bits(x) = x.to_bits() << 1 == 0`이 `ucomisd x, 0.0`으로 컴파일됩니다. LLVM은 기본 FP 환경(`denormal-fp-math=ieee`)을 가정하므로 이 변환이 합법이지만, DAZ에서는 비정규수가 0과 같다고 판정됩니다.
- **영향:** "FPU 상태와 무관"을 내세운 모든 0/부호 판정. 반경 누적(`add_radius`, `merge`), 순수 블록 판정(`r_f32 == 0`), Stream-C 잔차 보존, `Entire · 0` 판정, `canon`, `decompose_f64`.
- **수정:** `fpu_guard::opaque_bits`가 비트를 빈 `asm!` 블록(명령 0개, `pure, nomem`)에 통과시켜 최적화기가 float 비교로 되돌리지 못하게 합니다. Miri·기타 아키텍처는 `black_box`로 대체합니다. 위 판정을 모두 `is_zero_bits`/`is_nonneg_bits`/`is_pos_bits`로 바꿨고, 생성 코드에서 `testq`(정수)로 바뀐 것을 확인했습니다. 결과 서명과 벤치 수치는 변하지 않았습니다.
- **남은 범위:** `solver`와 GEMM Layer 0 같은 FP 경로는 진입 시 `check_fpu_env()`로 환경을 확인하므로 일반 비교를 그대로 둡니다.

### 9.4 로컬에서 검증하지 못한 것

리뷰 당시 로컬 환경(x86_64 Windows, 툴체인 1.100.1)에서는 아래를 돌릴 수 없었습니다. 이후 GitHub Actions CI에서 모두 통과했습니다(2026-12-10).

- MSRV 1.88 빌드: Linux·Windows·macOS에서 테스트 통과
- i686: 테스트 통과. 첫 실행에서 테스트 일부가 빠른 경로를 전제하고 있어, FPU 상태를 읽을 수 없는 플랫폼의 설계대로(GEMM `ExactOnly`, 솔버 `Unsupported`) 검사하도록 고쳤습니다. SPD 솔버는 입력 검증을 FPU 검사보다 먼저 하도록 순서를 바꿨습니다.
- aarch64(`mrs fpcr` 분기): Apple Silicon macOS에서 테스트 통과
- Miri: `rpsi10-capi` 테스트 통과
- CI 워크플로 자체: 위 작업이 모두 실제로 도는 것을 확인

---

## 부록 A. 재현 코드 (probe 발췌)

`Cargo.toml`에 `rpsi10 = { path = "…/rpsi10" }`를 넣고 release로 실행합니다. 아래 단언(assert)은 모두 **현재 코드에서 통과**합니다. 즉 결함이 그대로 재현됩니다. 수정 후에는 단언을 뒤집어 회귀 테스트로 쓰면 됩니다.

```rust
use rpsi10::gemm::{gemm_certified, BallMatrix, GemmOptions};
use rpsi10::hot::{HotLazy, HotScalar, HotTensor};
use rpsi10::*;

// H1 (P1'): target을 주면 원소 (0,0)이 inf로 남음
let a = BallMatrix::new(1, 2, vec![1e308, 1e308], vec![1e300, 0.0]).unwrap();
let b = BallMatrix::from_points(2, 2, vec![10.0, 1e-10, -10.0, 0.0]).unwrap();
let (m, rep) = gemm_certified(&a, &b, &GemmOptions { target_radius: Some(1.0), ..Default::default() }).value.unwrap();
assert!(m.center[0].is_infinite() && rep.tiles_skipped == 1);          // 현재 동작 (버그)

// H2 (P2): 공개 API 패닉 (이어지는 코드를 실행하려면 catch_unwind로 감싸거나 따로 실행)
let bad = HotScalar { h: 1.0, lo: 0.0, r: 0.0, phase: 100, prov: Provenance::Exact };
let _ = bad.mul(&HotScalar::point(2.0).unwrap());                       // index out of bounds

// H2 (P5): 비트맵 조작으로 반경 소실
let mut t = HotTensor::zeros(4);
t.set(0, HotScalar { h: 1.0, lo: 0.0, r: 0.5, phase: 0, prov: Provenance::InputDominated });
let ones = HotTensor::from_f64(&[1.0; 4]).value.unwrap();
t.pure_f64_bitmap[0] = u64::MAX;
assert_eq!(t.dot(&ones).value.unwrap().radius(), Some(BigRat::zero())); // 정확값 1 ± 0.5인데 반경 0

// M1 (P3): HotLazy 붕괴
let s = HotScalar::from_exact(&(BigRat::one() + BigRat::pow2(-60)), &BigRat::zero(), 0).unwrap();
let mut lz = HotLazy::from_scalar(&HotScalar::point(3.0).unwrap()).unwrap();
lz.mul_assign(&s);
assert!(lz.entire);                                                     // HotScalar::mul은 유한

// M4 (P4): 지연
let t0 = std::time::Instant::now();
let _ = ops::decimal("1e-30000");                                       // ≈ 0.5 s
println!("{:?}", t0.elapsed());
```

측정 환경: Windows 11, rustc 1.100.1, `--release`. 절대 시간은 시스템 부하에 따라 ±50% 정도 흔들렸습니다(예: `sin(1)`이 벤치에서 140 µs, probe에서 260–380 µs). 결론은 상대 비교(폭 2배, 시간 3배, 수백 ms 규모)에만 의존합니다.
