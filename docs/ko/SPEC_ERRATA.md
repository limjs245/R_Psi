# R_Psi v10.0 명세 정오표 (rpsi10 구현 기준)

[English](../en/SPEC_ERRATA.md) | **한국어**

구현과 검수 과정에서 확인된 명세 본문 수정 사항입니다. 각 항목은 코드와 테스트로 검증되어 있습니다.
절 번호는 `spec/r_psi_v10_0_rust.md`(Rust 명세) 기준이고, (S)는 `spec/r_psi_v10_0_standalone_specification.md`입니다. `docs/en/spec/`의 영문 번역도 절 번호가 같습니다.

| # | 위치 | 현재 명세 | 수정안 | 근거 코드 / 테스트 |
|---|---|---|---|---|
| E1 | §9 T3 | `n=3, a=-1, b=0, d=-1` | `n=1, a=-1, b=1, d=-1` (값은 같은 3/10) | `tests/spec_tests.rs` T3 |
| E2 | §5 후보군 C | `Δ = e_mag - clamp4096(e_mag)` | 원래 후보에 더해 `Δ = e_mag - clamp(e_mag, -3982, 4206)` 후보도 평가 | `src/pack.rs` `choose_center`, T2 |
| E3 | §6 `stream_b` | `Vec<Option<HotMetaBlock64>>` | `Vec<Option<Box<HotMetaBlock64>>>`, 지연 할당 | `src/hot.rs`, `side_streams_are_lazy_and_tiny_lanes_round_up` |
| E4 | §6 / (S)§1.2 Hot 반경 | 단위 미명시 | Hot 반경은 모두 **절대 단위**, 위상 인수는 중심에만 적용 | `radii_are_absolute_units`, `cross_phase_mul_add_enclose_exact_balls` |
| E5 | §7.3 `merge` | `p_self + p_other >= 16384`이면 flush | `p_self + p_other + 1 >= 16384`이면 flush, 병합 후 `pending = p_self + p_other + 1` | `src/acc.rs`, `merge_flushes_before_limb_overflow` |
| E6 | (S) 희소 SPD | 점 행렬만 기술 | 공 행렬 `[C-R, C+R]`은 `‖E‖∞ + ‖R‖∞ < β-α`로 판정 | `src/solver.rs` `certify_spd_ball` |
| E7 | §4 F₆₅ 최악 간격 | `[160/81, 2]` | `[160/81, 2]`와 `[1, 81/80]`이 1/161로 공동 최대 | `src/phase.rs` `worst_octave_gap_is_1_over_161` |
| E8 | §8 C ABI (`rpsi10_add` 예시) | safe `pub extern "C" fn`, 코어 크레이트의 `cdylib` | 별도 크레이트 `rpsi10-capi`의 `pub unsafe extern "C" fn` + `# Safety` 계약 + `catch_unwind` 방화벽. 크기 조회 관례(`buf = NULL, cap = 0`) | `capi/src/lib.rs`, `ffi_null_pointers_are_invalid_input`, `frame_size_query_reports_required_size` |
| E9 | (S) §6 항목 2 `ComplexBall` | 3-곱 가우스–카라추바 | Cold: 정확 끝점 직접식 `re = ac − bd`, `im = ad + bc` (`pack` 2회). 카라추바는 Hot 비용 모델 전용 | `src/ops.rs` `ComplexBall::mul`, `m3_complex_mul_direct_is_tight` |
| E10 | §7.1 / (S) GEMM 타일 조기 종료 | "유효한 넓은 공을 즉시 반환" | 비유한(오버플로) 원소는 항상 정확 재계산. 조기 종료는 유한 반경 원소에만. 표현 불가 원소는 정규형 Entire `(+0.0, +∞)`이고 `valid()`가 이를 입력으로 받음 | `src/gemm.rs`, `h1_gemm_*` |
| E11 | §7.1 FPU 가드 | `add_up`/`mul_up`이 FPU 상태와 무관하다고만 기술 | 비정규 피연산자·경계 곱은 정수 경로. **0/부호 판정은 최적화기가 볼 수 없는 비트 패턴으로** 해야 함(아래 상세) | `src/fpu_guard.rs` `opaque_bits`, `m2_directed_helpers_are_sound_under_ftz_daz` |
| E12 | §6 Hot 타입, §7.3 누산기 API | 공개 필드, `is_pure_block -> bool`, `begin_async(&self)` | 필드는 크레이트 전용 + 접근자. `is_pure_block -> Option<bool>`. `begin_async(&mut self) -> (AsyncBorrow, FenceToken)`(드롭 시 펜스 대기). `ExactIntAcc::reset()` | `src/hot.rs`, `src/acc.rs`, `h2_invalid_hot_values_are_rejected_without_panics` |
| E13 | §5 `pack` (보완) | 크기만으로 결정되는 경우 미기술 | `\|x\| ≥ 2^30002` → Entire, `\|x\| < 2^T_MIN` → 중심 0·`r = 2^T_MIN`. 10진 리터럴은 지수만 보고 판정 | `src/pack.rs` `pack_by_magnitude_e9`, `m4_extreme_decimal_literals_are_decided_by_magnitude` |

## 상세

**E1.** §3.1은 `gcd(|n|, 30) = 1`을 요구하므로 `n = 3`인 레코드는 디코더가 거부해야 하는 비정규 레코드입니다.

**E2.** `m = 1/(5^2000+1)`에서 `e_mag ≈ -4644`입니다. 명세식대로 `Δ = -548`만 상쇄하면
`a = clamp(-4208) = -4096`으로 잘려 113비트 가수가 모두 사라지고, 결과가 0으로 포장됩니다.
`a = ⌊log₂(|m|/S)⌋ - 112`가 범위 안에 남으려면 목표 지수가 `[-4096+112, 4096+112]` 안에 있어야 합니다.
위상 `(b*, d*)`의 정수 반올림 때문에 `log₂ S`가 목표에서 최대 ±0.8비트 어긋나므로 양쪽에 2비트 여유를 둡니다.
그래서 창은 `[-3982, 4206]`입니다. 후보는 추가만 하므로 사전식 최적 선택이 나빠지는 경우는 없습니다.

**E3.** 인라인 `Option`은 `None`이어도 블록당 456 B를 차지합니다. `Box`를 쓰면 블록당 8 B로 줄고,
지연 할당까지 하면 순수 텐서는 0 B입니다. `stream_c`도 같이 지연 할당합니다.
블록당 `Vec` 헤더 24 B도 순수 텐서에서는 0이 됩니다. `compact()`는 모든 블록이 다시 순수해지면 두 스트림을 해제합니다.

**E4.** 다음 반경은 모두 원래 수와 같은 단위의 절대 오차 상한입니다.
- `HotScalar::r`
- 디코드된 `r_f32` 레인 (`HotMetaBlock64::abs_radius_upper`)
- `sideband_r`

위상 배율 `φ = 3^b0 5^d0`은 중심에만 곱합니다. 중심이 들어가는 반경 항은 `phi_up(idx) ≥ φ`(상향)로 상계합니다.
`|x|·r_y`, TwoProd·TwoSum 오차가 여기에 해당합니다. 이렇게 하면 반경을 쓰는 쪽이 φ를 곱하지 않으므로, 곱셈을 빠뜨려 반경이 최대 50 625배 축소되는 실패가 생길 수 없습니다.
`HotLazy`는 `phi_hi ≥ 3^b 5^d`를 단계마다 상향 곱으로 유지하고, 접기에서 정확한 값으로 다시 맞춥니다.

**E5.** flush 직후 각 림은 `[0, 2^48)`이고, 주입 1회는 림을 `2^48` 미만만큼 움직입니다.
따라서 림 크기는 `(pending + 1)·2^48` 이하입니다. 두 누산기를 더하면 이 기준값 `2^48`이 하나 더 생깁니다.
명세 규칙대로면 방금 flush한(`pending = 0`) 누산기를 약 2^15번 병합할 때 `i64` 림이 넘칩니다.
테스트는 40 000번 병합으로 이 경우를 재현합니다.

**E6.** 대칭 `|A - C| ≤ R`에 대해 Weyl 부등식과 `ρ(A-C) ≤ ρ(R) ≤ ‖R‖∞`(Perron–Frobenius)를 쓰면
`λ_min(A-αI) ≥ (β-α) - ‖E‖∞ - ‖R‖∞`입니다. Gershgorin 지름길도 `c_ii - r_ii - Σ_j(|c_ij| + r_ij)`를 하향 반올림해 씁니다.
`E`는 하삼각 원소를 한 번만 정확히 계산해 두 행에 함께 더하므로 정확히 대칭입니다.
`|E_ij|`는 상향 반올림하고, 최종 비교는 정확 유리수로 합니다.

**E7.** 옥타브 역수 대칭 `2/(160/81) = 81/80` 때문에 두 구간이 같은 간격을 가집니다.

**E8.** 명세 예시의 safe `extern "C" fn`은 raw 포인터를 역참조하므로, safe Rust 호출자가 댕글링 포인터로 UB를 일으킬 수 있습니다.
C에서 보는 ABI는 `unsafe`와 무관하게 같습니다. 진입점을 별도 크레이트로 옮기면 코어 `rlib`이 `no_std + alloc`으로 깨끗하게 검사되고,
`unsafe`는 그 크레이트 안에만 남습니다. 출력 버퍼 진입점은 항상 필요한 크기를 `*out_len`/`*out_count`에 기록하고,
부족하면 `ResourceLimit`을 반환합니다. null 포인터(용량 0의 크기 조회 제외)는 `InvalidInput`입니다.

**E9.** 직접식에서는 각 성분에 변수가 한 번씩만 나타나므로, 직사각형 입력에 대해 실수부·허수부의 정확한 껍질(hull)을 얻습니다.
`[0.5, 1.5] + i[0.5, 1.5]`의 제곱에서 실수부는 직접식이 `[-2, 2]`, 카라추바가 `[-4, 4]`입니다. `pack`도 8회에서 2회로 줄어듭니다.

**E10.** 오버플로한 원소의 FP 결과(`±∞` 또는 NaN 중심)는 "유효한 넓은 공"이 아닙니다.
조기 종료 판단(`min_lb > target`)은 유한 반경 원소에만 적용해야 하고, 비유한 원소는 목표 반경과 무관하게 정확 경로로 다시 계산합니다.

**E11.** 비정규수를 정수 경로로 보내는 것만으로는 부족합니다. LLVM은 기본 FP 환경(`denormal-fp-math=ieee`)을 가정하고
`x.to_bits() << 1 == 0` 같은 비트 검사를 `x == 0.0`(`ucomisd`)으로 바꿉니다. DAZ에서는 이 비교가 모든 비정규수에 대해 참이므로,
`add_up(3·2⁻¹⁰⁷⁴, 3·2⁻¹⁰⁷⁴)`이 `3·2⁻¹⁰⁷⁴`(정확값의 절반)을 반환했습니다. 구현은 비트를 빈 `asm!` 블록(명령 0개)에 통과시켜
최적화기가 float 비교로 되돌리지 못하게 합니다. 건전성에 영향을 주는 0/부호 판정(반경 누적, 순수 블록 판정, Stream-C 잔차 보존,
`Entire · 0` 판정, `decompose_f64`)은 모두 이 헬퍼를 씁니다. 명세에는 "FPU 상태 무관"을 소스 수준의 정수 연산이 아니라
**생성 코드 수준**에서 보장해야 한다는 문장을 추가할 것을 제안합니다.

**E12.** 공개 필드가 있으면 `phase = 100` 같은 값을 직접 만들어 패닉이나 무음 오답(반경 0.5 → 0)을 낼 수 있었습니다.
불변식(`phi_hi ≥ 3^b 5^d`, 비트맵·메타데이터·사이드밴드 일관성, 누산기 캐리 예산)은 생성자와 변경 메서드로만 유지됩니다.

**E13.** 중심의 크기는 `|c| < 2^20212`, 반경은 `r < 2^(T_MAX+1) = 2^30001`이므로, `|x| ≥ 2^30002`인 값을 감싸는 유한 공은 없습니다.
반대로 `|x| < 2^T_MIN`이면 후보 중심이 모두 0으로 포장되고 반경은 최소 단위 `2^T_MIN`이 됩니다.
`1e-100000` 같은 리터럴은 이 판정에 지수만 있으면 되므로 10^100000을 만들 필요가 없습니다(1.38 s → 0.2 µs).
