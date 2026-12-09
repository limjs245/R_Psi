# 보안 정책 (Security Policy)

## 지원 버전

| 버전 | 보안 수정 |
|---|---|
| 10.0.x (`main` 최신) | ✅ |
| 그 이전 | ❌ |

보안 수정은 `main` 브랜치의 최신 버전에만 반영합니다. 이 크레이트는 crates.io에 배포하지 않습니다(`publish = false`).

## 취약점 보고

**공개 이슈, 풀 리퀘스트, 토론에 취약점을 쓰지 마세요.** GitHub의 비공개 취약점 보고를 이용해 주세요.

1. 이 저장소의 [Security 탭](https://github.com/limjs245/R_Psi/security)으로 갑니다.
2. **Report a vulnerability**를 누릅니다.

보고서에 다음을 적어 주시면 확인이 빨라집니다.

- 영향을 받는 API(Rust 함수 또는 C 진입점)와 커밋
- 재현 입력과 실행 방법(가능하면 최소 예제)
- 기대한 결과와 실제 결과
- 플랫폼: OS, CPU 아키텍처, Rust 버전, `std` 기능 사용 여부
- 예상되는 영향

## 범위

다음은 보안 문제로 다룹니다.

- **메모리 안전성:** C ABI(`rpsi10-capi`)나 `unsafe` 코드(인라인 어셈블리, AVX2 커널, 원시 포인터 처리)에서 생기는 정의되지 않은 동작, 범위 밖 읽기·쓰기
- **신뢰할 수 없는 입력:** `decode_frame`, `ColdRecord::from_bytes`, `BigRat::from_decimal_str`, C 진입점에 들어간 입력으로 생기는 패닉, C 경계를 넘는 패닉, 과도한 메모리·시간 사용
- **포함성(soundness) 위반:** 반환된 공이나 구간이 참값을 포함하지 않는 경우. 이 라이브러리의 핵심 보장이고, 인증 결과를 믿고 쓰는 쪽의 판단을 그르칠 수 있으므로 비공개 보고를 권합니다.

다음은 문서화된 동작이라 범위 밖입니다([README §8](README.md#8-제한-사항과-주의점)).

- 실행 시간이 입력 값에 따라 달라지는 것(상수 시간이 아니며 암호용으로 설계되지 않음)
- FTZ/DAZ나 RNE가 아닌 반올림 모드에서 빠른 경로가 꺼지거나 솔버가 `Unsupported`를 반환하는 것
- `Inconclusive` 결과와 성능 저하
- 호출자의 범위 밖 슬라이스 인덱싱처럼 Rust의 일반 규칙에 따른 패닉

## 처리 절차

- 개인이 관리하는 프로젝트라 응답 기한을 보장하지는 않습니다. 보고를 받으면 확인하는 대로 답합니다.
- 확인된 취약점은 수정한 뒤 GitHub Security Advisory로 공개합니다. 원하시면 보고자를 함께 밝힙니다.

## English summary

Please do not report security vulnerabilities through public issues, pull requests or discussions. Use GitHub's private vulnerability reporting instead: open this repository's [Security tab](https://github.com/limjs245/R_Psi/security) and click **Report a vulnerability**. Only the latest version on `main` receives fixes.

In scope: memory safety in the C ABI and `unsafe` code; panics, panics across the C boundary, or excessive memory/time on untrusted input (`decode_frame`, `ColdRecord::from_bytes`, `BigRat::from_decimal_str`, C entry points); and soundness violations, where a returned enclosure does not contain the true value. Out of scope: documented behavior such as non-constant-time execution and fast paths being disabled under FTZ/DAZ.

This is a personally maintained project, so no response time is guaranteed. Confirmed issues are fixed and then disclosed through a GitHub Security Advisory.
