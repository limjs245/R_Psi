# rpsi10 C API

[English](../en/C_API.md) | **한국어**

C ABI는 별도 크레이트 [`capi/`](../../capi/)(`rpsi10-capi`)에 있습니다. 헤더는 [`capi/include/rpsi10.h`](../../capi/include/rpsi10.h)입니다.
- 이 크레이트는 코어 크레이트 `rpsi10`을 감싸는 얇은 층입니다.
- 숫자의 의미(공, 상태 코드, 관측)는 [사용 가이드 §1](GUIDE.md#1-핵심-개념)과 같습니다.

## 목차

1. [빌드와 링크](#1-빌드와-링크)
2. [규약](#2-규약)
3. [함수 목록](#3-함수-목록)
4. [C 예제](#4-c-예제)
5. [컴파일과 실행](#5-컴파일과-실행)

## 1. 빌드와 링크

```sh
cargo build --release -p rpsi10-capi
```

`target/release/`에 다음 파일이 생깁니다.

| 플랫폼 | 동적 라이브러리 | 정적 라이브러리 |
|---|---|---|
| Windows (MSVC) | `rpsi10_capi.dll` + 가져오기 라이브러리 `rpsi10_capi.dll.lib` | `rpsi10_capi.lib` |
| Linux | `librpsi10_capi.so` | `librpsi10_capi.a` |
| macOS | `librpsi10_capi.dylib` | `librpsi10_capi.a` |

정적 링크하면 Rust 표준 라이브러리가 쓰는 시스템 라이브러리도 함께 링크해야 합니다. 목록은 다음 명령으로 확인합니다.

```sh
cargo rustc --release -p rpsi10-capi --lib --crate-type staticlib -- --print native-static-libs
```

Windows MSVC에서 출력되는 예: `kernel32.lib ntdll.lib userenv.lib ws2_32.lib dbghelp.lib synchronization.lib /defaultlib:msvcrt`

릴리스 프로필은 `panic = "unwind"`입니다. [§2](#2-규약)의 패닉 방화벽이 이 설정에 의존하므로 `"abort"`로 바꾸지 마십시오.

## 2. 규약

- 모든 함수는 `rpsi10_status_t`(`uint8_t`, [가이드 §1.3](GUIDE.md#13-결과-상태--값--진단)의 `RPsiStatus` 번호와 같음)를 반환하고, 결과는 출력 포인터로 씁니다.
- `rpsi10_val_t`는 32바이트 Cold 와이어 레코드와 **바이트 단위로 같습니다**. 정렬 요구가 없습니다(`rpsi10_dot_f64`의 `double` 배열만 자연 정렬).
- `out`이 `NULL`이면 `RPSI10_INVALID_INPUT`입니다. `diag`는 모든 함수에서 `NULL`이어도 됩니다.
- 입력 레코드도 엄격히 검사합니다. 비정규 바이트는 `RPSI10_INVALID_INPUT`입니다.
- **출력 버퍼 크기 조회(`snprintf` 방식):** 버퍼가 작으면 필요한 크기(인코드는 바이트 수, 디코드는 레코드 수)를 `*out_len` / `*out_count`에 쓰고 `RPSI10_RESOURCE_LIMIT`을 반환합니다. 디코드는 이때 레코드를 하나도 쓰지 않습니다. `buf = NULL, cap = 0`은 순수 크기 조회이고, `NULL`에 `cap > 0`이면 `RPSI10_INVALID_INPUT`입니다.
- 십진 문자열은 길이를 함께 넘깁니다(NUL 종료 불필요, 최대 4 096바이트, UTF-8).
- **패닉 방화벽:** 모든 진입점은 `catch_unwind` 안에서 실행됩니다. 예기치 않은 내부 패닉이 C로 전파되지 않고 `RPSI10_RESOURCE_LIMIT`으로 바뀝니다.
- 스레드 안전: 진입점은 전역 가변 상태를 갖지 않습니다. 서로 다른 버퍼를 쓰는 동시 호출은 안전합니다.
- `rpsi10_abi_version()`은 `10000`(주 버전 10)을 반환합니다.

## 3. 함수 목록

| 함수 | 내용 |
|---|---|
| `rpsi10_add`, `_sub`, `_mul`, `_div` | 이항 연산 `(a, b, out, diag)` |
| `rpsi10_neg`, `_sqrt`, `_exp`, `_ln`, `_sin`, `_cos` | 단항 연산 `(a, out, diag)` |
| `rpsi10_dot_f64(a, b, len, out, diag)` | 인증 내적 |
| `rpsi10_from_f64(x, out, diag)` | f64 → 정확한 공 |
| `rpsi10_from_decimal(s, len, out, diag)` | 십진 문자열 → 공 |
| `rpsi10_collapse(a, mode, kind, lo, hi)` | 관측. `kind`는 `RPSI10_COLLAPSE_{UNIQUE, AMBIGUOUS, EMPTY, ENTIRE}`, `Unique`이면 `lo = hi = 값` |
| `rpsi10_encode_frame(vals, count, buf, cap, out_len)` | 프레임 인코드(최대 127개) |
| `rpsi10_decode_frame(buf, len, vals, cap, out_count)` | 프레임 디코드(원자적) |
| `rpsi10_abi_version()` | ABI 버전 |

## 4. C 예제

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rpsi10.h"

int main(void) {
    rpsi10_val_t a, b, sum;
    rpsi10_diag_t diag;

    if (rpsi10_from_decimal((const uint8_t *)"0.1", 3, &a, NULL) != RPSI10_OK) return 1;
    if (rpsi10_from_decimal((const uint8_t *)"0.2", 3, &b, NULL) != RPSI10_OK) return 1;

    rpsi10_status_t st = rpsi10_add(&a, &b, &sum, &diag);   /* st = 0, diag.provenance = 0 (Exact) */

    uint8_t kind;
    double lo, hi;
    rpsi10_collapse(&sum, RPSI10_RNE, &kind, &lo, &hi);     /* kind = UNIQUE, lo = hi = 0.3 */
    printf("status=%u kind=%u value=%.17g\n", st, kind, lo);

    /* 0으로 나누기: 값 없이 상태만 */
    rpsi10_val_t one, zero, q;
    rpsi10_from_decimal((const uint8_t *)"1", 1, &one, NULL);
    rpsi10_from_decimal((const uint8_t *)"0", 1, &zero, NULL);
    st = rpsi10_div(&one, &zero, &q, &diag);                /* RPSI10_DOMAIN_ERROR, flags = 0x18 */

    /* 프레임: 크기 조회 → 할당 → 인코드 */
    size_t need = 0;
    st = rpsi10_encode_frame(&sum, 1, NULL, 0, &need);      /* RPSI10_RESOURCE_LIMIT, need = 64 */
    uint8_t *buf = malloc(need);
    if (!buf) return 1;
    st = rpsi10_encode_frame(&sum, 1, buf, need, &need);    /* RPSI10_OK */

    size_t count = 0;
    st = rpsi10_decode_frame(buf, need, NULL, 0, &count);   /* RPSI10_RESOURCE_LIMIT, count = 1 */
    rpsi10_val_t back[1];
    st = rpsi10_decode_frame(buf, need, back, 1, &count);   /* RPSI10_OK, back[0] == sum */
    free(buf);
    return memcmp(&back[0], &sum, sizeof sum) != 0;
}
```

## 5. 컴파일과 실행

예제를 `example.c`로 저장하고 저장소 루트에서 실행한다고 가정합니다.

**Windows (MSVC, Developer PowerShell)**

```powershell
cl example.c /I capi\include target\release\rpsi10_capi.dll.lib
Copy-Item target\release\rpsi10_capi.dll .
.\example.exe
```

동적 라이브러리 `rpsi10_capi.dll`은 실행 파일과 같은 폴더나 `PATH`에 있어야 합니다. 정적 링크는 `rpsi10_capi.dll.lib` 대신 `rpsi10_capi.lib`와 [§1](#1-빌드와-링크)의 시스템 라이브러리를 넘깁니다.

**Linux**

```sh
cc example.c -I capi/include -L target/release -lrpsi10_capi -o example
LD_LIBRARY_PATH=target/release ./example
```

**macOS**

```sh
cc example.c -I capi/include -L target/release -lrpsi10_capi -o example
DYLD_LIBRARY_PATH=target/release ./example
```

Linux/macOS에서 정적 링크하려면 `-lrpsi10_capi` 대신 `target/release/librpsi10_capi.a`를 넘기고, `--print native-static-libs`가 출력한 라이브러리를 뒤에 덧붙입니다.

기대 출력:

```text
status=0 kind=0 value=0.29999999999999999
```

`0.29999999999999999`는 0.3에 가장 가까운 binary64를 `%.17g`로 출력한 것입니다. 공 자체는 정확히 3/10입니다.
