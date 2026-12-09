# rpsi10 C API

**English** | [한국어](../ko/C_API.md)

The C ABI lives in the separate crate [`capi/`](../../capi/) (`rpsi10-capi`). The header is [`capi/include/rpsi10.h`](../../capi/include/rpsi10.h).
- The crate is a thin layer over the core crate `rpsi10`.
- The meaning of the numbers (balls, status codes, observation) is the same as in [User guide §1](GUIDE.md#1-core-concepts).

## Contents

1. [Build and link](#1-build-and-link)
2. [Conventions](#2-conventions)
3. [Functions](#3-functions)
4. [C example](#4-c-example)
5. [Compile and run](#5-compile-and-run)

## 1. Build and link

```sh
cargo build --release -p rpsi10-capi
```

This produces the following files in `target/release/`:

| Platform | Dynamic library | Static library |
|---|---|---|
| Windows (MSVC) | `rpsi10_capi.dll` + import library `rpsi10_capi.dll.lib` | `rpsi10_capi.lib` |
| Linux | `librpsi10_capi.so` | `librpsi10_capi.a` |
| macOS | `librpsi10_capi.dylib` | `librpsi10_capi.a` |

When linking statically, you must also link the system libraries that the Rust standard library uses. List them with:

```sh
cargo rustc --release -p rpsi10-capi --lib --crate-type staticlib -- --print native-static-libs
```

Example output on Windows MSVC: `kernel32.lib ntdll.lib userenv.lib ws2_32.lib dbghelp.lib synchronization.lib /defaultlib:msvcrt`

The release profile uses `panic = "unwind"`. The panic firewall of [§2](#2-conventions) depends on it, so do not change it to `"abort"`.

## 2. Conventions

- Every function returns an `rpsi10_status_t` (`uint8_t`, the same numbers as `RPsiStatus` in [Guide §1.3](GUIDE.md#13-result-status--value--diagnostics)) and writes its results through output pointers.
- `rpsi10_val_t` is **byte-identical** to the 32-byte Cold wire record. It has no alignment requirement (only the `double` arrays of `rpsi10_dot_f64` need natural alignment).
- A `NULL` `out` gives `RPSI10_INVALID_INPUT`. `diag` may be `NULL` in every function.
- Input records are checked strictly as well. Non-canonical bytes give `RPSI10_INVALID_INPUT`.
- **Output buffer size query (`snprintf` style):** if the buffer is too small, the required size (bytes for encoding, records for decoding) is written to `*out_len` / `*out_count` and `RPSI10_RESOURCE_LIMIT` is returned. Decoding then writes no record at all. `buf = NULL, cap = 0` is a pure size query; `NULL` with `cap > 0` gives `RPSI10_INVALID_INPUT`.
- Decimal strings are passed together with their length (no NUL terminator needed, at most 4 096 bytes, UTF-8).
- **Panic firewall:** every entry point runs inside `catch_unwind`. An unexpected internal panic does not propagate into C; it turns into `RPSI10_RESOURCE_LIMIT`.
- Thread safety: the entry points have no global mutable state. Concurrent calls on different buffers are safe.
- `rpsi10_abi_version()` returns `10000` (major version 10).

## 3. Functions

| Function | Description |
|---|---|
| `rpsi10_add`, `_sub`, `_mul`, `_div` | Binary operations `(a, b, out, diag)` |
| `rpsi10_neg`, `_sqrt`, `_exp`, `_ln`, `_sin`, `_cos` | Unary operations `(a, out, diag)` |
| `rpsi10_dot_f64(a, b, len, out, diag)` | Certified dot product |
| `rpsi10_from_f64(x, out, diag)` | f64 → exact ball |
| `rpsi10_from_decimal(s, len, out, diag)` | Decimal string → ball |
| `rpsi10_collapse(a, mode, kind, lo, hi)` | Observation. `kind` is `RPSI10_COLLAPSE_{UNIQUE, AMBIGUOUS, EMPTY, ENTIRE}`; for `Unique`, `lo = hi = value` |
| `rpsi10_encode_frame(vals, count, buf, cap, out_len)` | Encode a frame (at most 127 records) |
| `rpsi10_decode_frame(buf, len, vals, cap, out_count)` | Decode a frame (atomic) |
| `rpsi10_abi_version()` | ABI version |

## 4. C example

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

    /* division by zero: a status and no value */
    rpsi10_val_t one, zero, q;
    rpsi10_from_decimal((const uint8_t *)"1", 1, &one, NULL);
    rpsi10_from_decimal((const uint8_t *)"0", 1, &zero, NULL);
    st = rpsi10_div(&one, &zero, &q, &diag);                /* RPSI10_DOMAIN_ERROR, flags = 0x18 */

    /* frame: size query → allocate → encode */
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

## 5. Compile and run

These commands assume the example is saved as `example.c` and run from the repository root.

**Windows (MSVC, Developer PowerShell)**

```powershell
cl example.c /I capi\include target\release\rpsi10_capi.dll.lib
Copy-Item target\release\rpsi10_capi.dll .
.\example.exe
```

The dynamic library `rpsi10_capi.dll` must be in the same folder as the executable or on the `PATH`. For static linking, pass `rpsi10_capi.lib` and the system libraries of [§1](#1-build-and-link) instead of `rpsi10_capi.dll.lib`.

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

To link statically on Linux/macOS, pass `target/release/librpsi10_capi.a` instead of `-lrpsi10_capi`, followed by the libraries printed by `--print native-static-libs`.

Expected output:

```text
status=0 kind=0 value=0.29999999999999999
```

`0.29999999999999999` is the binary64 value nearest to 0.3, printed with `%.17g`. The ball itself is exactly 3/10.
