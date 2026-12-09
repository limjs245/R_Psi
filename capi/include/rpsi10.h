/* R_Psi v10.0 — C99 FFI ABI (library: rpsi10_capi). No exceptions, no panics
 * cross this boundary. Every function returns rpsi10_status_t; results go
 * through output pointers. rpsi10_val_t is byte-identical to the 32-byte
 * little-endian Cold wire record. Pointers need no particular alignment
 * (except the double arrays of rpsi10_dot_f64); every non-NULL pointer must be
 * valid for the stated number of bytes. */
#ifndef RPSI10_H
#define RPSI10_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint8_t rpsi10_status_t;
#define RPSI10_OK              0
#define RPSI10_DOMAIN_ERROR    1
#define RPSI10_PARTIAL_DOMAIN  2
#define RPSI10_INVALID_INPUT   3
#define RPSI10_UNSUPPORTED     4
#define RPSI10_RESOURCE_LIMIT  5
#define RPSI10_INCONCLUSIVE    6

/* rounding modes for rpsi10_collapse */
#define RPSI10_RNE 0
#define RPSI10_RU  1
#define RPSI10_RD  2
#define RPSI10_RZ  3

/* collapse result kinds */
#define RPSI10_COLLAPSE_UNIQUE    0
#define RPSI10_COLLAPSE_AMBIGUOUS 1
#define RPSI10_COLLAPSE_EMPTY     2
#define RPSI10_COLLAPSE_ENTIRE    3

typedef struct rpsi10_val_t {
    uint8_t bytes[32];
} rpsi10_val_t;

/* provenance: 0 Exact, 1 InputDominated, 2 RoundingDominated,
 * 3 CancellationDominated, 4 FoldedPhase, 5 RangeWidened, 6 BudgetExhausted
 * flags: bit0 Inexact, bit1 Overflow, bit2 Underflow, bit3 Invalid, bit4 DivByZero */
typedef struct rpsi10_diag_t {
    uint8_t provenance;
    uint8_t precision_met;
    uint8_t flags;
    uint8_t _pad;
} rpsi10_diag_t;

/* diag may be NULL in every call */
rpsi10_status_t rpsi10_add(const rpsi10_val_t *a, const rpsi10_val_t *b, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_sub(const rpsi10_val_t *a, const rpsi10_val_t *b, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_mul(const rpsi10_val_t *a, const rpsi10_val_t *b, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_div(const rpsi10_val_t *a, const rpsi10_val_t *b, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_neg(const rpsi10_val_t *a, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_sqrt(const rpsi10_val_t *a, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_exp(const rpsi10_val_t *a, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_ln(const rpsi10_val_t *a, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_sin(const rpsi10_val_t *a, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_cos(const rpsi10_val_t *a, rpsi10_val_t *out, rpsi10_diag_t *diag);

rpsi10_status_t rpsi10_dot_f64(const double *a, const double *b, size_t len, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_from_f64(double x, rpsi10_val_t *out, rpsi10_diag_t *diag);
rpsi10_status_t rpsi10_from_decimal(const uint8_t *s, size_t len, rpsi10_val_t *out, rpsi10_diag_t *diag);

rpsi10_status_t rpsi10_collapse(const rpsi10_val_t *a, uint8_t mode, uint8_t *kind, double *lo, double *hi);

/* Frames. If the output buffer is too small, the required size (bytes for
 * encode, records for decode) is written to *out_len / *out_count and
 * RPSI10_RESOURCE_LIMIT is returned; decode writes no record in that case.
 * buf == NULL (encode) / vals == NULL (decode) is accepted only with cap == 0
 * (size query); NULL with cap > 0 is RPSI10_INVALID_INPUT. */
rpsi10_status_t rpsi10_encode_frame(const rpsi10_val_t *vals, size_t count, uint8_t *buf, size_t cap, size_t *out_len);
rpsi10_status_t rpsi10_decode_frame(const uint8_t *buf, size_t len, rpsi10_val_t *vals, size_t cap, size_t *out_count);

uint32_t rpsi10_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* RPSI10_H */
