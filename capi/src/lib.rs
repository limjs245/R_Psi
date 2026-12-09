//! C99 호환 평탄 FFI ABI — 패닉·예외 금지 (spec §6.4, Rust spec §8, errata E8/E11).
//!
//! Every function returns `RPsiStatus as u8` and writes results through output
//! pointers. `RPsi10Val` is byte-identical to the 32-byte Cold wire record.
//! Null `out` pointers yield `InvalidInput`; `diag` may be null. Each entry
//! point is wrapped in a `catch_unwind` firewall that maps an (unexpected)
//! internal panic to `ResourceLimit` instead of unwinding into C.
//!
//! The entry points are `unsafe extern "C" fn` (review H3): the C ABI is the
//! same as for a safe `extern "C" fn`, but Rust callers can no longer pass a
//! dangling non-null pointer without writing `unsafe`. The ABI lives in this
//! separate crate so that the core `rpsi10` crate stays a pure `rlib` that
//! builds and lints with `--no-default-features` (`no_std + alloc`).
//!
//! Buffer-size convention (review L15, `snprintf` style): when an output
//! array is too small, the required element/byte count is written to
//! `out_len` / `out_count` and `ResourceLimit` is returned. A null array
//! pointer is only accepted together with capacity 0 (a pure size query);
//! null with a non-zero capacity is `InvalidInput`.

#![deny(unsafe_op_in_unsafe_fn)]

use rpsi10::cold::{decode_frame, encode_frame, ColdRecord};
use rpsi10::ops;
use rpsi10::status::{Collapse, DiagInfo, RPsiOutcome, RPsiStatus, RoundingMode};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RPsi10Val {
    /// ColdRecord wire format, 100 % identical
    pub bytes: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RPsi10Diag {
    pub provenance: u8,
    pub precision_met: u8,
    pub flags: u8,
    pub _pad: u8,
}

/// `collapse` result kinds written by [`rpsi10_collapse`].
pub const RPSI10_COLLAPSE_UNIQUE: u8 = 0;
pub const RPSI10_COLLAPSE_AMBIGUOUS: u8 = 1;
pub const RPSI10_COLLAPSE_EMPTY: u8 = 2;
pub const RPSI10_COLLAPSE_ENTIRE: u8 = 3;

/// Largest decimal literal accepted by [`rpsi10_from_decimal`] (bytes).
pub const RPSI10_DECIMAL_MAX_BYTES: usize = 4096;
/// Largest frame accepted by [`rpsi10_decode_frame`] (bytes).
pub const RPSI10_FRAME_MAX_BYTES: usize = 4096;

fn firewall<F: FnOnce() -> u8>(f: F) -> u8 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(RPsiStatus::ResourceLimit as u8)
}

/// # Safety
/// `p` is null or points to 32 readable bytes (no alignment required).
unsafe fn read_val(p: *const RPsi10Val) -> Result<ColdRecord, RPsiStatus> {
    if p.is_null() {
        return Err(RPsiStatus::InvalidInput);
    }
    // SAFETY: non-null and readable by this function's contract.
    let v = unsafe { core::ptr::read_unaligned(p) };
    ColdRecord::from_bytes(&v.bytes)
}

/// # Safety
/// `diag` is null or points to 4 writable bytes.
unsafe fn write_diag(diag: *mut RPsi10Diag, d: &DiagInfo) {
    if !diag.is_null() {
        let out = RPsi10Diag { provenance: d.provenance as u8, precision_met: d.precision_met as u8, flags: d.flags, _pad: 0 };
        // SAFETY: non-null and writable by this function's contract.
        unsafe { core::ptr::write_unaligned(diag, out) };
    }
}

/// # Safety
/// `out` is non-null and points to 32 writable bytes; `diag` as in [`write_diag`].
unsafe fn emit(o: RPsiOutcome<ColdRecord>, out: *mut RPsi10Val, diag: *mut RPsi10Diag) -> u8 {
    // SAFETY: forwarded contract.
    unsafe { write_diag(diag, &o.diag) };
    if let Some(v) = o.value {
        // SAFETY: non-null and writable by this function's contract.
        unsafe { core::ptr::write_unaligned(out, RPsi10Val { bytes: v.to_bytes() }) };
    }
    o.status as u8
}

/// # Safety
/// See the binary entry points.
unsafe fn binary(
    a: *const RPsi10Val,
    b: *const RPsi10Val,
    out: *mut RPsi10Val,
    diag: *mut RPsi10Diag,
    f: fn(&ColdRecord, &ColdRecord) -> RPsiOutcome<ColdRecord>,
) -> u8 {
    firewall(|| {
        if out.is_null() {
            return RPsiStatus::InvalidInput as u8;
        }
        // SAFETY: caller contract of the entry point.
        unsafe {
            match (read_val(a), read_val(b)) {
                (Ok(x), Ok(y)) => emit(f(&x, &y), out, diag),
                _ => emit(RPsiOutcome::fail(RPsiStatus::InvalidInput), out, diag),
            }
        }
    })
}

/// # Safety
/// See the unary entry points.
unsafe fn unary(a: *const RPsi10Val, out: *mut RPsi10Val, diag: *mut RPsi10Diag, f: fn(&ColdRecord) -> RPsiOutcome<ColdRecord>) -> u8 {
    firewall(|| {
        if out.is_null() {
            return RPsiStatus::InvalidInput as u8;
        }
        // SAFETY: caller contract of the entry point.
        unsafe {
            match read_val(a) {
                Ok(x) => emit(f(&x), out, diag),
                Err(_) => emit(RPsiOutcome::fail(RPsiStatus::InvalidInput), out, diag),
            }
        }
    })
}

macro_rules! binary_entry {
    ($($(#[$m:meta])* $name:ident => $f:path;)*) => {$(
        $(#[$m])*
        ///
        /// # Safety
        /// `a` and `b` must each be null or point to 32 readable bytes, `out`
        /// null or 32 writable bytes, `diag` null or 4 writable bytes (no
        /// alignment requirement). Null `a`, `b` or `out` gives `InvalidInput`.
        #[no_mangle]
        pub unsafe extern "C" fn $name(a: *const RPsi10Val, b: *const RPsi10Val, out: *mut RPsi10Val, diag: *mut RPsi10Diag) -> u8 {
            // SAFETY: forwarded caller contract.
            unsafe { binary(a, b, out, diag, $f) }
        }
    )*};
}

macro_rules! unary_entry {
    ($($(#[$m:meta])* $name:ident => $f:path;)*) => {$(
        $(#[$m])*
        ///
        /// # Safety
        /// `a` must be null or point to 32 readable bytes, `out` null or 32
        /// writable bytes, `diag` null or 4 writable bytes (no alignment
        /// requirement). Null `a` or `out` gives `InvalidInput`.
        #[no_mangle]
        pub unsafe extern "C" fn $name(a: *const RPsi10Val, out: *mut RPsi10Val, diag: *mut RPsi10Diag) -> u8 {
            // SAFETY: forwarded caller contract.
            unsafe { unary(a, out, diag, $f) }
        }
    )*};
}

binary_entry! {
    /// `out = a + b` (outward-rounded ball).
    rpsi10_add => ops::add;
    /// `out = a - b`.
    rpsi10_sub => ops::sub;
    /// `out = a · b`.
    rpsi10_mul => ops::mul;
    /// `out = a / b`.
    rpsi10_div => ops::div;
}

unary_entry! {
    /// `out = -a` (exact).
    rpsi10_neg => ops::neg;
    /// `out = sqrt(a)`.
    rpsi10_sqrt => ops::sqrt;
    /// `out = exp(a)`.
    rpsi10_exp => ops::exp;
    /// `out = ln(a)`.
    rpsi10_ln => ops::ln;
    /// `out = sin(a)`.
    rpsi10_sin => ops::sin;
    /// `out = cos(a)`.
    rpsi10_cos => ops::cos;
}

/// Exact certified dot product of two `binary64` arrays of length `len`.
///
/// # Safety
/// For `len > 0`, `a` and `b` must point to `len` readable `f64` each
/// (naturally aligned, as any C `double` array). `out` null or 32 writable
/// bytes, `diag` null or 4 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn rpsi10_dot_f64(a: *const f64, b: *const f64, len: usize, out: *mut RPsi10Val, diag: *mut RPsi10Diag) -> u8 {
    firewall(|| {
        if out.is_null() || (len > 0 && (a.is_null() || b.is_null())) || len > isize::MAX as usize / 8 {
            return RPsiStatus::InvalidInput as u8;
        }
        let (xa, xb): (&[f64], &[f64]) = if len == 0 {
            (&[], &[])
        } else {
            // SAFETY: non-null, `len` elements readable per the caller contract.
            unsafe { (core::slice::from_raw_parts(a, len), core::slice::from_raw_parts(b, len)) }
        };
        // SAFETY: `out` checked non-null; caller contract.
        unsafe { emit(ops::dot_f64(xa, xb), out, diag) }
    })
}

/// Exact conversion of a `binary64` value (NaN → `InvalidInput`).
///
/// # Safety
/// `out` null or 32 writable bytes, `diag` null or 4 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn rpsi10_from_f64(x: f64, out: *mut RPsi10Val, diag: *mut RPsi10Diag) -> u8 {
    firewall(|| {
        if out.is_null() {
            return RPsiStatus::InvalidInput as u8;
        }
        // SAFETY: `out` checked non-null; caller contract.
        unsafe { emit(ops::from_f64(x), out, diag) }
    })
}

/// Parse a decimal literal of `len` bytes (not necessarily NUL-terminated,
/// at most [`RPSI10_DECIMAL_MAX_BYTES`]).
///
/// # Safety
/// `s` null or `len` readable bytes; `out` null or 32 writable bytes; `diag`
/// null or 4 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn rpsi10_from_decimal(s: *const u8, len: usize, out: *mut RPsi10Val, diag: *mut RPsi10Diag) -> u8 {
    firewall(|| {
        if out.is_null() || s.is_null() || len > RPSI10_DECIMAL_MAX_BYTES {
            return RPsiStatus::InvalidInput as u8;
        }
        // SAFETY: non-null, `len` bytes readable per the caller contract.
        let bytes = unsafe { core::slice::from_raw_parts(s, len) };
        let o = match core::str::from_utf8(bytes) {
            Ok(t) => ops::decimal(t),
            Err(_) => RPsiOutcome::fail(RPsiStatus::InvalidInput),
        };
        // SAFETY: `out` checked non-null; caller contract.
        unsafe { emit(o, out, diag) }
    })
}

/// Non-destructive observation. `kind` receives one of `RPSI10_COLLAPSE_*`;
/// `lo`/`hi` receive the unique value (both) or the outward bounds.
///
/// # Safety
/// `a` null or 32 readable bytes; `kind` null or 1 writable byte; `lo`, `hi`
/// null or 8 writable bytes each (no alignment requirement).
#[no_mangle]
pub unsafe extern "C" fn rpsi10_collapse(a: *const RPsi10Val, mode: u8, kind: *mut u8, lo: *mut f64, hi: *mut f64) -> u8 {
    firewall(|| {
        if kind.is_null() || lo.is_null() || hi.is_null() {
            return RPsiStatus::InvalidInput as u8;
        }
        // SAFETY: caller contract.
        let (x, m) = match (unsafe { read_val(a) }, RoundingMode::from_u8(mode)) {
            (Ok(x), Some(m)) => (x, m),
            _ => return RPsiStatus::InvalidInput as u8,
        };
        let (k, l, h) = match ops::collapse(&x, m) {
            Collapse::Unique(v) => (RPSI10_COLLAPSE_UNIQUE, v, v),
            Collapse::Ambiguous { lo, hi } => (RPSI10_COLLAPSE_AMBIGUOUS, lo, hi),
            Collapse::Empty => (RPSI10_COLLAPSE_EMPTY, f64::NAN, f64::NAN),
            Collapse::Entire => (RPSI10_COLLAPSE_ENTIRE, f64::NEG_INFINITY, f64::INFINITY),
        };
        // SAFETY: all three pointers checked non-null; writable per the caller contract.
        unsafe {
            core::ptr::write_unaligned(kind, k);
            core::ptr::write_unaligned(lo, l);
            core::ptr::write_unaligned(hi, h);
        }
        RPsiStatus::Ok as u8
    })
}

/// Encode `count` values into an RPS10 frame in `buf` (`cap` bytes).
///
/// On success `*out_len` is the frame length. If `cap` is too small,
/// `*out_len` receives the required length and `ResourceLimit` is returned
/// (`buf = NULL, cap = 0` is a size query).
///
/// # Safety
/// `vals` null or `count` readable 32-byte records; `buf` null or `cap`
/// writable bytes; `out_len` null or a writable `size_t`.
#[no_mangle]
pub unsafe extern "C" fn rpsi10_encode_frame(vals: *const RPsi10Val, count: usize, buf: *mut u8, cap: usize, out_len: *mut usize) -> u8 {
    firewall(|| {
        if out_len.is_null() || (count > 0 && vals.is_null()) || (buf.is_null() && cap > 0) || count > 127 {
            return RPsiStatus::InvalidInput as u8;
        }
        let mut recs = Vec::with_capacity(count);
        for i in 0..count {
            // SAFETY: `i < count` records readable per the caller contract.
            match unsafe { read_val(vals.add(i)) } {
                Ok(r) => recs.push(r),
                Err(s) => return s as u8,
            }
        }
        let o = encode_frame(&recs);
        let Some(bytes) = o.value else { return o.status as u8 };
        // SAFETY: `out_len` checked non-null.
        unsafe { core::ptr::write_unaligned(out_len, bytes.len()) };
        if bytes.len() > cap {
            return RPsiStatus::ResourceLimit as u8;
        }
        // SAFETY: `cap >= bytes.len() > 0` so `buf` is non-null with enough room.
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len()) };
        RPsiStatus::Ok as u8
    })
}

/// Atomically decode an RPS10 frame of `len` bytes into at most `cap` values.
///
/// On success `*out_count` is the number of records. If `cap` is too small,
/// nothing is written to `vals`, `*out_count` receives the required count and
/// `ResourceLimit` is returned (`vals = NULL, cap = 0` is a size query).
///
/// # Safety
/// `buf` null or `len` readable bytes; `vals` null or `cap` writable 32-byte
/// records; `out_count` null or a writable `size_t`.
#[no_mangle]
pub unsafe extern "C" fn rpsi10_decode_frame(buf: *const u8, len: usize, vals: *mut RPsi10Val, cap: usize, out_count: *mut usize) -> u8 {
    firewall(|| {
        if buf.is_null() || out_count.is_null() || (vals.is_null() && cap > 0) || len > RPSI10_FRAME_MAX_BYTES {
            return RPsiStatus::InvalidInput as u8;
        }
        // SAFETY: non-null, `len` bytes readable per the caller contract.
        let bytes = unsafe { core::slice::from_raw_parts(buf, len) };
        let o = decode_frame(bytes);
        let Some(recs) = o.value else { return o.status as u8 };
        // SAFETY: `out_count` checked non-null.
        unsafe { core::ptr::write_unaligned(out_count, recs.len()) };
        if recs.len() > cap {
            return RPsiStatus::ResourceLimit as u8;
        }
        for (i, r) in recs.iter().enumerate() {
            // SAFETY: `i < recs.len() <= cap` writable slots (`vals` non-null since cap > 0).
            unsafe { core::ptr::write_unaligned(vals.add(i), RPsi10Val { bytes: r.to_bytes() }) };
        }
        RPsiStatus::Ok as u8
    })
}

/// ABI version: major 10.
#[no_mangle]
pub extern "C" fn rpsi10_abi_version() -> u32 {
    10_000
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr::{null, null_mut};

    #[test]
    fn abi_layout() {
        assert_eq!((core::mem::size_of::<RPsi10Val>(), core::mem::align_of::<RPsi10Val>()), (32, 1));
        assert_eq!((core::mem::size_of::<RPsi10Diag>(), core::mem::align_of::<RPsi10Diag>()), (4, 1));
    }

    #[test]
    fn ffi_add_and_errors() {
        let mut a = RPsi10Val { bytes: [0; 32] };
        let mut b = RPsi10Val { bytes: [0; 32] };
        let mut o = RPsi10Val { bytes: [0; 32] };
        let mut d = RPsi10Diag::default();
        unsafe {
            assert_eq!(rpsi10_from_decimal(b"0.1".as_ptr(), 3, &mut a, &mut d), 0);
            assert_eq!(rpsi10_from_decimal(b"0.2".as_ptr(), 3, &mut b, &mut d), 0);
            assert_eq!(rpsi10_add(&a, &b, &mut o, &mut d), 0);
        }
        let r = ColdRecord::from_bytes(&o.bytes).unwrap();
        // 3/10 = 1 · 2^-1 3^1 5^-1 (canonical: gcd(n, 30) = 1)
        assert_eq!((r.n_abs, r.a, r.b, r.d, r.h), (1, -1, 1, -1, 0));
        unsafe {
            assert_eq!(rpsi10_add(null(), &b, &mut o, &mut d), RPsiStatus::InvalidInput as u8);
            let mut bad = a;
            bad.bytes[31] = 7;
            assert_eq!(rpsi10_add(&bad, &b, &mut o, null_mut()), RPsiStatus::InvalidInput as u8);
            let (mut k, mut lo, mut hi) = (0u8, 0.0, 0.0);
            assert_eq!(rpsi10_collapse(&o, 0, &mut k, &mut lo, &mut hi), 0);
            assert_eq!((k, lo), (RPSI10_COLLAPSE_UNIQUE, 0.3));
        }
    }

    /// Every entry point, every pointer argument null in turn: `InvalidInput`,
    /// no panic, no write through any remaining valid output pointer.
    #[test]
    fn ffi_null_pointers_are_invalid_input() {
        let inv = RPsiStatus::InvalidInput as u8;
        let mut a = RPsi10Val { bytes: [0; 32] };
        unsafe {
            assert_eq!(rpsi10_from_f64(1.5, &mut a, null_mut()), 0);
            let untouched = RPsi10Val { bytes: [0xAB; 32] };
            let mut o = untouched;
            let mut d = RPsi10Diag::default();

            type Bin = unsafe extern "C" fn(*const RPsi10Val, *const RPsi10Val, *mut RPsi10Val, *mut RPsi10Diag) -> u8;
            for f in [rpsi10_add as Bin, rpsi10_sub, rpsi10_mul, rpsi10_div] {
                assert_eq!(f(null(), &a, &mut o, &mut d), inv);
                assert_eq!(f(&a, null(), &mut o, null_mut()), inv);
                assert_eq!(f(&a, &a, null_mut(), &mut d), inv);
            }
            type Un = unsafe extern "C" fn(*const RPsi10Val, *mut RPsi10Val, *mut RPsi10Diag) -> u8;
            for f in [rpsi10_neg as Un, rpsi10_sqrt, rpsi10_exp, rpsi10_ln, rpsi10_sin, rpsi10_cos] {
                assert_eq!(f(null(), &mut o, &mut d), inv);
                assert_eq!(f(&a, null_mut(), null_mut()), inv);
            }
            assert_eq!(rpsi10_dot_f64(null(), null(), 3, &mut o, null_mut()), inv);
            assert_eq!(rpsi10_dot_f64([1.0].as_ptr(), null(), 1, &mut o, null_mut()), inv);
            assert_eq!(rpsi10_dot_f64(null(), null(), 0, null_mut(), null_mut()), inv);
            assert_eq!(rpsi10_from_f64(1.0, null_mut(), null_mut()), inv);
            assert_eq!(rpsi10_from_decimal(null(), 3, &mut o, null_mut()), inv);
            assert_eq!(rpsi10_from_decimal(b"1".as_ptr(), 1, null_mut(), null_mut()), inv);
            assert_eq!(o, untouched, "a failing call must not write `out`");

            let (mut k, mut lo, mut hi) = (0u8, 0.0, 0.0);
            assert_eq!(rpsi10_collapse(null(), 0, &mut k, &mut lo, &mut hi), inv);
            assert_eq!(rpsi10_collapse(&a, 0, null_mut(), &mut lo, &mut hi), inv);
            assert_eq!(rpsi10_collapse(&a, 0, &mut k, null_mut(), &mut hi), inv);
            assert_eq!(rpsi10_collapse(&a, 0, &mut k, &mut lo, null_mut()), inv);
            let mut buf = [0u8; 64];
            let mut n = 0usize;
            assert_eq!(rpsi10_encode_frame(null(), 1, buf.as_mut_ptr(), buf.len(), &mut n), inv);
            assert_eq!(rpsi10_encode_frame(&a, 1, null_mut(), buf.len(), &mut n), inv);
            assert_eq!(rpsi10_encode_frame(&a, 1, buf.as_mut_ptr(), buf.len(), null_mut()), inv);
            assert_eq!(rpsi10_decode_frame(null(), 8, &mut o, 1, &mut n), inv);
            assert_eq!(rpsi10_decode_frame(buf.as_ptr(), 8, &mut o, 1, null_mut()), inv);
            assert_eq!(rpsi10_decode_frame(buf.as_ptr(), 8, null_mut(), 1, &mut n), inv, "L15: null vals with cap > 0");
            // empty dot product with a valid output is fine: exact 0
            assert_eq!(rpsi10_dot_f64(null(), null(), 0, &mut o, null_mut()), 0);
        }
    }

    /// L15: too-small buffers report the required size (`snprintf` style).
    #[test]
    fn frame_size_query_reports_required_size() {
        let res = RPsiStatus::ResourceLimit as u8;
        let mut vals = [RPsi10Val { bytes: [0; 32] }; 3];
        unsafe {
            for (i, v) in vals.iter_mut().enumerate() {
                assert_eq!(rpsi10_from_f64(i as f64 + 0.5, v, null_mut()), 0);
            }
            // size query, then a too-small buffer, then the real call
            let mut need = 0usize;
            assert_eq!(rpsi10_encode_frame(vals.as_ptr(), 3, null_mut(), 0, &mut need), res);
            assert!(need > 3 * 32);
            let mut small = vec![0u8; need - 1];
            let mut got = 0usize;
            assert_eq!(rpsi10_encode_frame(vals.as_ptr(), 3, small.as_mut_ptr(), small.len(), &mut got), res);
            assert_eq!(got, need);
            let mut frame = vec![0u8; need];
            assert_eq!(rpsi10_encode_frame(vals.as_ptr(), 3, frame.as_mut_ptr(), frame.len(), &mut got), 0);
            assert_eq!(got, need);

            let mut count = 0usize;
            assert_eq!(rpsi10_decode_frame(frame.as_ptr(), frame.len(), null_mut(), 0, &mut count), res);
            assert_eq!(count, 3);
            let mut two = [RPsi10Val { bytes: [0xEE; 32] }; 2];
            assert_eq!(rpsi10_decode_frame(frame.as_ptr(), frame.len(), two.as_mut_ptr(), 2, &mut count), res);
            assert_eq!(count, 3);
            assert!(two.iter().all(|v| v.bytes == [0xEE; 32]), "decode is atomic: nothing written");
            let mut back = [RPsi10Val { bytes: [0; 32] }; 3];
            assert_eq!(rpsi10_decode_frame(frame.as_ptr(), frame.len(), back.as_mut_ptr(), 3, &mut count), 0);
            assert_eq!((count, back), (3, vals));
        }
    }

    #[test]
    fn abi_version_is_major_10() {
        assert_eq!(rpsi10_abi_version() / 1000, 10);
    }
}
