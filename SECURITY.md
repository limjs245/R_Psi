# Security Policy

**English** | [한국어](docs/ko/SECURITY.md)

## Supported versions

| Version | Security fixes |
|---|---|
| 10.0.x (latest on `main`) | ✅ |
| Earlier | ❌ |

Security fixes go only into the latest version on the `main` branch. This crate is not published on crates.io (`publish = false`).

## Reporting a vulnerability

**Do not report vulnerabilities in public issues, pull requests or discussions.** Please use GitHub's private vulnerability reporting instead.

1. Go to this repository's [Security tab](https://github.com/limjs245/R_Psi/security).
2. Click **Report a vulnerability**.

Including the following helps us confirm the report faster:

- The affected API (Rust function or C entry point) and commit
- Input that reproduces the problem and how to run it (a minimal example if possible)
- The expected and the actual result
- Platform: OS, CPU architecture, Rust version, whether the `std` feature is enabled
- The expected impact

## Scope

The following are treated as security issues:

- **Memory safety:** undefined behavior or out-of-bounds reads and writes in the C ABI (`rpsi10-capi`) or in `unsafe` code (inline assembly, AVX2 kernels, raw-pointer handling)
- **Untrusted input:** panics, panics crossing the C boundary, or excessive memory or time use caused by input given to `decode_frame`, `ColdRecord::from_bytes`, `BigRat::from_decimal_str` or the C entry points
- **Soundness (enclosure) violations:** a returned ball or interval that does not contain the true value. This is the library's core guarantee, and such a bug can mislead anyone who relies on the certified result, so please report it privately.

The following are documented behavior and out of scope ([README §8](README.md#8-limitations-and-caveats)):

- Running time that depends on the input values (the library is not constant-time and is not designed for cryptography)
- Fast paths being switched off, or the solvers returning `Unsupported`, under FTZ/DAZ or a rounding mode other than RNE
- `Inconclusive` results and slowdowns
- Panics that follow Rust's usual rules, such as out-of-range slice indexing by the caller

## Handling

- This is a personally maintained project, so no response time is guaranteed. Reports are answered as soon as they have been checked.
- Confirmed vulnerabilities are fixed and then disclosed through a GitHub Security Advisory. If you wish, the reporter is credited.
