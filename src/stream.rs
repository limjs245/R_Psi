//! Layer 2: 비파괴 관측 & `ReplayableStream` / `OneShotStream` (spec §5.2).
//!
//! `ReplayableStream` keeps a binary-counter ("binomial") set of `O(log T)`
//! checkpoint segments. Each segment holds a fast error-free-transform summary
//! `(hi, lo)` plus a rigorous error bound. On `collapse`, if end-of-stream
//! cancellation makes the fast bound too wide, the offending segments are rolled
//! back and replayed exactly from the source (Layer 1); replayed segments stay
//! exact afterwards. `OneShotStream` never rolls back: it either runs the fast
//! path with a certified (possibly wide) radius, or — when deep cancellation is
//! expected — uses Layer 1 from the first term.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::acc::ExactIntAcc;
use crate::cold::ColdRecord;
use crate::fpu_guard::{add_up, check_fpu_env, mul_up, two_prod_guarded, two_sum};
use crate::gemm::U64;
use crate::status::{Provenance, RPsiOutcome, RPsiStatus};

/// One checkpoint segment covering terms `start .. start + len`.
#[derive(Clone, Debug)]
pub struct Segment {
    pub start: usize,
    pub len: usize,
    pub hi: f64,
    pub lo: f64,
    /// rigorous bound on `|exact - (hi + lo)|` (`inf` = must replay)
    pub err: f64,
    /// exact sum after a rollback replay
    pub exact: Option<Box<ExactIntAcc>>,
}

impl Segment {
    fn leaf(i: usize, a: f64, b: f64) -> Segment {
        match two_prod_guarded(a, b) {
            Some((p, e)) => Segment { start: i, len: 1, hi: p, lo: e, err: 0.0, exact: None },
            None => {
                // guard failed: keep the term exactly right away. Inputs are
                // finite (checked in `new`) and one product is far inside the
                // width budget, so this cannot fail; if it ever did, the
                // segment becomes Entire instead of silently losing the term
                // (review L10).
                let mut acc = ExactIntAcc::new();
                let r = acc.add_product(a, b);
                debug_assert!(r.is_ok(), "finite product rejected by ExactIntAcc");
                if r.is_err() {
                    acc.add_radius(f64::INFINITY);
                }
                Segment { start: i, len: 1, hi: 0.0, lo: 0.0, err: 0.0, exact: Some(Box::new(acc)) }
            }
        }
    }

    /// Fold a fast `(hi, lo, err)` summary into an exact segment.
    fn absorb(start: usize, len: usize, mut x: Box<ExactIntAcc>, hi: f64, lo: f64, err: f64) -> Segment {
        let ok = x.add_f64(hi).is_ok() && x.add_f64(lo).is_ok();
        x.add_radius(if ok { err } else { f64::INFINITY });
        Segment { start, len, hi: 0.0, lo: 0.0, err: 0.0, exact: Some(x) }
    }

    fn merge(l: Segment, r: Segment) -> Segment {
        let start = l.start;
        let len = l.len + r.len;
        match (l.exact, r.exact) {
            (Some(mut x), Some(y)) => {
                x.merge(&y);
                Segment { start, len, hi: 0.0, lo: 0.0, err: 0.0, exact: Some(x) }
            }
            (Some(x), None) => Segment::absorb(start, len, x, r.hi, r.lo, r.err),
            (None, Some(x)) => Segment::absorb(start, len, x, l.hi, l.lo, l.err),
            (None, None) => {
                let (h, e1) = two_sum(l.hi, r.hi);
                let t = l.lo + r.lo;
                let lo = t + e1;
                let mut err = add_up(add_up(l.err, r.err), add_up(mul_up(U64, t.abs()), mul_up(U64, lo.abs())));
                if !h.is_finite() || !lo.is_finite() || !check_fpu_env() {
                    err = f64::INFINITY;
                }
                Segment { start, len, hi: h, lo, err, exact: None }
            }
        }
    }
}

pub struct ReplayableStream<'a> {
    a: &'a [f64],
    b: &'a [f64],
    pos: usize,
    segs: Vec<Segment>,
    /// number of segments rolled back and replayed exactly
    pub replays: usize,
}

impl<'a> ReplayableStream<'a> {
    pub fn new(a: &'a [f64], b: &'a [f64]) -> RPsiOutcome<ReplayableStream<'a>> {
        if a.len() != b.len() || a.iter().chain(b).any(|x| !x.is_finite()) {
            return RPsiOutcome::fail(RPsiStatus::InvalidInput);
        }
        RPsiOutcome::ok(ReplayableStream { a, b, pos: 0, segs: Vec::new(), replays: 0 }, Default::default())
    }

    /// Consume up to `n` further terms; returns how many were consumed.
    pub fn advance(&mut self, n: usize) -> usize {
        let end = (self.pos + n).min(self.a.len());
        let took = end - self.pos;
        while self.pos < end {
            self.segs.push(Segment::leaf(self.pos, self.a[self.pos], self.b[self.pos]));
            self.pos += 1;
            while self.segs.len() >= 2 && self.segs[self.segs.len() - 1].len == self.segs[self.segs.len() - 2].len {
                let r = self.segs.pop().unwrap_or_else(unreachable_seg);
                let l = self.segs.pop().unwrap_or_else(unreachable_seg);
                self.segs.push(Segment::merge(l, r));
            }
        }
        took
    }

    pub fn finish_all(&mut self) {
        self.advance(self.a.len());
    }
    pub fn position(&self) -> usize {
        self.pos
    }
    /// Live checkpoint count (`<= floor(log2 T) + 1`).
    pub fn checkpoints(&self) -> usize {
        self.segs.len()
    }

    fn replay(&mut self, k: usize) {
        let s = &self.segs[k];
        let mut acc = ExactIntAcc::new();
        for i in s.start..s.start + s.len {
            // finite inputs, K < 2^64: cannot fail (see `Segment::leaf`, review L10)
            let r = acc.add_product(self.a[i], self.b[i]);
            debug_assert!(r.is_ok(), "finite product rejected by ExactIntAcc");
            if r.is_err() {
                acc.add_radius(f64::INFINITY);
            }
        }
        let seg = &mut self.segs[k];
        seg.exact = Some(Box::new(acc));
        seg.hi = 0.0;
        seg.lo = 0.0;
        seg.err = 0.0;
        self.replays += 1;
    }

    /// Certified ball of the consumed prefix with at least `rel_bits` relative
    /// bits when achievable (rollback replays as needed; never worse than exact).
    pub fn collapse(&mut self, rel_bits: u32) -> RPsiOutcome<ColdRecord> {
        loop {
            let mut acc = ExactIntAcc::new();
            let mut est = 0.0f64;
            for s in &self.segs {
                match &s.exact {
                    Some(x) => {
                        acc.merge(x);
                        est += x.value().to_f64(crate::status::RoundingMode::Rne);
                    }
                    None => {
                        if acc.add_f64(s.hi).is_err() || acc.add_f64(s.lo).is_err() {
                            acc.add_radius(f64::INFINITY);
                        }
                        acc.add_radius(s.err);
                        est += s.hi;
                    }
                }
            }
            let budget = match crate::bigint::decompose_f64(est.abs()) {
                Some((_, m, q)) if m != 0 => crate::bigint::round_scaled_to_f64(false, m, q as i64 - rel_bits as i64, false, crate::status::RoundingMode::Rd),
                _ => 0.0,
            };
            let err_of = |s: &Segment| match &s.exact {
                Some(x) => x.radius_upper,
                None => s.err,
            };
            let worst = (0..self.segs.len())
                .filter(|&k| err_of(&self.segs[k]) > 0.0)
                .max_by(|&x, &y| err_of(&self.segs[x]).partial_cmp(&err_of(&self.segs[y])).unwrap_or(core::cmp::Ordering::Equal));
            match worst {
                Some(k) if !(acc.radius_upper <= budget) => self.replay(k), // roll back & replay
                _ => {
                    let mut o = acc.to_ball();
                    if o.diag.provenance == Provenance::RoundingDominated && acc.radius_upper > 0.0 {
                        o.diag.provenance = Provenance::CancellationDominated;
                    }
                    return o;
                }
            }
        }
    }
}

fn unreachable_seg() -> Segment {
    Segment { start: 0, len: 0, hi: 0.0, lo: 0.0, err: f64::INFINITY, exact: None }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OneShotMode {
    /// fast EFT summary + certified radius, no rollback
    Fast,
    /// Layer 1 from the first term (deep cancellation expected)
    Exact,
}

pub struct OneShotStream {
    pub mode: OneShotMode,
    acc: ExactIntAcc,
    fast: Option<Segment>,
    pub count: u64,
}

impl OneShotStream {
    pub fn new(expect_deep_cancellation: bool) -> OneShotStream {
        OneShotStream {
            mode: if expect_deep_cancellation { OneShotMode::Exact } else { OneShotMode::Fast },
            acc: ExactIntAcc::new(),
            fast: None,
            count: 0,
        }
    }

    pub fn push(&mut self, a: f64, b: f64) -> RPsiStatus {
        if !a.is_finite() || !b.is_finite() {
            return RPsiStatus::InvalidInput;
        }
        self.count += 1;
        if self.mode == OneShotMode::Fast {
            if let Some((p, e)) = two_prod_guarded(a, b) {
                let leaf = Segment { start: 0, len: 1, hi: p, lo: e, err: 0.0, exact: None };
                self.fast = Some(match self.fast.take() {
                    None => leaf,
                    Some(f) => Segment::merge(f, leaf),
                });
                return RPsiStatus::Ok;
            }
        }
        match self.acc.add_product(a, b) {
            Ok(()) => RPsiStatus::Ok,
            Err(s) => s,
        }
    }

    /// Non-destructive certified observation (no rollback possible).
    pub fn collapse(&self) -> RPsiOutcome<ColdRecord> {
        let mut acc = self.acc.clone();
        if let Some(f) = &self.fast {
            if acc.add_f64(f.hi).is_err() || acc.add_f64(f.lo).is_err() {
                acc.add_radius(f64::INFINITY);
            }
            acc.add_radius(f.err);
        }
        acc.to_ball()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bigint::BigRat;

    #[test]
    fn replay_recovers_cancellation() {
        // 1e16·1, then many small terms, then -1e16·1: deep end-of-stream cancellation
        let mut a = alloc::vec![1e16];
        let mut b = alloc::vec![1.0];
        for i in 0..1000 {
            a.push(0.1 + i as f64 * 1e-3);
            b.push(1.0 / 3.0);
        }
        a.push(-1e16);
        b.push(1.0);
        let mut s = ReplayableStream::new(&a, &b).value.unwrap();
        s.finish_all();
        assert!(s.checkpoints() <= 11);
        let ball = s.collapse(60).value.unwrap();
        let mut exact = BigRat::zero();
        for i in 0..a.len() {
            exact = exact + BigRat::from_f64(a[i]).unwrap() * BigRat::from_f64(b[i]).unwrap();
        }
        let (lo, hi) = ball.endpoints().unwrap();
        assert!(lo <= exact && exact <= hi);
    }

    #[test]
    fn one_shot_modes_enclose() {
        let xs = [1e300, 3.0, -1e300, 0.5];
        for deep in [false, true] {
            let mut s = OneShotStream::new(deep);
            for x in xs {
                s.push(x, 2.0);
            }
            let ball = s.collapse().value.unwrap();
            let (lo, hi) = ball.endpoints().unwrap();
            let ex = BigRat::from_i64(7);
            assert!(lo <= ex && ex <= hi);
        }
    }
}
