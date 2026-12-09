//! 6상태 기계, 3값 논리(TriBool), 진단(DiagInfo), Provenance (spec §2).

/// Return status of every API call. Numbers and diagnostics are always separated.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RPsiStatus {
    Ok = 0,
    /// 모든 입력 조합에서 미정의 (예: 분모 == 점 0)
    DomainError = 1,
    /// 정의/미정의 혼재 (예: 분모 공이 0을 가로지름)
    PartialDomain = 2,
    /// 형식·차원·비정규 바이트·NaN/Inf 입력 위반
    InvalidInput = 3,
    /// 현재 프로필 미지원 기능
    Unsupported = 4,
    /// 메모리·정수 비트·OpTicks 예산 초과
    ResourceLimit = 5,
    /// 상위 검증기 인증 조건 미달 (거짓이 아님)
    Inconclusive = 6,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueKind {
    Finite = 0,
    Empty = 1,
    Entire = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Provenance {
    Exact = 0,
    InputDominated = 1,
    RoundingDominated = 2,
    CancellationDominated = 3,
    FoldedPhase = 4,
    RangeWidened = 5,
    BudgetExhausted = 6,
}

impl Provenance {
    pub fn from_u8(v: u8) -> Option<Provenance> {
        Some(match v {
            0 => Provenance::Exact,
            1 => Provenance::InputDominated,
            2 => Provenance::RoundingDominated,
            3 => Provenance::CancellationDominated,
            4 => Provenance::FoldedPhase,
            5 => Provenance::RangeWidened,
            6 => Provenance::BudgetExhausted,
            _ => return None,
        })
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RoundingMode {
    /// 최근접 짝수
    Rne = 0,
    /// +Inf 방향
    Ru = 1,
    /// -Inf 방향
    Rd = 2,
    /// 0 방향
    Rz = 3,
}

impl RoundingMode {
    pub fn from_u8(v: u8) -> Option<RoundingMode> {
        Some(match v {
            0 => RoundingMode::Rne,
            1 => RoundingMode::Ru,
            2 => RoundingMode::Rd,
            3 => RoundingMode::Rz,
            _ => return None,
        })
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TriBool {
    False = 0,
    True = 1,
    Unknown = 2,
    EmptyInput = 3,
}

/// Diagnostic flag bits of [`DiagInfo::flags`].
pub mod flags {
    pub const INEXACT: u8 = 1 << 0;
    pub const OVERFLOW: u8 = 1 << 1;
    pub const UNDERFLOW: u8 = 1 << 2;
    pub const INVALID: u8 = 1 << 3;
    pub const DIV_BY_ZERO: u8 = 1 << 4;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DiagInfo {
    pub provenance: Provenance,
    pub precision_met: bool,
    /// bit0: Inexact, bit1: Overflow, bit2: Underflow, bit3: Invalid, bit4: DivByZero
    pub flags: u8,
}

impl DiagInfo {
    pub const fn new(provenance: Provenance, precision_met: bool, flags: u8) -> DiagInfo {
        DiagInfo { provenance, precision_met, flags }
    }
    pub const fn exact() -> DiagInfo {
        DiagInfo::new(Provenance::Exact, true, 0)
    }
    pub const fn none() -> DiagInfo {
        DiagInfo::new(Provenance::Exact, false, 0)
    }
}

impl Default for DiagInfo {
    fn default() -> Self {
        DiagInfo::none()
    }
}

/// Uniform outcome: `value` is `Some` **iff** `status == Ok`.
#[derive(Clone, Debug, PartialEq)]
pub struct RPsiOutcome<T> {
    pub status: RPsiStatus,
    pub value: Option<T>,
    pub diag: DiagInfo,
}

impl<T> RPsiOutcome<T> {
    pub fn ok(value: T, diag: DiagInfo) -> Self {
        RPsiOutcome { status: RPsiStatus::Ok, value: Some(value), diag }
    }
    pub fn err(status: RPsiStatus, diag: DiagInfo) -> Self {
        debug_assert!(status != RPsiStatus::Ok);
        RPsiOutcome { status, value: None, diag }
    }
    pub fn fail(status: RPsiStatus) -> Self {
        let mut d = DiagInfo::none();
        match status {
            RPsiStatus::InvalidInput | RPsiStatus::DomainError | RPsiStatus::PartialDomain => {
                d.flags |= flags::INVALID
            }
            RPsiStatus::ResourceLimit => d.provenance = Provenance::BudgetExhausted,
            _ => {}
        }
        Self::err(status, d)
    }
    pub fn is_ok(&self) -> bool {
        self.status == RPsiStatus::Ok
    }
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> RPsiOutcome<U> {
        RPsiOutcome { status: self.status, value: self.value.map(f), diag: self.diag }
    }
    /// Re-type a failed outcome (value must be `None`).
    pub fn cast_err<U>(&self) -> RPsiOutcome<U> {
        RPsiOutcome { status: self.status, value: None, diag: self.diag }
    }
}

/// Result of a non-destructive observation `collapse(mode)` (spec §5.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Collapse {
    /// Both exact endpoints round to the same binary64 value.
    Unique(f64),
    /// Endpoints round differently: outward bounds `RD(lo) <= x <= RU(hi)`.
    Ambiguous { lo: f64, hi: f64 },
    /// Observation of the empty set.
    Empty,
    /// Observation of the whole real line.
    Entire,
}
