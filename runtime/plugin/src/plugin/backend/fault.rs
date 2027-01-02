//! Fault reporting types shared by all device backends: `FaultKind`, `FaultOrigin`, `Fault`,
//! `DRIVER_FAILED`, `FaultAt`, and `place_at`.
use vstd::prelude::*;

verus! {

/// How a backend call failed. Proofs read only this of a fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    /// The vendor refused before anything was queued: nothing changed, and the handle stays usable.
    NotEnqueued,
    /// A call of several steps failed part way: the device may have received any prefix of its
    /// work, all of which is in quarantine, and the handle is dead.
    MaybeEnqueued,
    /// The device reported an error: the handle is dead.
    Device,
}

/// Who reports a fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultOrigin {
    /// A rule that every backend has refused the call.
    Contract,
    /// A rule of this one backend refused it, or a check of its own failed.
    Backend,
    /// The driver, or another library of the vendor, gave an error.
    Driver,
}

/// Why a backend call failed: how, who reports it, and what it says. (A struct over unit enums: for
/// a tuple variant Verus generates accessors that the `missing_docs` lint refuses.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    /// How the call failed.
    pub kind: FaultKind,
    /// Who reports it.
    pub origin: FaultOrigin,
    /// The driver's own code, as it gave it. 0 when the fault is not the driver's.
    pub driver_code: i32,
    /// The cause, in words for the operator.
    pub reason: &'static str,
    /// The index, in the call, of the launch or copy pair that the fault is about, if it is about
    /// one.
    pub index: Option<u32>,
}

/// What a fault of the driver says beside the driver's code.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const DRIVER_FAILED: &'static str = "the driver gave an error";

impl Fault {
    /// The fault of a call that a rule refused, or that failed one of our own checks. `origin` says
    /// whose rule it was.
    pub fn ours(
        kind: FaultKind,
        origin: FaultOrigin,
        reason: &'static str,
        index: Option<u32>,
    ) -> (f: Fault)
        requires
            !(origin is Driver),
        ensures
            f.kind == kind && f.origin == origin,
    {
        Fault { kind, origin, driver_code: 0, reason, index }
    }

    /// The fault of a call that failed in the driver with `code`.
    pub fn driver(kind: FaultKind, code: i32) -> (f: Fault)
        ensures
            f.kind == kind,
    {
        Fault {
            kind,
            origin: FaultOrigin::Driver,
            driver_code: code,
            reason: DRIVER_FAILED,
            index: None,
        }
    }

    /// The driver's code, if the fault is the driver's.
    pub fn code(&self) -> Option<i32> {
        match self.origin {
            FaultOrigin::Driver => Some(self.driver_code),
            _ => None,
        }
    }
}

/// **A fault, and the device it came from.** `device` is the device's place in the list that the
/// call was given, which has a session's devices in their order. A backend knows one handle and not
/// its place, so the code that goes through the list fills it in. It is the device whose call gave
/// the fault; in a collective another one may have caused it. The place is reported, not proved: no
/// contract speaks of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultAt {
    /// The device's place in the list.
    pub device: usize,
    /// The backend's own fault, unchanged.
    pub fault: Fault,
}

/// The place `at` of a launch or a copy pair, as a fault names it. `None` if it does not fit the
/// number, never another place.
pub fn place_at(at: usize) -> Option<u32> {
    if at <= u32::MAX as usize {
        Some(at as u32)
    } else {
        None
    }
}

} // verus!
