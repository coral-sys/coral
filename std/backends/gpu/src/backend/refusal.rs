//! **What this backend's refusal codes mean**: the one place where a code becomes a [`Fault`].
use coral_runtime_plugin::plugin::backend::{place_at, Fault, FaultKind, FaultOrigin};
use vstd::prelude::*;

use crate::backend::comms::{
    REFUSED_COLLECTIVE_NO_COMM, REFUSED_COMM_NOT_COLLECTIVE, REFUSED_COMM_NOT_JOINED,
    REFUSED_NOT_ONE_A_RANK, REFUSED_OTHER_RANK, REFUSED_OTHER_WORLD,
};
use crate::backend::{
    NOT_WRITTEN, REFUSED_BLOCK, REFUSED_CODE, REFUSED_COMM, REFUSED_COPY_LENGTH,
    REFUSED_COPY_OVERLAP, REFUSED_COPY_DEVICE, REFUSED_EMPTY_COLL, REFUSED_GRID,
    REFUSED_KERNEL_SIZES, REFUSED_LIB_STREAM, REFUSED_MIXED, REFUSED_NO_LIBRARY,
    REFUSED_NULL_OPERAND, REFUSED_OTHER_DEVICE, REFUSED_ALIGN, REFUSED_OVERLAP, REFUSED_PICK,
    REFUSED_PICK_ROWS, REFUSED_WORKSPACE_SHORT, REFUSED_PTR_DEVICE, REFUSED_READBACK,
    REFUSED_SCALAR, REFUSED_SIZES, REFUSED_TICKET, REFUSED_WORDS, REFUSED_WORKSPACE,
    REFUSED_ZERO_COPY, REFUSED_ZERO_GRID, REFUSED_ABORTED, REFUSED_ABORT_UNFINISHED,
    REFUSED_NOT_AS_ASKED, REFUSED_GRAPH, REFUSED_JOIN_UNFINISHED, REFUSED_KERNEL, REFUSED_BESIDE,
    REFUSED_LANES, REFUSED_BY_VALUE, REFUSED_BY_VALUE_HERE, REFUSED_NO_WATCH, REFUSED_GIVEN_UP,
    REFUSED_UNTUNED, REFUSED_COLD_COMM, REFUSED_BARE_UPLOAD, REFUSED_ONE_COPY,
    REFUSED_OTHER_RANKS_JOIN, REFUSED_DRAIN_UNFINISHED, UNFIT, UNKNOWN_KERNEL,
};

verus! {

/// What refusal `kind` of this backend means, and whose rule it is. `None`: this backend has no
/// such code.
fn named(kind: i32) -> (r: Option<(FaultOrigin, &'static str)>)
    ensures
        r matches Some(x) ==> !(x.0 is Driver),
{
    let known = match kind {
        NOT_WRITTEN => (FaultOrigin::Backend, "not written"),
        UNKNOWN_KERNEL => (
            FaultOrigin::Backend,
            "unknown kernel (no table entry has the launch's digest)",
        ),
        UNFIT => (FaultOrigin::Backend, "unfit"),
        REFUSED_BLOCK => (FaultOrigin::Backend, "block other than the registered one"),
        REFUSED_PTR_DEVICE => (FaultOrigin::Contract, "pointer word on another device"),
        REFUSED_GRID => (FaultOrigin::Backend, "grid not of three dimensions"),
        REFUSED_COPY_LENGTH => (FaultOrigin::Contract, "copy pair of unequal lengths"),
        REFUSED_CODE => (FaultOrigin::Backend, "code other than the entry's digest"),
        REFUSED_SCALAR => (FaultOrigin::Backend, "scalar past its width"),
        REFUSED_WORDS => (FaultOrigin::Backend, "words not of the pick's or collective's form"),
        REFUSED_SIZES => (
            FaultOrigin::Backend,
            "slots that do not pack against the registered sizes",
        ),
        REFUSED_MIXED => (
            FaultOrigin::Backend,
            "an op mixing a pick or collective with other calls",
        ),
        REFUSED_READBACK => (
            FaultOrigin::Contract,
            "capture read-back other than its calls in order",
        ),
        REFUSED_OTHER_DEVICE => (
            FaultOrigin::Contract,
            "slot, buffer, op or graph of another device or handle",
        ),
        REFUSED_TICKET => (FaultOrigin::Contract, "ticket of another device or of no event here"),
        REFUSED_KERNEL_SIZES => (
            FaultOrigin::Backend,
            "packed sizes other than the kernel's registered sizes",
        ),
        REFUSED_PICK => (FaultOrigin::Backend, "BLASLt pick never admitted on this device"),
        REFUSED_LIB_STREAM => (
            FaultOrigin::Backend,
            "library call or collective on a stream other than 0",
        ),
        REFUSED_NO_LIBRARY => (FaultOrigin::Backend, "BLASLt not opened, or of another vendor"),
        REFUSED_COMM => (
            FaultOrigin::Contract,
            "communicator of another device, ended, or used by a captured graph that lives",
        ),
        REFUSED_ZERO_GRID => (
            FaultOrigin::Contract,
            "grid with a zero dimension (a unit with no items)",
        ),
        REFUSED_ZERO_COPY => (FaultOrigin::Contract, "copy pair of zero bytes"),
        REFUSED_COPY_OVERLAP => (FaultOrigin::Contract, "copy pair whose ranges overlap"),
        REFUSED_COPY_DEVICE => (
            FaultOrigin::Contract,
            "copy range on neither this device nor its live staging slot's",
        ),
        REFUSED_WORKSPACE => (
            FaultOrigin::Backend,
            "BLASLt workspace address and length not both zero or both set",
        ),
        REFUSED_NULL_OPERAND => (FaultOrigin::Backend, "BLASLt call with a null operand"),
        REFUSED_ALIGN => (
            FaultOrigin::Contract,
            "device allocation base not a multiple of 256 bytes",
        ),
        REFUSED_OVERLAP => (FaultOrigin::Contract, "device allocation meeting one given before"),
        REFUSED_EMPTY_COLL => (FaultOrigin::Backend, "collective of zero elements"),
        REFUSED_PICK_ROWS => (
            FaultOrigin::Backend,
            "BLASLt row count outside the admitted pick's bucket (lo, hi]",
        ),
        REFUSED_WORKSPACE_SHORT => (
            FaultOrigin::Backend,
            "BLASLt workspace shorter than the admitted pick needs",
        ),
        REFUSED_COMM_NOT_COLLECTIVE => (
            FaultOrigin::Contract,
            "communicator on a launch that is not a collective",
        ),
        REFUSED_COLLECTIVE_NO_COMM => (
            FaultOrigin::Contract,
            "collective that names no communicator",
        ),
        REFUSED_COMM_NOT_JOINED => (
            FaultOrigin::Contract,
            "collective on a communicator this handle has not joined, or has ended",
        ),
        REFUSED_OTHER_RANK => (
            FaultOrigin::Contract,
            "collective of another rank than the one this handle joined at",
        ),
        REFUSED_NOT_ONE_A_RANK => (
            FaultOrigin::Contract,
            "collective in an event without one launch for each rank",
        ),
        REFUSED_OTHER_WORLD => (
            FaultOrigin::Backend,
            "collective loaded for another group size than its library was opened for",
        ),
        REFUSED_ABORTED => (
            FaultOrigin::Contract,
            "call after an abort began in the handle's group",
        ),
        REFUSED_ABORT_UNFINISHED => (
            FaultOrigin::Backend,
            "an abort that has not ended the device's work",
        ),
        REFUSED_NOT_AS_ASKED => (FaultOrigin::Contract, "a ticket other than asked for"),
        REFUSED_KERNEL => (FaultOrigin::Contract, "kernel of another handle"),
        REFUSED_GRAPH => (FaultOrigin::Contract, "graph of another handle, or destroyed"),
        REFUSED_OTHER_RANKS_JOIN => (
            FaultOrigin::Backend,
            "join given up, another rank's was refused",
        ),
        REFUSED_JOIN_UNFINISHED => (FaultOrigin::Backend, "join that did not end within its limit"),
        REFUSED_DRAIN_UNFINISHED => (
            FaultOrigin::Backend,
            "a drain, with no abort begun, that has not ended within its limit",
        ),
        REFUSED_GIVEN_UP => (FaultOrigin::Backend, "a device that was given up before"),
        REFUSED_UNTUNED => (
            FaultOrigin::Backend,
            "a communicator that the pinned tuner plugin does not count",
        ),
        REFUSED_COLD_COMM => (
            FaultOrigin::Backend,
            "a collective that its communicator made no plain call for before a capture",
        ),
        REFUSED_BARE_UPLOAD => (FaultOrigin::Backend, "an upload without an event of its own"),
        REFUSED_ONE_COPY => (
            FaultOrigin::Contract,
            "a slot for one copy in a call that is no upload of all of it",
        ),
        REFUSED_LANES => (
            FaultOrigin::Backend,
            "a capture in an order of other calls, or of more lanes than this device records",
        ),
        REFUSED_BESIDE => (
            FaultOrigin::Backend,
            "a capture in an order that lets a collective or a library call run beside another op that it must not",
        ),
        REFUSED_BY_VALUE => (
            FaultOrigin::Backend,
            "table of a struct or tensor map parameter other than the kernel's",
        ),
        REFUSED_BY_VALUE_HERE => (
            FaultOrigin::Backend,
            "struct or tensor map parameter that this device does not pack",
        ),
        REFUSED_NO_WATCH => (FaultOrigin::Backend, "a host wait whose limit no thread holds"),
        _ => return None,
    };
    Some(known)
}

/// **What a refusal code of this backend means**: whose rule it is, its words, and the launch, copy
/// pair or operand that it names. A code of -1000 or below is `kind * 1000 - index`, as the
/// device's own checks write it. `None` for a driver's own code.
pub fn refusal(code: i32) -> (r: Option<(FaultOrigin, &'static str, Option<u32>)>)
    ensures
        r matches Some(x) ==> !(x.0 is Driver),
{
    if code >= 0 {
        return None;
    }
    let n = -(code as i64);
    if n < 100 {
        let (origin, reason) = named(code)?;
        Some((origin, reason, None))
    } else {
        let (origin, reason) = named(-((n / 1000) as i32))?;
        Some((origin, reason, Some((n % 1000) as u32)))
    }
}

/// The fault of a call that ended with `code`: this backend's own refusal by its words, any other
/// code as the driver's.
pub fn fault(kind: FaultKind, code: i32) -> (f: Fault)
    ensures
        f.kind == kind,
{
    match refusal(code) {
        Some((origin, reason, index)) => Fault::ours(kind, origin, reason, index),
        None => Fault::driver(kind, code),
    }
}

/// The refusal `kind` of launch or copy pair `at`, before anything was queued. It is never reported
/// as the driver's: a `kind` that the table lacks is a refusal without a name.
pub fn refused_at(kind: i32, at: usize) -> (f: Fault)
    ensures
        f.kind is NotEnqueued && !(f.origin is Driver),
{
    let (origin, reason) = match named(kind) {
        Some(x) => x,
        None => (FaultOrigin::Backend, "a refusal without a name"),
    };
    Fault::ours(FaultKind::NotEnqueued, origin, reason, place_at(at))
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// A kind that the table lacks is a refusal of this backend without a name, at its place, and
    /// never the driver's.
    #[test]
    fn an_unknown_refusal_is_not_the_drivers() {
        for kind in [0, 7, -99, i32::MIN] {
            let f = refused_at(kind, 3);
            assert_eq!(
                (f.origin, f.code(), f.index),
                (FaultOrigin::Backend, None, Some(3)),
                "{kind}"
            );
        }
    }

    /// **A refusal names its cause, whose rule it is, and its place**, at place 0, 999 and past it:
    /// `refused_at` keeps the place apart from the code, which has room for none over 999. A
    /// driver's code stays the driver's.
    #[test]
    fn a_refusal_names_its_cause_and_its_place() {
        for (kind, origin) in [
            (UNKNOWN_KERNEL, FaultOrigin::Backend),
            (REFUSED_BLOCK, FaultOrigin::Backend),
            (REFUSED_PTR_DEVICE, FaultOrigin::Contract),
            (REFUSED_COPY_DEVICE, FaultOrigin::Contract),
            (REFUSED_ZERO_GRID, FaultOrigin::Contract),
            (REFUSED_OTHER_RANK, FaultOrigin::Contract),
            (REFUSED_OTHER_WORLD, FaultOrigin::Backend),
        ] {
            let (whose, words, _) = refusal(kind).expect("one of ours");
            assert_eq!(whose, origin, "{words}");
            for at in [0, 3, 999, 1000, 70_000] {
                let want = Fault {
                    kind: FaultKind::NotEnqueued,
                    origin,
                    driver_code: 0,
                    reason: words,
                    index: Some(at),
                };
                assert_eq!(refused_at(kind, at as usize), want);
            }
            assert_eq!(
                fault(FaultKind::Device, kind * 1000 - 3).index,
                Some(3),
                "a code of the device's own checks"
            );
        }
        assert_eq!(
            refusal(-7003),
            Some((
                FaultOrigin::Contract,
                "pointer word on another device",
                Some(3)
            ))
        );
        for code in [700, 2, 0, -99, -99_000, i32::MIN] {
            assert_eq!(
                fault(FaultKind::Device, code),
                Fault::driver(FaultKind::Device, code),
                "none of ours"
            );
        }
    }

    /// **A device that did not open says so in the driver's words**, and one without a GPU lease by
    /// what is set.
    #[test]
    fn a_refused_device_has_the_drivers_words() {
        use crate::device::{DeviceOpenRefusal, MatrixLibraryRefusal};
        use crate::backend::vendor::GpuOpenRefusal;
        use coral_driver_ffi::{FfiErr, LOADER_ENV};
        for var in LOADER_ENV {
            let refused = || FfiErr::EnvRefused((*var).to_string());
            let words = refused().to_string();
            assert!(words.starts_with(&format!("{var} is set: ")), "{words}");
            assert_eq!(
                GpuOpenRefusal::from(DeviceOpenRefusal::Ffi(refused())).why,
                words
            );
            assert_eq!(MatrixLibraryRefusal::Ffi(refused()).to_string(), words);
        }
        let said = GpuOpenRefusal::from(DeviceOpenRefusal::NoLease { job: "17".into() }).why;
        assert!(
            said.starts_with("SLURM_JOB_ID is 17 and CORAL_GPU_LEASE is not set: "),
            "{said}"
        );
    }

    /// **A GPU that was still running when its opening was refused is held for the right cause**:
    /// the driver's code, or the limit of this backend. One that came to rest, or was never open,
    /// is not held.
    #[test]
    fn a_refused_gpu_is_held_by_its_own_cause() {
        use crate::backend::vendor::GpuOpenRefusal;
        use crate::device::DeviceOpenRefusal;
        use coral_driver_ffi::{FfiErr, VendorError};
        use coral_runtime_plugin::plugin::open::HeldWhy;
        let outside = || FfiErr::ClosureOutside("a library".into());
        let after = |rest| {
            GpuOpenRefusal::from(DeviceOpenRefusal::Ffi(FfiErr::AfterOpen {
                why: Box::new(outside()),
                rest,
            }))
            .held
        };
        let by = |code| Some(HeldWhy::Failed(Some(fault(FaultKind::Device, code))));
        assert_eq!(after(VendorError::check(719)), by(719));
        assert_eq!(
            after(Err(VendorError::NOT_READY)),
            by(REFUSED_DRAIN_UNFINISHED),
            "no word of the driver's"
        );
        assert_eq!(
            (
                after(Ok(())),
                GpuOpenRefusal::from(DeviceOpenRefusal::Ffi(outside())).held
            ),
            (None, None)
        );
    }
}
