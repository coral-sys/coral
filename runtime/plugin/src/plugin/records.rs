//! **What a device handle keeps for its device id, shown to any reader**: its log, captured graphs,
//! grants, and what a failed call may have left in flight ([`BorrowedRecords`]). A handle's view
//! says what they hold ([`DeviceRecords`]), so a backend cannot say one thing of itself and have
//! another on record.
use super::backend::Device;
use super::backend::HandleView;
use coral_runtime_submission::grants::Grants;
use coral_runtime_submission::in_flight::MaybeRunning;
use coral_runtime_submission::tokens::{Captures, Log};
use coral_spec::execution::kernel_contract::CommId;
use coral_spec::execution::communicators::CommPlace;
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::{RecordedGraph, SessionId, SubmitLog};
use vstd::prelude::*;

verus! {

/// **What one GPU's records hold**: the fields of a handle's view that are on record. A view has
/// more fields, which nothing checks against a record. The evidence that records were seen uses
/// this type, so that it cannot say anything of the others.
pub ghost struct DeviceOnRecord {
    /// The session.
    pub sid: SessionId,
    /// The device.
    pub device: DeviceId,
    /// What was submitted, in order.
    pub log: SubmitLog,
    /// What a failed call may have left on the device.
    pub maybe_in_flight: SubmitLog,
    /// The captured graphs, by id.
    pub captured: IMap<nat, RecordedGraph>,
    /// The memory that the device was given: device, first byte and length.
    pub given: Seq<(DeviceId, int, nat)>,
    /// The communicators that the device joined.
    pub joins: IMap<CommId, CommPlace>,
}

/// What of the view `v` is on record.
// verus-lint: allow(no-new-open-spec): one field from each field of the view
#[verifier::opaque]
pub open spec fn device_on_record(v: HandleView) -> DeviceOnRecord {
    DeviceOnRecord {
        sid: v.sid,
        device: v.device,
        log: v.log,
        maybe_in_flight: v.maybe_in_flight,
        captured: v.captured,
        given: v.given,
        joins: v.joins,
    }
}

/// The view `v` says what one device's records hold, and they are all of its session and device.
#[verifier::opaque]
pub open spec fn records_say(
    log: Log,
    caps: Captures,
    grants: Grants,
    in_flight: MaybeRunning,
    v: HandleView,
) -> bool {
    &&& log.wf() && log.sid() == v.sid && log.dev() == v.device && log.entries() == v.log
    &&& caps.sid() == v.sid && caps.dev() == v.device && caps.graphs() == v.captured
    &&& grants.sid() == v.sid && grants.dev() == v.device && grants.given() == v.given
        && grants.joins() == v.joins
    &&& in_flight.sid() == v.sid && in_flight.dev() == v.device && in_flight.entries()
        == v.maybe_in_flight
}

/// **One GPU's records, borrowed from the handle that keeps them.** Its holder knows that they are
/// there and what they hold, and can take none of them out: a borrowed `Log` and a borrowed ticket
/// would be enough to say that work is done (`observe_done`). So the fields are private:
///
/// ```compile_fail,E0616
/// use coral_runtime_plugin::plugin::records::BorrowedRecords;
/// use coral_runtime_submission::tokens::Log;
/// fn the_log<'a>(shown: &BorrowedRecords<'a>) -> &'a Log {
///     shown.log
/// }
/// ```
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read what it borrows"))]
pub struct BorrowedRecords<'a> {
    log: &'a Log,
    caps: &'a Captures,
    grants: &'a Grants,
    in_flight: &'a MaybeRunning,
}

/// The view `v` says what the records of `r` hold (`records_say`).
pub closed spec fn records_are(r: BorrowedRecords, v: HandleView) -> bool {
    records_say(*r.log, *r.caps, *r.grants, *r.in_flight, v)
}

impl<'a> BorrowedRecords<'a> {
    /// The records of a handle that has the view `v`.
    #[cfg_attr(not(verus_keep_ghost), allow(unused_variables, reason = "only proofs read the view"))]
    pub fn of(
        log: &'a Log,
        caps: &'a Captures,
        grants: &'a Grants,
        in_flight: &'a MaybeRunning,
        v: Ghost<HandleView>,
    ) -> (r: BorrowedRecords<'a>)
        requires
            records_say(*log, *caps, *grants, *in_flight, v@),
        ensures
            records_are(r, v@),
    {
        BorrowedRecords { log, caps, grants, in_flight }
    }

    /// Evidence that these records were shown, by a handle that has the view `v`. It says what of
    /// `v` is on record (`device_on_record`) and nothing else of it.
    pub fn shown(&self, v: Ghost<HandleView>) -> (r: Tracked<RecordsSeen>)
        requires
            records_are(*self, v@),
        ensures
            r@.says() == device_on_record(v@),
    {
        Tracked(RecordsSeen { shown: device_on_record(v@) })
    }
}

/// **Evidence that a handle with this view showed its records.** Only [`BorrowedRecords::shown`]
/// makes one, from the records themselves, so whoever has one for a handle got it from that handle.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
pub tracked struct RecordsSeen {
    ghost shown: DeviceOnRecord,
}

impl RecordsSeen {
    /// What the records held.
    pub closed spec fn says(&self) -> DeviceOnRecord {
        self.shown
    }
}

/// **A handle whose view is what the trusted records of its device id say.** The records come only
/// from that id's one `DeviceRegistration`, so a handle that shows them has them.
///
/// The promise counts only once `records` has returned, since Verus does not require every function
/// to end. So code that rests on it calls it, on each handle (`super::serving::seen::look`, which
/// needs the [`RecordsSeen`] that the call gives).
pub trait DeviceRecords: Device {
    /// This device's records.
    fn records(&self) -> (r: BorrowedRecords<'_>)
        requires
            self.wf(),
        ensures
            records_are(r, self.view()),
    ;
}

} // verus!
