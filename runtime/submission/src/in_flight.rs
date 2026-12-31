//! **What a failed call may have left running on a device** ([`MaybeRunning`]), beside the device
//! id's `Log`, `Captures` and `Grants`. A `Log` holds only what a driver accepted. A call that
//! failed part way is in none of its entries, yet the device may be working on it. A device id has
//! one, from its `DeviceRegistration`. The one function that writes into it is in [`record`]
//! (trust assumption `record-in-flight`).
use crate::tokens::RecordsPermit;
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::{SessionId, SubmitLog};
use vstd::prelude::*;

pub mod record;

verus! {

/// **The entries of one device id's failed calls that the device may have received.** The fields
/// are private and it is not `Clone`: only [`record`] adds to it, nothing is ever taken out, and
/// only a `DeviceRegistration` holds a new one.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
pub struct MaybeRunning {
    entries: Ghost<SubmitLog>,
    sid: Ghost<SessionId>,
    dev: Ghost<DeviceId>,
}

impl MaybeRunning {
    /// The entries, in order: what each failed call would have logged.
    pub closed spec fn entries(&self) -> SubmitLog {
        self.entries@
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.sid@
    }

    /// The device.
    pub closed spec fn dev(&self) -> DeviceId {
        self.dev@
    }

    /// Nothing, for the device id that `new` is for. Only `SessionIds::fresh` has a
    /// [`RecordsPermit`].
    pub(crate) fn new(new: Tracked<&RecordsPermit>) -> (f: MaybeRunning)
        ensures
            f.entries() == Seq::empty(),
            f.sid() == new@.sid(),
            f.dev() == new@.dev(),
        no_unwind
    {
        MaybeRunning {
            entries: Ghost(Seq::empty()),
            sid: Ghost(new@.sid()),
            dev: Ghost(new@.dev()),
        }
    }
}

} // verus!
