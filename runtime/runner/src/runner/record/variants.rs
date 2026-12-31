//! The enums whose variants carry data, apart so that the lint exception below covers only the
//! accessors Verus generates for them; plain cargo, which has no accessors, still denies a missing
//! variant doc. These are run-time types, so the module needs vstd's prelude in plain cargo too.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
use coral_plan_ir::data::LaunchData;
use coral_runtime_plugin::plugin::backend::{DevRange, FaultAt};
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
use vstd::prelude::*;

verus! {

/// What one event of a record does on the device.
pub enum Doing<'a> {
    /// The event's whole launch list, from the sealed plan, in contract order, on every device it
    /// runs on: the pack takes this device's own launches (`launches_on`), and a collective's needs
    /// the whole list to see one launch a rank.
    Launch(&'a [LaunchData]),
    /// An upload of the device's top staging slot into device range `dst`; event `fill` of the
    /// record is the host unit that filled that slot.
    Upload {
        /// The device range it writes.
        dst: DevRange,
        /// The record's event (an index) that filled the slot.
        fill: usize,
    },
    /// A readback of device range `src` into the record's outbox `dst`.
    Read {
        /// The device range it reads.
        src: DevRange,
        /// The outbox's range on the reading host, as the record's frame names it.
        dst: DevRange,
    },
    /// A copy of device range `src` into the device's top kept slot, which lies at `dst`: the slot
    /// keeps the bytes for a later `RestoreCopy`.
    Keep {
        /// The device range it reads.
        src: DevRange,
        /// The kept slot's range.
        dst: DevRange,
    },
    /// A copy of the device's top kept slot, which lies at `src`, into device range `dst`: no host
    /// code runs between the copy that filled the slot and this one.
    RestoreCopy {
        /// The kept slot's range.
        src: DevRange,
        /// The device range it writes.
        dst: DevRange,
    },
    /// Host unit `unit` (an index into the record's host units) on its host: it copies `from` into
    /// the top staging slot of device `dev`, which the upload after it reads.
    Host {
        /// The device whose staging slot it fills (the owner is that device's home host), by index
        /// into the devices.
        dev: usize,
        /// The unit, by index.
        unit: usize,
        /// The source: its bytes and their host range, as the session's `HostAddresses` gave them.
        from: LiveHostSlice<'a>,
        /// The staging slot's range it writes, as the record's frame names it.
        dst: DevRange,
    },
}

impl<'a> Doing<'a> {
    /// Whether it is a host unit.
    pub fn is_host(&self) -> (b: bool)
        ensures
            b == (*self is Host),
    {
        matches!(self, Doing::Host { .. })
    }
}

/// Where an event's entry goes: a device's log or a host's log, by index into the sides' devices or
/// hosts.
#[derive(Clone, Copy)]
pub enum LogOwner {
    /// Device `.0`.
    Device(usize),
    /// Host `.0`.
    Host(usize),
}

impl LogOwner {
    /// Whether two owners are the same owner.
    pub fn same(&self, o: &LogOwner) -> (b: bool)
        ensures
            b == (*self == *o),
    {
        match (self, o) {
            (LogOwner::Device(a), LogOwner::Device(b)) => *a == *b,
            (LogOwner::Host(a), LogOwner::Host(b)) => *a == *b,
            _ => false,
        }
    }
}

/// Why an invocation was not submitted whole.
pub enum InvocationRefused {
    /// Nothing was queued: the runner's own check refused (no slot left), or the first call was
    /// refused before the vendor queued anything. The session ends on it as on any error after the
    /// link.
    NothingQueued(Option<FaultAt>),
    /// Some of the record may be on the device: the session faults.
    Faulted(FaultAt),
    /// The caller gave fewer slots than the record's uploads, readbacks and copies of kept slots
    /// need, and part of the record was already queued: the record is incomplete and the session
    /// faults.
    OutOfSlots,
    /// The top slot of the kind that event `.0` uses (a host unit's staging slot, a readback's
    /// slot, a copy's kept slot) is not at the range that the event names: the caller's slots are
    /// out of order, or lie on another host. When the event is not the record's first, part of the
    /// record was queued and the session faults.
    WrongSlot(usize),
    /// The top staging slot's length is not that of the range upload event `.0` writes: the
    /// caller's slots are out of order. When the event is not the record's first, part of the
    /// record was queued and the session faults.
    SlotLength(usize),
}

} // verus!
