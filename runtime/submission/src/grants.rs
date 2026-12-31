//! **What a device id was given**: the memory that the driver gave a device and the communicators
//! that the device joined ([`Grants`]), beside its `Log` and its `Captures`. A device id has one,
//! from its `DeviceRegistration`. The two functions that record what a driver or a library did are
//! in [`record`] (trust assumption `record-grant`).
//!
//! Memory comes in two steps, because a handle checks the address that the driver answers and may
//! refuse it. [`record::record_grant`] says that the driver gave it ([`Gave`]), and
//! [`Grants::keep`] adds it to what the device id was given. A handle that refuses an address drops
//! its `Gave`, and the memory is never listed as given. That is safe: a run may use only listed
//! memory.
//!
//! What was given stays given for the session: no function takes a range out, since no handle gives
//! memory back before it closes.
use coral_spec::execution::kernel_contract::CommId;
use coral_spec::execution::communicators::CommPlace;
use crate::tokens::RecordsPermit;
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::SessionId;
use vstd::prelude::*;

pub mod record;

verus! {

/// **What one device id of one session was given.** The fields are private and it is not `Clone`:
/// only the functions of this module and of [`record`] change it, and only a `DeviceRegistration`
/// holds a new one.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
pub struct Grants {
    given: Ghost<Seq<(DeviceId, int, nat)>>,
    joins: Ghost<IMap<CommId, CommPlace>>,
    sid: Ghost<SessionId>,
    dev: Ghost<DeviceId>,
}

impl Grants {
    /// The memory that the device id was given: device, first byte and length of each allocation,
    /// in the order they were given.
    pub closed spec fn given(&self) -> Seq<(DeviceId, int, nat)> {
        self.given@
    }

    /// The communicators that the device id joined, each with what the vendor was told at the join.
    /// It stays after a communicator's end.
    pub closed spec fn joins(&self) -> IMap<CommId, CommPlace> {
        self.joins@
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.sid@
    }

    /// The device.
    pub closed spec fn dev(&self) -> DeviceId {
        self.dev@
    }

    /// Nothing given and nothing joined, for the device id that `new` is for. Only
    /// `SessionIds::fresh` has a [`RecordsPermit`].
    pub(crate) fn new(new: Tracked<&RecordsPermit>) -> (g: Grants)
        ensures
            g.given() == Seq::<(DeviceId, int, nat)>::empty(),
            g.joins() == IMap::<CommId, CommPlace>::empty(),
            g.sid() == new@.sid(),
            g.dev() == new@.dev(),
        no_unwind
    {
        Grants {
            given: Ghost(Seq::empty()),
            joins: Ghost(IMap::empty()),
            sid: Ghost(new@.sid()),
            dev: Ghost(new@.dev()),
        }
    }

    /// The device id keeps the memory that the driver gave it: it is listed as given from now on.
    /// `t` is used up, so one answer of the driver is listed once.
    pub fn keep(&mut self, t: Tracked<Gave>)
        requires
            t@.sid() == old(self).sid() && t@.dev() == old(self).dev(),
        ensures
            final(self).given() == old(self).given().push(
                (old(self).dev(), t@.gave_base(), t@.gave_len()),
            ),
            final(self).joins() == old(self).joins(),
            final(self).sid() == old(self).sid() && final(self).dev() == old(self).dev(),
    {
        self.given = Ghost(self.given@.push((t@.dev, t@.base, t@.len)));
    }
}

/// **That the driver gave a device id some memory**, which the device id has not kept yet. Only
/// [`record::record_grant`] makes one. Linear.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
pub tracked struct Gave {
    ghost sid: SessionId,
    ghost dev: DeviceId,
    ghost base: int,
    ghost len: nat,
}

impl Gave {
    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.sid
    }

    /// The device.
    pub closed spec fn dev(&self) -> DeviceId {
        self.dev
    }

    /// The first byte's address, as the driver answered it.
    pub closed spec fn gave_base(&self) -> int {
        self.base
    }

    /// The length that the driver was asked for.
    pub closed spec fn gave_len(&self) -> nat {
        self.len
    }
}

} // verus!
