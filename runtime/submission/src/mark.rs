//! **Which handle a device id of a session has** ([`DeviceMark`]). A ticket reaches its device with
//! its session and its device id alone. Nothing at run time says that no other handle has the same
//! two. This is a proof of it:
//!
//! A session has a ghost table with one line for each device id, and **no other session has its
//! number** (module `number`). So two marks of one session and one device id are of one line, and
//! say the same (`lemma_same`). Whoever opens the device writes the line, once (`MarkRight`): the
//! id of what the handle knows of its tickets. A handle and its tickets keep the mark, and a ticket
//! of the same session and device id is then a ticket of the same handle.
//!
//! Ghost values alone: nothing here can make a log, a ticket or evidence.
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::SessionId;
use crate::number::SessionNumber;
use vstd::prelude::*;
use vstd::resource::map::{GhostMapAuth, GhostPersistentPointsTo};
use vstd::resource::Loc;

verus! {

/// **The right to write the line of one device id**, once: `DeviceRegistration` has it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
pub(crate) tracked struct MarkRight {
    /// The session.
    tracked number: SessionNumber,
    /// The line of the device id: where its mark is written.
    tracked line: GhostPersistentPointsTo<DeviceId, Loc>,
    /// The mark, while it is not written.
    tracked mark: GhostMapAuth<(), Loc>,
}

impl MarkRight {
    /// Nothing is written, and the line leads here.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        &&& self.line.id() == self.number.table() && self.line.value() == self.mark.id()
        &&& self.mark@ == Map::<(), Loc>::empty()
    }

    /// The session.
    pub(crate) closed spec fn sid(&self) -> SessionId {
        self.number.sid()
    }

    /// The device id.
    pub(crate) closed spec fn dev(&self) -> DeviceId {
        self.line.key()
    }

    /// The line of device id `dev`, which had none, in the table of the session `number`.
    pub(crate) proof fn of(
        tracked number: &SessionNumber,
        tracked table: &mut GhostMapAuth<DeviceId, Loc>,
        dev: DeviceId,
    ) -> (tracked r: MarkRight)
        requires
            !old(table)@.contains_key(dev),
            old(table).id() == number.table(),
        ensures
            final(table).id() == old(table).id(),
            final(table)@.dom() == old(table)@.dom().insert(dev),
            r.sid() == number.sid() && r.dev() == dev,
    {
        let tracked (mark, _) = GhostMapAuth::<(), Loc>::new(Map::empty());
        let tracked line = table.insert(dev, mark.id()).persist();
        assert(line@ == (dev, mark.id()));
        assert(table@.dom() =~= old(table)@.dom().insert(dev));
        MarkRight { number: number.again(), line, mark }
    }

    /// **Writes the line**, for good.
    pub(crate) proof fn write(tracked self, id: Loc) -> (tracked m: DeviceMark)
        ensures
            m.sid() == self.sid() && m.dev() == self.dev() && m.id() == id,
    {
        use_type_invariant(&self);
        let tracked MarkRight { number, line, mut mark } = self;
        let tracked says = mark.insert((), id).persist();
        assert(says@ == ((), id));
        DeviceMark { number, line, says }
    }
}

/// **What the handle of one device id of a session says of itself**, for good. It can be held by
/// many.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
pub tracked struct DeviceMark {
    tracked number: SessionNumber,
    tracked line: GhostPersistentPointsTo<DeviceId, Loc>,
    tracked says: GhostPersistentPointsTo<(), Loc>,
}

impl DeviceMark {
    /// The line leads to what is said.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        self.line.id() == self.number.table() && self.line.value() == self.says.id()
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.number.sid()
    }

    /// The device id.
    pub closed spec fn dev(&self) -> DeviceId {
        self.line.key()
    }

    /// What the handle said: the id of a ghost value of its own.
    pub closed spec fn id(&self) -> Loc {
        self.says.value()
    }

    /// The same mark, for one more holder.
    pub proof fn again(tracked &self) -> (tracked m: DeviceMark)
        ensures
            m.sid() == self.sid() && m.dev() == self.dev() && m.id() == self.id(),
    {
        use_type_invariant(self);
        DeviceMark {
            number: self.number.again(),
            line: self.line.duplicate(),
            says: self.says.duplicate(),
        }
    }

    /// **One session and one device id have one mark.**
    pub proof fn lemma_same(tracked &self, tracked other: &DeviceMark)
        requires
            self.sid() == other.sid() && self.dev() == other.dev(),
        ensures
            self.id() == other.id(),
    {
        use_type_invariant(self);
        use_type_invariant(other);
        self.number.lemma_same(&other.number);
        let tracked mut line = self.line.duplicate();
        line.intersection_agrees(&other.line);
        let tracked mut says = self.says.duplicate();
        says.intersection_agrees(&other.says);
    }
}

/// Two sessions of one process, each with its own handle for device id `dev`: each session's marks
/// say its own handle, and the sessions have two numbers.
proof fn witness_two_sessions(dev: DeviceId, here: Loc, there: Loc)
    requires
        here != there,
{
    let tracked (mut a, _) = GhostMapAuth::<DeviceId, Loc>::new(Map::empty());
    let tracked (mut b, _) = GhostMapAuth::<DeviceId, Loc>::new(Map::empty());
    let tracked first = SessionNumber::fresh(a.id());
    let tracked second = SessionNumber::fresh(b.id());
    let tracked one = MarkRight::of(&first, &mut a, dev).write(here);
    let tracked two = MarkRight::of(&second, &mut b, dev).write(there);
    let tracked of_one = one.again();
    of_one.lemma_same(&one);
    assert(of_one.id() == here && two.id() == there);
    if one.sid() == two.sid() {
        one.lemma_same(&two);
        assert(false);
    }
    assert(one.sid() != two.sid() && one.dev() == two.dev());
}

} // verus!
