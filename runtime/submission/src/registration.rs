//! The session authority: the only maker of a session's logs, capture records, grants and in-flight
//! records. `SessionAuthority::register` gives out at most one [`DeviceRegistration`] for each
//! device id, a GPU's or a host's, and a registration holds that device id's one fresh `Log`,
//! `Captures`, `Grants` and `MaybeRunning`.
//!
//! No caller gives a session number, and nothing is ensured about which number an authority has:
//! verified code cannot prove that two authorities have the same one, so it cannot give a token of
//! one session to a log of the other. (Two sessions' numbers do differ, `number.rs`: whoever holds
//! marks of both with two handles can prove it, `crate::mark`.) This holds of verified code: plain
//! Rust can still make a token from nothing (`Tracked::assume_new`), and whoever holds a device
//! id's log can record on it work that never ran.
use crate::grants::Grants;
use crate::in_flight::MaybeRunning;
use crate::mark::{DeviceMark, MarkRight};
use crate::tokens::{Captures, Log, SessionIds};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::CommId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::CommPlace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{RecordedGraph, SessionId, Submission};
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

/// The right to make the logs and capture records of one session. Not `Clone`: a copy would
/// register a device id twice.
pub struct SessionAuthority {
    /// The session, and the device ids of it that have records.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    ids: Tracked<SessionIds>,
    /// The device ids registered so far.
    device_ids: Vec<u64>,
}

impl SessionAuthority {
    /// No device id stands in the list twice, and every one that has records stands in it.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        &&& self.device_ids@.no_duplicates()
        &&& forall|r: u64| #[trigger]
            self.ids@.taken().contains(DeviceId(r as nat)) ==> self.device_ids@.contains(r)
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.ids@.sid()
    }

    /// The device ids registered so far.
    pub closed spec fn taken(&self) -> ISet<u64> {
        ISet::new(|r: u64| self.device_ids@.contains(r))
    }

    /// The authority of a new session, with no device id registered.
    pub fn open() -> (a: SessionAuthority)
        ensures
            a.taken() == ISet::<u64>::empty(),
    {
        let a = SessionAuthority { ids: SessionIds::open(), device_ids: Vec::new() };
        assert(a.taken() =~= ISet::<u64>::empty());
        a
    }

    /// The one registration of device id `device_id` in this session. `None`: the device id was
    /// registered before.
    pub fn register(&mut self, device_id: u64) -> (r: Option<DeviceRegistration>)
        ensures
            final(self).sid() == old(self).sid(),
            final(self).taken() == old(self).taken().insert(device_id),
            r is None <==> old(self).taken().contains(device_id),
            r matches Some(s) ==> s.sid() == old(self).sid() && s.at() == device_id,
    {
        proof {
            use_type_invariant(&*self);
        }
        let mut device_ids: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.device_ids.len()
            invariant
                i <= self.device_ids@.len(),
                *self == *old(self),
                device_ids@ == self.device_ids@.take(i as int),
                !device_ids@.contains(device_id),
            decreases self.device_ids@.len() - i,
        {
            let r = self.device_ids[i];
            if r == device_id {
                assert(self.device_ids@[i as int] == device_id);
                assert(self.taken() =~= self.taken().insert(device_id));
                return None;
            }
            let ghost before = device_ids@;
            device_ids.push(r);
            i += 1;
            proof {
                assert(device_ids@ =~= self.device_ids@.take(i as int));
                lemma_push_contains(before, r);
            }
        }
        proof {
            assert(device_ids@ =~= self.device_ids@);
            lemma_push_contains(device_ids@, device_id);
        }
        device_ids.push(device_id);
        self.device_ids = device_ids;
        assert(self.taken() =~= old(self).taken().insert(device_id));
        let ghost dev = DeviceId(device_id as nat);
        let (log, caps, grants, in_flight, right) = SessionIds::fresh(
            Tracked(self.ids.borrow_mut()),
            Ghost(dev),
        );
        Some(DeviceRegistration { log, caps, grants, in_flight, device_id, right })
    }
}

/// **A session whose device ids are all registered**: what is left of its authority once nothing
/// more is to be registered. It keeps the session and the registered device ids, for whoever names
/// the session's memory. No code can register a device id with it:
///
/// ```compile_fail,E0599
/// fn registers(s: &mut coral_runtime_submission::registration::RegisteredSession) -> bool {
///     s.register(0).is_some()
/// }
/// ```
///
/// Not `Clone`: its holder is the only next owner of the session. Only [`SessionAuthority::close`]
/// makes one.
pub struct RegisteredSession {
    from: SessionAuthority,
}

impl RegisteredSession {
    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.from.sid()
    }

    /// The device ids registered.
    pub closed spec fn taken(&self) -> ISet<u64> {
        self.from.taken()
    }

    /// The device ids registered, in the order they were registered.
    pub fn device_ids(&self) -> (r: &[u64])
        ensures
            r@.no_duplicates(),
            forall|x: u64| #[trigger] self.taken().contains(x) <==> r@.contains(x),
    {
        proof {
            use_type_invariant(&self.from);
        }
        self.from.device_ids.as_slice()
    }
}

impl SessionAuthority {
    /// Ends the registration: no device id of this session can be registered any more.
    pub fn close(self) -> (s: RegisteredSession)
        ensures
            s.sid() == self.sid(),
            s.taken() == self.taken(),
    {
        RegisteredSession { from: self }
    }
}

/// `x` added at the end is the one new element.
proof fn lemma_push_contains(s: Seq<u64>, x: u64)
    ensures
        forall|r: u64| #[trigger] s.push(x).contains(r) <==> s.contains(r) || r == x,
{
    let t = s.push(x);
    assert(t[s.len() as int] == x);
    assert forall|r: u64| s.contains(r) implies #[trigger] t.contains(r) by {
        let k = choose|k: int| 0 <= k < s.len() && s[k] == r;
        assert(t[k] == r);
    }
}

/// **The one registration of a device id in a session**, with its fresh log, capture record, grants
/// and in-flight record. Whoever opens the device takes it by value.
pub struct DeviceRegistration {
    log: Log,
    caps: Captures,
    grants: Grants,
    in_flight: MaybeRunning,
    device_id: u64,
    /// The right to say which handle the device id has.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    right: Tracked<MarkRight>,
}

impl DeviceRegistration {
    /// All four records are fresh, and of this session and device id.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        &&& self.log.wf()
        &&& self.log.entries() == Seq::<Submission>::empty()
        &&& self.log.dev() == DeviceId(self.device_id as nat)
        &&& self.caps.graphs() == IMap::<nat, RecordedGraph>::empty()
        &&& self.caps.sid() == self.log.sid()
        &&& self.caps.dev() == DeviceId(self.device_id as nat)
        &&& self.grants.given() == Seq::<(DeviceId, int, nat)>::empty()
        &&& self.grants.joins() == IMap::<CommId, CommPlace>::empty()
        &&& self.grants.sid() == self.log.sid()
        &&& self.grants.dev() == DeviceId(self.device_id as nat)
        &&& self.in_flight.entries() == Seq::<Submission>::empty()
        &&& self.in_flight.sid() == self.log.sid()
        &&& self.in_flight.dev() == DeviceId(self.device_id as nat)
        &&& self.right@.sid() == self.log.sid()
        &&& self.right@.dev() == DeviceId(self.device_id as nat)
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.log.sid()
    }

    /// The device id, by index of the deployment's device table.
    pub closed spec fn at(&self) -> u64 {
        self.device_id
    }

    /// The device id.
    pub fn device_id(&self) -> (r: u64)
        ensures
            r == self.at(),
    {
        self.device_id
    }

    /// The device id's log, capture record, grants and in-flight record. The registration is used
    /// up.
    pub fn into_records(self) -> (r: (Log, Captures, Grants, MaybeRunning))
        ensures
            r.0.wf(),
            r.0.entries() == Seq::<Submission>::empty(),
            r.0.sid() == self.sid(),
            r.0.dev() == DeviceId(self.at() as nat),
            r.1.graphs() == IMap::<nat, RecordedGraph>::empty(),
            r.1.sid() == self.sid(),
            r.1.dev() == DeviceId(self.at() as nat),
            r.2.given() == Seq::<(DeviceId, int, nat)>::empty(),
            r.2.joins() == IMap::<CommId, CommPlace>::empty(),
            r.2.sid() == self.sid(),
            r.2.dev() == DeviceId(self.at() as nat),
            r.3.entries() == Seq::<Submission>::empty(),
            r.3.sid() == self.sid(),
            r.3.dev() == DeviceId(self.at() as nat),
    {
        proof {
            use_type_invariant(&self);
        }
        (self.log, self.caps, self.grants, self.in_flight)
    }

    /// **Says which handle the device id has**: `id` is the id of a ghost value of the handle's
    /// own. Every mark of this session and device id says the same (`DeviceMark::lemma_same`), so
    /// the records and the right go together: a registration is used up by its one handle.
    pub fn into_marked_records(self, id: Ghost<Loc>) -> (r: (
        (Log, Captures, Grants, MaybeRunning),
        Tracked<DeviceMark>,
    ))
        ensures
            r.0.0.wf(),
            r.0.0.entries() == Seq::<Submission>::empty(),
            r.0.0.sid() == self.sid(),
            r.0.0.dev() == DeviceId(self.at() as nat),
            r.0.1.graphs() == IMap::<nat, RecordedGraph>::empty(),
            r.0.1.sid() == self.sid(),
            r.0.1.dev() == DeviceId(self.at() as nat),
            r.0.2.given() == Seq::<(DeviceId, int, nat)>::empty(),
            r.0.2.joins() == IMap::<CommId, CommPlace>::empty(),
            r.0.2.sid() == self.sid(),
            r.0.2.dev() == DeviceId(self.at() as nat),
            r.0.3.entries() == Seq::<Submission>::empty(),
            r.0.3.sid() == self.sid(),
            r.0.3.dev() == DeviceId(self.at() as nat),
            r.1@.sid() == self.sid(),
            r.1@.dev() == DeviceId(self.at() as nat),
            r.1@.id() == id@,
    {
        proof {
            use_type_invariant(&self);
        }
        let tracked mark = self.right.get().write(id@);
        ((self.log, self.caps, self.grants, self.in_flight), Tracked(mark))
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{DeviceRegistration, SessionAuthority};

    /// A session registers all its device ids first and then hands each registration to the thread
    /// that opens the device.
    #[test]
    fn a_registration_goes_to_another_thread() {
        fn sends<T: Send>() {}
        sends::<DeviceRegistration>();
    }

    /// A device id is registered once a session; other device ids and other sessions are not
    /// touched by it.
    #[test]
    fn a_device_id_is_registered_once_a_session() {
        let mut s = SessionAuthority::open();
        assert_eq!(s.register(3).map(|x| x.device_id()), Some(3));
        assert_eq!(s.register(0).map(|x| x.device_id()), Some(0));
        assert!(
            s.register(3).is_none() && s.register(0).is_none(),
            "a row was seated twice"
        );
        assert!(s.register(4).is_some(), "control: a fresh row");
        assert!(
            SessionAuthority::open().register(3).is_some(),
            "control: the row in another session"
        );
    }

    /// A closed session says which device ids were registered, a refused second registration not
    /// counted.
    #[test]
    fn a_closed_session_keeps_its_device_ids() {
        let mut s = SessionAuthority::open();
        assert!(s.register(3).is_some() && s.register(0).is_some() && s.register(3).is_none());
        assert_eq!(s.close().device_ids(), [3, 0]);
    }
}
