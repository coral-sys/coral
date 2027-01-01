//! The devices and hosts that a session drives (`Sides`): the backend handles of the deployment's
//! devices (one or more) and one side per host (the host that fills, the host that reads). Every
//! device call goes to one of two streams of its device, that of the steps or that of the copies
//! (`STEPS`, `COPY_QUEUE`), and every host unit goes to its host's log. Each log, of both streams
//! together, has its entries in occurrence order (`ordered`): a call at occurrence `e` asks only
//! that every entry of ITS log comes before `e`, and that every occurrence its evidence names does
//! too (the core's `fences_forward`). So the parts of one collective go to two devices' logs at one
//! occurrence, and a record's host read may follow the next record's launches. A device's log in
//! the run is its handle's log followed by the entry a failed call may have left in flight
//! (`run_log`).
//!
//! Which entry waits on which is the caller's choice: each call takes the evidence it is to hold
//! (the `Done`s it waits on) and records exactly those waits.
#[cfg(verus_keep_ghost)]
use crate::runner::order::logs::{
    entries_wf, lemma_saws_list_nothing_fresh, lemma_saws_list_nothing_one_more,
    lemma_saw_refs_fresh, lemma_saw_refs_one_more, saws_list_nothing, saw_refs_logged, saws_before,
};
#[cfg(verus_keep_ghost)]
use crate::runner::held::{
    known_named, lemma_tokens_inv_saw, lemma_held_no_ticket, lemma_tickets_in_none,
    lemma_tickets_kept_fresh, lemma_tickets_kept_one_more, lemma_tokens_inv_fresh,
    lemma_tokens_inv_one_more, tickets_in, tickets_kept, log_before, named_before, tokens_inv,
    waits_held, lemma_waits_held_of, tok_ref,
};
#[cfg(verus_keep_ghost)]
use crate::runner::order::parts::{log_on_queues, logs_on_streams, on_queues};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    behind_copy, completes, copy_sent, dones_of, kept, known_of, pack_denotation, packs, pushed,
    same, same_handle, staged_mem, saw_pushed, waits_of, HandleView,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{
    done_sets, dones, lemma_held, ticket_sets, tokens, waits_in, HoldsDone, HoldsSubmitted,
};
use coral_runtime_plugin::plugin::backend::{Backend, DevRange, Fault, HostKernel, PackIn, Waits};
use coral_runtime_plugin::plugin::arena::SealedArena;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::arena::{every_registered_device, device_id_held};
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
use coral_runtime_plugin::plugin::host::{HostCall, HostSide};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{
    entry_dones, entry_tokens, held_known, held_waits, num_after, Submitted,
};
use coral_runtime_submission::tokens::Done;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{DeviceId, Mem};
use coral_spec::execution::memory::Args;
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    entry_edges, entry_has, entry_known, entry_num, entry_saw, entry_stream, entry_waits, logged,
    ref_lt, Know, SessionId, Submission, SubmitLog, Wait,
};
use vstd::prelude::*;

pub mod built_of;
pub mod drain;
mod entries;
pub mod host_read;
mod launched;
mod logs_map;
mod pack;
pub mod ran;
pub mod replay;
pub mod seen;
pub mod teardown;
#[cfg(verus_keep_ghost)]
pub use entries::*;
#[cfg(verus_keep_ghost)]
use logs_map::{dev_log, host_log, host_ran};

verus! {

/// A device's log in the run: its handle's log, then what a failed call may have left in flight.
// verus-lint: allow(no-new-open-spec): one concatenation; the run's logs and every call's ensures read it
pub open spec fn run_log(v: HandleView) -> SubmitLog {
    v.log + v.maybe_in_flight
}

/// Every occurrence entry `s` holds or saw comes before `e` (an `Op` holds one, a replay several; a
/// `Saw` lists the occurrences it saw done).
pub closed spec fn entry_before(s: Submission, e: EventRef) -> bool {
    &&& forall|o: EventRef| #[trigger] entry_has(s, o) ==> ref_lt(o, e)
    &&& forall|o: EventRef| #[trigger] entry_saw(s).contains(o) ==> ref_lt(o, e)
}

/// Log `log`, of a GPU when `gpu`, is on its queues (`log_on_queues`), its replays are well formed
/// (`entries_wf`), and it is in occurrence order, whichever queue an entry is on: every occurrence
/// an entry holds or saw comes before every occurrence a later entry holds. This is the core's
/// `logs_ordered` for one log. What a `Saw` lists counts on the earlier side only, since a host may
/// see an old `Done` after newer entries.
#[verifier::opaque]
pub closed spec fn ordered(log: SubmitLog, gpu: bool) -> bool {
    &&& log_on_queues(log, gpu)
    &&& forall|n1: int, n2: int, o1: EventRef, o2: EventRef|
        #![trigger entry_has(log[n1], o1), entry_has(log[n2], o2)]
        0 <= n1 < n2 < log.len() && entry_has(log[n1], o1) && entry_has(log[n2], o2) ==> ref_lt(
            o1,
            o2,
        )
    &&& forall|n1: int, n2: int, o1: EventRef, o2: EventRef|
        #![trigger entry_saw(log[n1]).contains(o1), entry_has(log[n2], o2)]
        0 <= n1 < n2 < log.len() && entry_saw(log[n1]).contains(o1) && entry_has(log[n2], o2)
            ==> ref_lt(o1, o2)
    &&& entries_wf(log)
}

/// Every occurrence of every entry of `log` comes before `e`.
pub closed spec fn before_log(log: SubmitLog, e: EventRef) -> bool {
    forall|n: int| 0 <= n < log.len() ==> entry_before(#[trigger] log[n], e)
}

/// Every occurrence a token of `ts` names (a ticket's or a `Done`'s) comes before `e`: a wait
/// points backward (`fences_forward`).
pub closed spec fn tokens_before_event(ts: Seq<ISet<Know>>, e: EventRef) -> bool {
    forall|i: int, k: Know|
        0 <= i < ts.len() && #[trigger] ts[i].contains(k) ==> match k {
            Know::Done(_, _, o, _) => ref_lt(o, e),
            Know::Submitted(_, _, o, _) => ref_lt(o, e),
        }
}

/// One call on a device handle at occurrence `at`. On success the handle is usable, its log gained
/// one `Op` at `at`, and what may be in flight is as before. On a refusal its log is unchanged. In
/// both cases its run log grew by at most one `Op` at `at`.
#[verifier::opaque]
pub open spec fn dev_call(v0: HandleView, v1: HandleView, at: EventRef, ok: bool) -> bool {
    &&& ok ==> v1.usable && v1.log.len() > 0 && v1.log.drop_last() == v0.log && v1.log.last() is Op
        && v1.log.last()->Op_at == at && v1.maybe_in_flight == v0.maybe_in_flight
    &&& !ok ==> v1.log == v0.log
    &&& run_log(v1) == run_log(v0) || (run_log(v1) == run_log(v0).push(run_log(v1).last())
        && run_log(v1).last() is Op && run_log(v1).last()->Op_at == at)
}

/// What a call that appended `new` after log `l0` at occurrence `at` showed of it: numbered after
/// the log and its tokens, each wait backed by a token it holds, its tokens named by the logs
/// `logs0` of session `sid` and before `at`, its tickets of devices `ids`.
#[verifier::opaque]
pub closed spec fn appended_ok(
    logs0: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    ids: ISet<DeviceId>,
    l0: SubmitLog,
    new: Submission,
    at: EventRef,
) -> bool {
    &&& num_after(l0, entry_known(new), entry_num(new))
    &&& waits_held(new, sid)
    &&& known_named(logs0, sid, entry_known(new))
    &&& named_before(entry_known(new), at)
    &&& tickets_in(entry_known(new), ids)
}

/// A launch's result as `pushed` states it: the ticket's tokens, or the fault's kind.
pub closed spec fn ticket_result<T: coral_runtime_plugin::plugin::held::HoldsSubmitted>(
    r: Result<Option<T>, Fault>,
) -> Result<Option<ISet<Know>>, coral_runtime_plugin::plugin::backend::FaultKind> {
    match r {
        Ok(Some(t)) => Ok(Some(tokens(&t))),
        Ok(None) => Ok(None),
        Err(f) => Err(f.kind),
    }
}

/// A copy's result as `pushed` states it: it always asks for a ticket, and a fault may hand the
/// slot back.
closed spec fn copy_result<T: coral_runtime_plugin::plugin::held::HoldsSubmitted, S>(
    r: Result<T, (Fault, S)>,
) -> Result<Option<ISet<Know>>, coral_runtime_plugin::plugin::backend::FaultKind> {
    match r {
        Ok(t) => Ok(Some(tokens(&t))),
        Err(f) => Err(f.0.kind),
    }
}

/// Every `Done` of `held` is of session `sid`.
pub closed spec fn dones_of_session(held: Seq<&Done>, sid: SessionId) -> bool {
    forall|i: int| 0 <= i < held.len() ==> (#[trigger] held[i]).sid() == sid
}

/// Evidence `held` backs the host-observed wait on occurrence `e` of device `dev` in session `sid`:
/// one of its `Done`s is that of `e`.
pub closed spec fn dones_back_wait(
    held: Seq<&Done>,
    sid: SessionId,
    dev: DeviceId,
    e: EventRef,
) -> bool {
    waits_of(sid, Seq::<ISet<Know>>::empty(), done_sets(held)).contains(Wait::HostObserved(e, dev))
}

/// The queue of a GPU that the steps go to; a host's log has this one alone.
pub const STEPS: u32 = 0;

/// The queue of a GPU for the copies between a page and its place in the host's memory, in a
/// session that gives them a queue of their own (`Sides::uses_copy_stream`).
pub const COPY_QUEUE: u32 = 1;

/// The queue that those copies go to: their own, or the steps'.
// verus-lint: allow(no-new-open-spec): the two numbers by the session's one choice; the record's words read it
pub open spec fn copies_queue(uses_copy_stream: bool) -> nat {
    if uses_copy_stream {
        COPY_QUEUE as nat
    } else {
        STEPS as nat
    }
}

/// The deployment's devices and hosts as a session drives them: one handle per device, one side per
/// host.
pub struct Sides<B: Backend> {
    devs: Vec<B>,
    hosts: Vec<HostSide>,
    live: bool,
    /// What the handles gave before the first call.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, which only proofs read"))]
    arena: SealedArena,
}

impl<B: Backend> Sides<B> {
    /// The devices' backend handles, one per device (one GPU: a list of one).
    pub closed spec fn devices(&self) -> Seq<B> {
        self.devs@
    }

    /// The hosts' sides.
    pub closed spec fn hosts(&self) -> Seq<HostSide> {
        self.hosts@
    }

    /// What the handles gave before the first call; they give nothing after it.
    pub closed spec fn arena(&self) -> SealedArena {
        self.arena
    }

    /// The host work done, as each host keeps it. At `(h, n)`: that of entry `n` of host `h`'s log.
    pub closed spec fn ran(&self) -> IMap<(DeviceId, int), HostWorkEntry> {
        let hs = self.hosts();
        let of = |x: DeviceId| host_ran(hs, x, hs.len() as int);
        IMap::new(
            |k: (DeviceId, int)| (of(k.0) matches Some(w) && 0 <= k.1 < w.len()),
            |k: (DeviceId, int)| of(k.0)->Some_0[k.1],
        )
    }

    /// The session may still log: no call has failed. A refused call of any handle ends it for
    /// good, also one refused before anything was queued, and every call that appends to a log asks
    /// for it, so no log grows after a failure.
    pub closed spec fn live(&self) -> bool {
        self.live
    }

    /// Whether the copies between a page and its place in the host's memory go to the copy stream,
    /// a queue of their own (`COPY_QUEUE`), or to the steps' queue. Verified startup decides it
    /// when it seals the arena, and no call changes it.
    // verus-lint: allow(no-new-open-spec): one word of the arena, which every call keeps whole
    pub open spec fn uses_copy_stream(&self) -> bool {
        self.arena().uses_copy_stream()
    }

    /// The queue that such a copy goes to.
    pub(crate) fn read_copies_queue(&self) -> (on: u32)
        ensures
            on == copies_queue(self.uses_copy_stream()),
            on == STEPS || (self.uses_copy_stream() && on == COPY_QUEUE),
    {
        if self.arena.check_uses_copy_stream() {
            COPY_QUEUE
        } else {
            STEPS
        }
    }

    /// The session every handle and side is of.
    pub closed spec fn sid(&self) -> SessionId {
        self.devs@[0].view().sid
    }

    /// The devices' ids: the owners whose entries may hold tickets and whose parts tickets name.
    // verus-lint: allow(no-new-open-spec): one membership over the handles; a caller shows its tickets are of these
    #[verifier::opaque]
    pub open spec fn dev_ids(&self) -> ISet<DeviceId> {
        ISet::new(
            |x: DeviceId|
                exists|d: int|
                    0 <= d < self.devices().len() && #[trigger] self.devices()[d].view().device
                        == x,
        )
    }

    /// The run's logs are these: each device's run log, and each host's.
    /// Opaque and open: the buffer history (`buffered.rs`) reveals it to build the next logs.
    #[verifier::opaque]
    pub open spec fn logs_are(&self, logs: IMap<DeviceId, SubmitLog>) -> bool {
        let ds = self.devices();
        let hs = self.hosts();
        &&& forall|d: int|
            0 <= d < ds.len() ==> logs.contains_key((#[trigger] ds[d]).view().device)
                && logs[ds[d].view().device] == run_log(ds[d].view())
        &&& forall|j: int|
            0 <= j < hs.len() ==> logs.contains_key((#[trigger] hs[j]).host()) && logs[hs[j].host()]
                == hs[j].log()
        &&& forall|x: DeviceId| #[trigger]
            logs.contains_key(x) ==> (exists|d: int|
                0 <= d < ds.len() && #[trigger] ds[d].view().device == x) || (exists|j: int|
                0 <= j < hs.len() && #[trigger] hs[j].host() == x)
    }

    /// The run's logs as a map: each device's run log and each host's log at its id.
    pub closed spec fn logs(&self) -> IMap<DeviceId, SubmitLog> {
        let ds = self.devices();
        let hs = self.hosts();
        IMap::new(
            |x: DeviceId|
                dev_log(ds, x, ds.len() as int) is Some || host_log(hs, x, hs.len() as int) is Some,
            |x: DeviceId|
                match dev_log(ds, x, ds.len() as int) {
                    Some(l) => l,
                    None => host_log(hs, x, hs.len() as int)->Some_0,
                },
        )
    }

    /// No two handles share a device, no host is a device, and no two host sides share a host.
    pub closed spec fn owners_apart(&self) -> bool {
        let ds = self.devices();
        let hs = self.hosts();
        &&& forall|d1: int, d2: int|
            0 <= d1 < ds.len() && 0 <= d2 < ds.len() && d1 != d2 ==> (
            #[trigger] ds[d1]).view().device != (#[trigger] ds[d2]).view().device
        &&& forall|j: int, d: int|
            0 <= j < hs.len() && 0 <= d < ds.len() ==> (#[trigger] hs[j]).host() != (
            #[trigger] ds[d]).view().device
        &&& forall|j1: int, j2: int|
            0 <= j1 < hs.len() && 0 <= j2 < hs.len() && j1 != j2 ==> (#[trigger] hs[j1]).host() != (
            #[trigger] hs[j2]).host()
    }

    /// One device's handle is well formed and of the session, its run log in order, nothing in
    /// flight while usable, and usable while the session is live.
    pub closed spec fn dev_ok(&self, b: B) -> bool {
        &&& b.wf()
        &&& b.view().sid == self.sid()
        &&& ordered(run_log(b.view()), self.uses_copy_stream())
        &&& b.view().usable ==> b.view().maybe_in_flight.len() == 0
        &&& self.live ==> b.view().usable
    }

    /// The handles and the sides are well formed, of one session, on distinct owners, and every log
    /// is in order.
    pub closed spec fn inv(&self) -> bool {
        &&& self.devs@.len() > 0
        &&& self.devs@.len() <= usize::MAX && self.hosts@.len() <= usize::MAX
        &&& forall|d: int| 0 <= d < self.devs@.len() ==> self.dev_ok(#[trigger] self.devs@[d])
        &&& forall|d1: int, d2: int|
            0 <= d1 < d2 < self.devs@.len() ==> (#[trigger] self.devs@[d1]).view().device != (
            #[trigger] self.devs@[d2]).view().device
        &&& forall|j: int|
            0 <= j < self.hosts@.len() ==> (#[trigger] self.hosts@[j]).wf() && self.hosts@[j].sid()
                == self.sid() && ordered(self.hosts@[j].log(), false)
        &&& forall|j: int, d: int|
            0 <= j < self.hosts@.len() && 0 <= d < self.devs@.len() ==> (
            #[trigger] self.hosts@[j]).host() != (#[trigger] self.devs@[d]).view().device
        &&& forall|j1: int, j2: int|
            0 <= j1 < j2 < self.hosts@.len() ==> (#[trigger] self.hosts@[j1]).host() != (
            #[trigger] self.hosts@[j2]).host()
        &&& self.logs_kept()
        &&& every_registered_device(self.arena.registered(), self.devs@, self.hosts@)
            && self.arena.sid() == self.sid()
    }

    /// **No owner that the session registered is left out** (`every_registered_device`), after a
    /// call that changed no handle's device and no side's owner.
    proof fn lemma_registrations_kept(&self, old_self: Self)
        requires
            every_registered_device(old_self.arena.registered(), old_self.devs@, old_self.hosts@),
            self.arena == old_self.arena,
            self.devs@.len() == old_self.devs@.len() && self.hosts@.len() == old_self.hosts@.len(),
            forall|d: int|
                0 <= d < self.devs@.len() ==> (#[trigger] self.devs@[d]).view().device
                    == old_self.devs@[d].view().device,
            forall|j: int|
                0 <= j < self.hosts@.len() ==> (#[trigger] self.hosts@[j]).host()
                    == old_self.hosts@[j].host(),
        ensures
            every_registered_device(self.arena.registered(), self.devs@, self.hosts@),
    {
        reveal(every_registered_device);
        reveal(device_id_held);
        let (a, b) = (old_self.devs@, self.devs@);
        let (g, h) = (old_self.hosts@, self.hosts@);
        assert forall|x: u64| #[trigger] self.arena.registered().contains(x) implies device_id_held(
            b,
            h,
            x,
        ) by {
            assert(device_id_held(a, g, x));
            if exists|d: int|
                0 <= d < a.len() && (#[trigger] a[d]).view().device == DeviceId(x as nat) {
                let d = choose|d: int|
                    0 <= d < a.len() && (#[trigger] a[d]).view().device == DeviceId(x as nat);
                assert(b[d].view().device == DeviceId(x as nat));
            } else {
                let j = choose|j: int|
                    0 <= j < g.len() && (#[trigger] g[j]).host() == DeviceId(x as nat);
                assert(h[j].host() == DeviceId(x as nat));
            }
        }
        assert forall|d1: int, d2: int| 0 <= d1 < d2 < b.len() implies (
        #[trigger] b[d1]).view().device != (#[trigger] b[d2]).view().device by {
            assert(a[d1].view().device != a[d2].view().device);
        }
        assert forall|j1: int, j2: int| 0 <= j1 < j2 < h.len() implies (#[trigger] h[j1]).host()
            != (#[trigger] h[j2]).host() by {
            assert(g[j1].host() != g[j2].host());
        }
        assert forall|d: int, j: int| 0 <= d < b.len() && 0 <= j < h.len() implies (
        #[trigger] b[d]).view().device != (#[trigger] h[j]).host() by {
            assert(a[d].view().device != g[j].host());
        }
    }

    /// The invariant's part about the registered owners.
    pub proof fn lemma_every_registered_device(&self)
        requires
            self.inv(),
        ensures
            every_registered_device(self.arena().registered(), self.devices(), self.hosts())
                && self.arena().sid() == self.sid(),
    {
    }

    /// What the invariant keeps of the logs: every occurrence that a `Saw` lists is logged, though
    /// in these logs no `Saw` lists one; a host's log holds only `Saw`s and `Op`s that stage
    /// nothing; and the logs keep their tokens and waits (`tokens_inv`) and their tickets on the
    /// devices. Opaque: a call that does not append reads none of it.
    #[verifier::opaque]
    pub closed spec fn logs_kept(&self) -> bool {
        &&& saw_refs_logged(self.logs())
        &&& saws_list_nothing(self.logs())
        &&& forall|j: int, n: int|
            0 <= j < self.hosts().len() && 0 <= n < self.hosts()[j].log().len() ==> ((
            #[trigger] self.hosts()[j].log()[n]) is Op
                && self.hosts()[j].log()[n]->Op_staged is None) || self.hosts()[j].log()[n] is Saw
        &&& tokens_inv(self.logs(), self.sid())
        &&& tickets_kept(self.logs(), self.dev_ids())
    }

    /// What the invariant keeps of the logs.
    pub proof fn lemma_logs_kept(&self)
        requires
            self.inv(),
        ensures
            saw_refs_logged(self.logs()),
            saws_list_nothing(self.logs()),
            forall|j: int, n: int|
                0 <= j < self.hosts().len() && 0 <= n < self.hosts()[j].log().len() ==> ((
                #[trigger] self.hosts()[j].log()[n]) is Op
                    && self.hosts()[j].log()[n]->Op_staged is None)
                    || self.hosts()[j].log()[n] is Saw,
            tokens_inv(self.logs(), self.sid()),
            tickets_kept(self.logs(), self.dev_ids()),
    {
        reveal(Sides::logs_kept);
    }

    /// The handles and the sides fit a `usize` index.
    pub proof fn lemma_owners_fit(&self)
        requires
            self.inv(),
        ensures
            self.devices().len() <= usize::MAX,
            self.hosts().len() <= usize::MAX,
    {
    }

    /// Occurrence `e` may come next on device `d`'s log: after every entry there.
    // verus-lint: allow(no-new-open-spec): one bound and one before_log; a record's loop reads it per event
    pub open spec fn next_on_device(&self, d: int, e: EventRef) -> bool {
        0 <= d < self.devices().len() && before_log(run_log(self.devices()[d].view()), e)
    }

    /// Occurrence `e` may come next on host `j`'s log: after every entry there.
    // verus-lint: allow(no-new-open-spec): one bound and one before_log; a record's loop reads it per event
    pub open spec fn next_on_host(&self, j: int, e: EventRef) -> bool {
        0 <= j < self.hosts().len() && before_log(self.hosts()[j].log(), e)
    }

    /// What the invariant says of the owners: no two handles share a device, no host is a device,
    /// and no two host sides share a host.
    pub proof fn lemma_owners_apart(&self)
        requires
            self.inv(),
        ensures
            forall|d1: int, d2: int|
                0 <= d1 < self.devices().len() && 0 <= d2 < self.devices().len() && d1 != d2 ==> (
                #[trigger] self.devices()[d1]).view().device != (
                #[trigger] self.devices()[d2]).view().device,
            forall|j: int, d: int|
                0 <= j < self.hosts().len() && 0 <= d < self.devices().len() ==> (
                #[trigger] self.hosts()[j]).host() != (#[trigger] self.devices()[d]).view().device,
            forall|j1: int, j2: int|
                0 <= j1 < self.hosts().len() && 0 <= j2 < self.hosts().len() && j1 != j2 ==> (
                #[trigger] self.hosts()[j1]).host() != (#[trigger] self.hosts()[j2]).host(),
            self.owners_apart(),
    {
        assert forall|d1: int, d2: int|
            0 <= d1 < self.devices().len() && 0 <= d2 < self.devices().len() && d1 != d2 implies (
        #[trigger] self.devices()[d1]).view().device != (
        #[trigger] self.devices()[d2]).view().device by {
            if d1 > d2 {
                assert(self.devs@[d2].view().device != self.devs@[d1].view().device);
            }
        }
        assert forall|j1: int, j2: int|
            0 <= j1 < self.hosts().len() && 0 <= j2 < self.hosts().len() && j1 != j2 implies (
        #[trigger] self.hosts()[j1]).host() != (#[trigger] self.hosts()[j2]).host() by {
            if j1 > j2 {
                assert(self.hosts@[j2].host() != self.hosts@[j1].host());
            }
        }
    }

    /// A usable device has nothing in flight: its run log is its log.
    pub proof fn lemma_usable_log(&self, d: int)
        requires
            self.inv(),
            0 <= d < self.devices().len(),
            self.devices()[d].view().usable,
        ensures
            run_log(self.devices()[d].view()) == self.devices()[d].view().log,
    {
        assert(self.dev_ok(self.devs@[d]));
        assert(self.devices()[d].view().log + self.devices()[d].view().maybe_in_flight
            =~= self.devices()[d].view().log);
    }

    /// Every handle and every host's side is well formed, and a usable handle has nothing in
    /// flight.
    pub proof fn lemma_handles_well_formed(&self)
        requires
            self.inv(),
        ensures
            forall|d: int|
                0 <= d < self.devices().len() ==> (#[trigger] self.devices()[d]).wf() && (
                self.devices()[d].view().usable ==> self.devices()[d].view().maybe_in_flight.len()
                    == 0),
            forall|j: int| 0 <= j < self.hosts().len() ==> (#[trigger] self.hosts()[j]).wf(),
    {
        assert forall|d: int| 0 <= d < self.devices().len() implies (
        #[trigger] self.devices()[d]).wf() && (self.devices()[d].view().usable
            ==> self.devices()[d].view().maybe_in_flight.len() == 0) by {
            assert(self.dev_ok(self.devs@[d]));
        }
        assert forall|j: int| 0 <= j < self.hosts().len() implies (
        #[trigger] self.hosts()[j]).wf() by {
            assert(self.hosts@[j].wf());
        }
    }

    /// While the session is live every handle is usable.
    pub proof fn lemma_live_usable(&self)
        requires
            self.inv(),
            self.live(),
        ensures
            forall|d: int|
                0 <= d < self.devices().len() ==> (#[trigger] self.devices()[d]).view().usable,
    {
        assert forall|d: int| 0 <= d < self.devices().len() implies (
        #[trigger] self.devices()[d]).view().usable by {
            assert(self.dev_ok(self.devs@[d]));
        }
    }

    /// Ends the session: nothing is logged after it.
    pub fn end(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            !final(self).live(),
            final(self).devices() == old(self).devices() && final(self).hosts() == old(
                self,
            ).hosts(),
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid(),
    {
        let ghost old_self = *self;
        self.live = false;
        proof {
            self.lemma_ended(old_self);
        }
    }

    /// The invariant asks nothing more of a session that is over.
    proof fn lemma_ended(&self, old_self: Self)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            self.devs == old_self.devs && self.hosts == old_self.hosts,
            !self.live,
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
            self.logs() == old_self.logs(),
    {
        assert(self.logs() =~= old_self.logs());
        reveal(Sides::logs_kept);
        reveal(Sides::dev_ids);
        assert(self.dev_ids() =~= old_self.dev_ids());
        assert forall|d: int| 0 <= d < self.devs@.len() implies self.dev_ok(
            #[trigger] self.devs@[d],
        ) by {
            assert(old_self.dev_ok(old_self.devs@[d]));
        }
        self.lemma_registrations_kept(old_self);
    }

    /// The devices and the hosts can be counted.
    pub proof fn lemma_counts(&self)
        ensures
            self.devices().len() <= usize::MAX && self.hosts().len() <= usize::MAX,
    {
        assert(self.devs@.len() == self.devs.len());
        assert(self.hosts@.len() == self.hosts.len());
    }

    /// Every host keeps one record of what ran per entry of its log.
    pub proof fn lemma_ran_lens(&self)
        requires
            self.inv(),
        ensures
            forall|j: int|
                0 <= j < self.hosts().len() ==> (#[trigger] self.hosts()[j]).ran().len()
                    == self.hosts()[j].log().len(),
    {
        assert forall|j: int| 0 <= j < self.hosts().len() implies (
        #[trigger] self.hosts()[j]).ran().len() == self.hosts()[j].log().len() by {
            self.hosts@[j].lemma_ran_len();
        }
    }

    /// The handle's home host is one of the hosts that its slots may lie on.
    pub proof fn lemma_home_owner(&self, d: int)
        requires
            self.inv(),
            0 <= d < self.devices().len(),
        ensures
            self.devices()[d].view().hosts.contains(self.devices()[d].view().host),
    {
        self.devs@[d].lemma_wf();
    }

    /// The sides over fresh handles of distinct devices and the fresh sides of their hosts.
    pub fn new(devs: Vec<B>, hosts: Vec<HostSide>, arena: SealedArena) -> (s: Self)
        requires
            devs@.len() > 0,
            arena.sealed_for(devs@, hosts@),
            forall|d1: int, d2: int|
                0 <= d1 < d2 < devs@.len() ==> (#[trigger] devs@[d1]).view().device != (
                #[trigger] devs@[d2]).view().device,
            forall|j: int, d: int|
                0 <= j < hosts@.len() && 0 <= d < devs@.len() ==> (#[trigger] hosts@[j]).host() != (
                #[trigger] devs@[d]).view().device,
            forall|j1: int, j2: int|
                0 <= j1 < j2 < hosts@.len() ==> (#[trigger] hosts@[j1]).host() != (
                #[trigger] hosts@[j2]).host(),
        ensures
            s.inv(),
            s.devices() == devs@,
            s.hosts() == hosts@,
            s.live(),
            s.arena() == arena && s.sid() == arena.sid() && s.uses_copy_stream()
                == arena.uses_copy_stream(),
    {
        let _ = (devs.len(), hosts.len());
        proof {
            arena.lemma_sealed_for(devs@, hosts@);
            assert(devs@[0].view().sid == arena.sid());
        }
        let s = Sides { devs, hosts, live: true, arena };
        proof {
            lemma_empty_ordered(arena.uses_copy_stream());
            lemma_empty_ordered(false);
            assert forall|d: int| 0 <= d < s.devs@.len() implies s.dev_ok(
                #[trigger] s.devs@[d],
            ) by {
                assert(run_log(s.devs@[d].view()) =~= Seq::<Submission>::empty());
            }
            assert forall|j: int| 0 <= j < s.hosts@.len() implies ordered(
                (#[trigger] s.hosts@[j]).log(),
                false,
            ) by {
                assert(s.hosts@[j].log() =~= Seq::<Submission>::empty());
            }
            assert(s.owners_apart()) by {
                assert forall|d1: int, d2: int|
                    0 <= d1 < s.devs@.len() && 0 <= d2 < s.devs@.len() && d1 != d2 implies (
                #[trigger] s.devs@[d1]).view().device != (#[trigger] s.devs@[d2]).view().device by {
                    if d1 > d2 {
                        assert(s.devs@[d2].view().device != s.devs@[d1].view().device);
                    }
                }
                assert forall|j1: int, j2: int|
                    0 <= j1 < s.hosts@.len() && 0 <= j2 < s.hosts@.len() && j1 != j2 implies (
                #[trigger] s.hosts@[j1]).host() != (#[trigger] s.hosts@[j2]).host() by {
                    if j1 > j2 {
                        assert(s.hosts@[j2].host() != s.hosts@[j1].host());
                    }
                }
            }
            s.lemma_logs_fresh();
            lemma_saw_refs_fresh(s.logs());
            lemma_saws_list_nothing_fresh(s.logs());
            lemma_tokens_inv_fresh(s.logs(), s.sid());
            lemma_tickets_kept_fresh(s.logs(), s.dev_ids());
            reveal(Sides::logs_kept);
        }
        s
    }

    /// After a call on device `d` whose run log grew by at most one `Op` at `at` on the stream: the
    /// invariant holds.
    proof fn lemma_device_step(&self, old_self: Self, d: int, at: EventRef)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            old_self.next_on_device(d, at),
            self.hosts == old_self.hosts,
            self.devs@.len() == old_self.devs@.len(),
            forall|d2: int|
                0 <= d2 < self.devs@.len() && d2 != d ==> #[trigger] self.devs@[d2]
                    == old_self.devs@[d2],
            self.devs@[d].wf(),
            same_handle(old_self.devs@[d].view(), self.devs@[d].view()),
            self.devs@[d].view().usable ==> self.devs@[d].view().maybe_in_flight.len() == 0,
            self.live ==> old_self.live && self.devs@[d].view().usable,
            ({
                let (l0, l1) = (run_log(old_self.devs@[d].view()), run_log(self.devs@[d].view()));
                l1 == l0 || (l1 == l0.push(l1.last()) && l1.last() is Op && l1.last()->Op_at == at
                    && (l1.last()->Op_stream == STEPS || (self.uses_copy_stream()
                    && l1.last()->Op_stream == COPY_QUEUE)))
            }),
            run_log(self.devs@[d].view()) != run_log(old_self.devs@[d].view()) ==> appended_ok(
                old_self.logs(),
                old_self.sid(),
                old_self.dev_ids(),
                run_log(old_self.devs@[d].view()),
                run_log(self.devs@[d].view()).last(),
                at,
            ),
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
    {
        reveal(same_handle);
        let l0 = run_log(old_self.devs@[d].view());
        let l1 = run_log(self.devs@[d].view());
        let id = old_self.devs@[d].view().device;
        assert(old_self.dev_ok(old_self.devs@[d]));
        self.lemma_logs_dev(old_self, d);
        reveal(Sides::logs_kept);
        if l1 != l0 {
            reveal(appended_ok);
            lemma_push_ordered(l0, self.uses_copy_stream(), l1.last());
            lemma_log_before(l0, at);
            lemma_tokens_inv_one_more(old_self.logs(), old_self.sid(), id, l1.last());
            assert(old_self.dev_ids().contains(id)) by {
                reveal(Sides::dev_ids);
                assert(old_self.devices()[d].view().device == id);
            }
            lemma_tickets_kept_one_more(old_self.logs(), old_self.dev_ids(), id, l1.last());
            lemma_saw_refs_one_more(old_self.logs(), id, l1.last());
            lemma_saws_list_nothing_one_more(old_self.logs(), id, l1.last());
        } else {
            assert(self.logs() =~= old_self.logs());
        }
        if d != 0 {
            assert(self.devs@[0] == old_self.devs@[0]);
        }
        assert(self.sid() == old_self.sid());
        assert forall|d2: int| 0 <= d2 < self.devs@.len() implies self.dev_ok(
            #[trigger] self.devs@[d2],
        ) by {
            if d2 != d {
                assert(old_self.dev_ok(old_self.devs@[d2]));
            }
        }
        assert forall|d1: int, d2: int| 0 <= d1 < d2 < self.devs@.len() implies (
        #[trigger] self.devs@[d1]).view().device != (#[trigger] self.devs@[d2]).view().device by {
            assert(old_self.devs@[d1].view().device != old_self.devs@[d2].view().device);
        }
        assert forall|j: int, d2: int|
            0 <= j < self.hosts@.len() && 0 <= d2 < self.devs@.len() implies (
        #[trigger] self.hosts@[j]).host() != (#[trigger] self.devs@[d2]).view().device by {
            assert(old_self.hosts@[j].host() != old_self.devs@[d2].view().device);
        }
        self.lemma_registrations_kept(old_self);
    }

    /// A launch whose arguments device `d` could not pack: nothing was handed over and the handle
    /// still works, but the session is over.
    proof fn lemma_not_packed(&self, old_self: Self, d: int, at: EventRef)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            0 <= d < old_self.devs@.len(),
            self.hosts == old_self.hosts,
            self.devs@ == old_self.devs@.update(d, self.devs@[d]),
            self.devs@[d].wf(),
            kept(old_self.devs@[d].view(), self.devs@[d].view(), true),
            !self.live,
        ensures
            self.inv() && self.sid() == old_self.sid(),
            same(old_self.devs@[d].view(), self.devs@[d].view()),
            dev_call(old_self.devs@[d].view(), self.devs@[d].view(), at, false),
            run_log(self.devs@[d].view()) == run_log(old_self.devs@[d].view()),
            self.devs@[d].view().usable == old_self.devs@[d].view().usable,
    {
        reveal(kept);
        reveal(dev_call);
        self.lemma_kept_step(old_self, d, true);
    }

    /// Device `d`'s launches of occurrence `at`, packed from the sealed plan's launches and the
    /// record's frame, holding the evidence `held`. A ticket only when `record`. A refusal before
    /// anything was queued changes nothing; any other fault leaves the entry it tried in flight.
    pub fn launch<'t>(
        &mut self,
        d: usize,
        at: Ghost<EventRef>,
        x: &PackIn,
        record: bool,
        w: Waits<'t, B>,
    ) -> (r: Result<Option<B::Ticket>, Fault>)
        requires
            old(self).inv(),
            old(self).next_on_device(d as int, at@),
            old(self).live(),
            w.sid@ == old(self).sid() && waits_in(w.device@, w.host@, old(self).sid()),
            tokens_before_event(ticket_sets(w.device@), at@) && tokens_before_event(
                done_sets(w.host@),
                at@,
            ),
            known_named(
                old(self).logs(),
                old(self).sid(),
                known_of(ticket_sets(w.device@), done_sets(w.host@)),
            ),
            tickets_in(known_of(ticket_sets(w.device@), done_sets(w.host@)), old(self).dev_ids()),
        ensures
            final(self).inv(),
            run_log(final(self).devices()[d as int].view()) != run_log(
                old(self).devices()[d as int].view(),
            ) ==> run_log(final(self).devices()[d as int].view()).last()->Op_stream == STEPS,
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid()
                && final(self).hosts() == old(self).hosts(),
            final(self).devices().len() == old(self).devices().len(),
            forall|d2: int|
                0 <= d2 < old(self).devices().len() && d2 != d
                    ==> #[trigger] final(self).devices()[d2] == old(self).devices()[d2],
            same(old(self).devices()[d as int].view(), final(self).devices()[d as int].view()),
            dev_call(
                old(self).devices()[d as int].view(),
                final(self).devices()[d as int].view(),
                at@,
                r is Ok,
            ),
            final(self).live() == (r is Ok),
            r is Ok ==> final(self).devices()[d as int].view().log.last()->Op_waits == waits_of(
                old(self).sid(),
                ticket_sets(w.device@),
                done_sets(w.host@),
            ),
            run_log(final(self).devices()[d as int].view()) != run_log(
                old(self).devices()[d as int].view(),
            ) ==> run_log(final(self).devices()[d as int].view()).last()->Op_waits == waits_of(
                old(self).sid(),
                ticket_sets(w.device@),
                done_sets(w.host@),
            ) && run_log(final(self).devices()[d as int].view()).last()->Op_known == known_of(
                ticket_sets(w.device@),
                done_sets(w.host@),
            ),
            r matches Ok(t) ==> (t is Some <==> record),
            r matches Ok(Some(t)) ==> tokens(&t) == entry_tokens(
                old(self).sid(),
                old(self).devices()[d as int].view().device,
                final(self).devices()[d as int].view().log.last(),
            ) && B::ticket_on(&t) == (
                old(self).sid(),
                old(self).devices()[d as int].view().device,
                old(self).devices()[d as int].view().number,
            ),
            r is Ok ==> forall|m: Mem| #[trigger]
                packs(
                    pack_denotation(*x).0,
                    old(self).devices()[d as int].view().device,
                    pack_denotation(*x).1,
                    m,
                    final(self).devices()[d as int].view().log.last()->Op_sent,
                ),
            r matches Err(f) ==> (f.kind is NotEnqueued
                ==> final(self).devices()[d as int].view().usable && run_log(
                final(self).devices()[d as int].view(),
            ) == run_log(old(self).devices()[d as int].view())),
            run_log(final(self).devices()[d as int].view()) != run_log(
                old(self).devices()[d as int].view(),
            ) ==> run_log(final(self).devices()[d as int].view()).last()->Op_staged is None
                && forall|m: Mem| #[trigger]
                packs(
                    pack_denotation(*x).0,
                    old(self).devices()[d as int].view().device,
                    pack_denotation(*x).1,
                    m,
                    run_log(final(self).devices()[d as int].view()).last()->Op_sent,
                ),
    {
        hide(Sides::inv);
        let ghost old_self = *self;
        proof {
            old_self.lemma_inv_dev(d as int);
        }
        let dev = &mut self.devs[d];
        let p = match dev.pack(x) {
            Ok(p) => p,
            Err(f) => {
                self.live = false;
                proof {
                    assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
                    self.lemma_not_packed(old_self, d as int, at@);
                }
                return Err(f);
            },
        };
        let ghost packed = dev.view();
        proof {
            launched::lemma_kept_names(old_self.devs@[d as int].view(), packed);
        }
        let r = dev.launch(STEPS, at, &p, &w, record);
        if r.is_err() {
            self.live = false;
        }
        proof {
            assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
            self.lemma_submitted(
                old_self,
                d as int,
                packed,
                (at@, B::packed(&p), None, STEPS),
                (ticket_sets(w.device@), done_sets(w.host@)),
                (record, ticket_result(r)),
            );
        }
        r
    }

    /// An upload of the slot's bytes into `dst` on device `d` at occurrence `at`, holding `held`.
    /// It always gives a ticket, which holds the slot until its work is done; the slot comes back
    /// only on a refusal before anything was queued.
    pub fn upload<'t>(
        &mut self,
        on: u32,
        d: usize,
        at: Ghost<EventRef>,
        slot: B::Slot,
        dst: &DevRange,
        w: Waits<'t, B>,
    ) -> (r: Result<B::Ticket, (Fault, Option<B::Slot>)>)
        requires
            on == STEPS || (old(self).uses_copy_stream() && on == COPY_QUEUE),
            old(self).inv(),
            old(self).next_on_device(d as int, at@),
            old(self).live(),
            w.sid@ == old(self).sid() && waits_in(w.device@, w.host@, old(self).sid()),
            tokens_before_event(ticket_sets(w.device@), at@) && tokens_before_event(
                done_sets(w.host@),
                at@,
            ),
            known_named(
                old(self).logs(),
                old(self).sid(),
                known_of(ticket_sets(w.device@), done_sets(w.host@)),
            ),
            tickets_in(known_of(ticket_sets(w.device@), done_sets(w.host@)), old(self).dev_ids()),
            B::slot(&slot).device == old(self).devices()[d as int].view().device,
            B::slot(&slot).range.len() == dst.len(),
            old(self).devices()[d as int].view().hosts.contains(B::slot(&slot).range.device()),
            dst.device() == old(self).devices()[d as int].view().device,
        ensures
            final(self).inv(),
            run_log(final(self).devices()[d as int].view()) != run_log(
                old(self).devices()[d as int].view(),
            ) ==> run_log(final(self).devices()[d as int].view()).last()->Op_stream == on,
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid()
                && final(self).hosts() == old(self).hosts(),
            final(self).devices().len() == old(self).devices().len(),
            forall|d2: int|
                0 <= d2 < old(self).devices().len() && d2 != d
                    ==> #[trigger] final(self).devices()[d2] == old(self).devices()[d2],
            same(old(self).devices()[d as int].view(), final(self).devices()[d as int].view()),
            dev_call(
                old(self).devices()[d as int].view(),
                final(self).devices()[d as int].view(),
                at@,
                r is Ok,
            ),
            final(self).live() == (r is Ok),
            r is Ok ==> final(self).devices()[d as int].view().log.last()->Op_waits == waits_of(
                old(self).sid(),
                ticket_sets(w.device@),
                done_sets(w.host@),
            ),
            run_log(final(self).devices()[d as int].view()) != run_log(
                old(self).devices()[d as int].view(),
            ) ==> run_log(final(self).devices()[d as int].view()).last()->Op_waits == waits_of(
                old(self).sid(),
                ticket_sets(w.device@),
                done_sets(w.host@),
            ) && run_log(final(self).devices()[d as int].view()).last()->Op_known == known_of(
                ticket_sets(w.device@),
                done_sets(w.host@),
            ),
            r matches Ok(t) ==> tokens(&t) == entry_tokens(
                old(self).sid(),
                old(self).devices()[d as int].view().device,
                final(self).devices()[d as int].view().log.last(),
            ) && B::ticket_on(&t) == (
                old(self).sid(),
                old(self).devices()[d as int].view().device,
                old(self).devices()[d as int].view().number,
            ),
            r is Ok ==> final(self).devices()[d as int].view().log.last()->Op_staged == Some(
                staged_mem(*dst, B::slot(&slot).bytes),
            ),
            r matches Ok(t) ==> B::ticket_slot(&t) matches Some(v) && behind_copy(
                B::slot(&slot),
                v,
            ),
            r matches Err(f) ==> (f.1 matches Some(s) ==> B::slot(&s) == B::slot(&slot)),
            r matches Err(f) ==> (f.0.kind is NotEnqueued
                ==> final(self).devices()[d as int].view().usable && run_log(
                final(self).devices()[d as int].view(),
            ) == run_log(old(self).devices()[d as int].view())),
            run_log(final(self).devices()[d as int].view()) != run_log(
                old(self).devices()[d as int].view(),
            ) ==> run_log(final(self).devices()[d as int].view()).last()->Op_sent == seq![
                copy_sent(B::copy_code(), seq![(B::slot(&slot).range, *dst)]),
            ] && run_log(final(self).devices()[d as int].view()).last()->Op_staged == Some(
                staged_mem(*dst, B::slot(&slot).bytes),
            ),
    {
        hide(Sides::inv);
        let ghost old_self = *self;
        proof {
            old_self.lemma_inv_dev(d as int);
        }
        let dev = &mut self.devs[d];
        let r = dev.upload(on, at, slot, dst, &w);
        if r.is_err() {
            self.live = false;
        }
        proof {
            assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
            self.lemma_submitted(
                old_self,
                d as int,
                old_self.devs@[d as int].view(),
                (
                    at@,
                    seq![copy_sent(B::copy_code(), seq![(B::slot(&slot).range, *dst)])],
                    Some(staged_mem(*dst, B::slot(&slot).bytes)),
                    on,
                ),
                (ticket_sets(w.device@), done_sets(w.host@)),
                (true, copy_result(r)),
            );
        }
        r
    }

    /// A readback of `src` on device `d` into the slot at occurrence `at`, holding `held`. The
    /// ticket holds the slot, which comes back from `release` named by `at`.
    pub fn submit_readback<'t>(
        &mut self,
        on: u32,
        d: usize,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: B::Slot,
        w: Waits<'t, B>,
    ) -> (r: Result<B::Ticket, (Fault, Option<B::Slot>)>)
        requires
            on == STEPS || (old(self).uses_copy_stream() && on == COPY_QUEUE),
            old(self).inv(),
            old(self).next_on_device(d as int, at@),
            old(self).live(),
            w.sid@ == old(self).sid() && waits_in(w.device@, w.host@, old(self).sid()),
            tokens_before_event(ticket_sets(w.device@), at@) && tokens_before_event(
                done_sets(w.host@),
                at@,
            ),
            known_named(
                old(self).logs(),
                old(self).sid(),
                known_of(ticket_sets(w.device@), done_sets(w.host@)),
            ),
            tickets_in(known_of(ticket_sets(w.device@), done_sets(w.host@)), old(self).dev_ids()),
            B::slot(&slot).device == old(self).devices()[d as int].view().device,
            B::slot(&slot).range.len() == src.len() && !B::slot(&slot).one_copy,
            old(self).devices()[d as int].view().hosts.contains(B::slot(&slot).range.device()),
            src.device() == old(self).devices()[d as int].view().device,
        ensures
            final(self).inv(),
            run_log(final(self).devices()[d as int].view()) != run_log(
                old(self).devices()[d as int].view(),
            ) ==> run_log(final(self).devices()[d as int].view()).last()->Op_stream == on,
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid()
                && final(self).hosts() == old(self).hosts(),
            final(self).devices().len() == old(self).devices().len(),
            forall|d2: int|
                0 <= d2 < old(self).devices().len() && d2 != d
                    ==> #[trigger] final(self).devices()[d2] == old(self).devices()[d2],
            same(old(self).devices()[d as int].view(), final(self).devices()[d as int].view()),
            dev_call(
                old(self).devices()[d as int].view(),
                final(self).devices()[d as int].view(),
                at@,
                r is Ok,
            ),
            final(self).live() == (r is Ok),
            r is Ok ==> final(self).devices()[d as int].view().log.last()->Op_waits == waits_of(
                old(self).sid(),
                ticket_sets(w.device@),
                done_sets(w.host@),
            ),
            run_log(final(self).devices()[d as int].view()) != run_log(
                old(self).devices()[d as int].view(),
            ) ==> run_log(final(self).devices()[d as int].view()).last()->Op_waits == waits_of(
                old(self).sid(),
                ticket_sets(w.device@),
                done_sets(w.host@),
            ) && run_log(final(self).devices()[d as int].view()).last()->Op_known == known_of(
                ticket_sets(w.device@),
                done_sets(w.host@),
            ),
            r matches Ok(t) ==> tokens(&t) == entry_tokens(
                old(self).sid(),
                old(self).devices()[d as int].view().device,
                final(self).devices()[d as int].view().log.last(),
            ) && B::ticket_on(&t) == (
                old(self).sid(),
                old(self).devices()[d as int].view().device,
                old(self).devices()[d as int].view().number,
            ),
            r matches Ok(t) ==> B::ticket_slot(&t) matches Some(v) && v.holds == Some(at@)
                && v.device == B::slot(&slot).device && v.range == B::slot(&slot).range && v.on
                == B::slot(&slot).on && !v.one_copy,
            r matches Err(f) ==> (f.1 matches Some(s) ==> B::slot(&s) == B::slot(&slot)),
            r matches Err(f) ==> (f.0.kind is NotEnqueued
                ==> final(self).devices()[d as int].view().usable && run_log(
                final(self).devices()[d as int].view(),
            ) == run_log(old(self).devices()[d as int].view())),
            run_log(final(self).devices()[d as int].view()) != run_log(
                old(self).devices()[d as int].view(),
            ) ==> run_log(final(self).devices()[d as int].view()).last()->Op_sent == seq![
                copy_sent(B::copy_code(), seq![(*src, B::slot(&slot).range)]),
            ] && run_log(final(self).devices()[d as int].view()).last()->Op_staged is None,
    {
        hide(Sides::inv);
        let ghost old_self = *self;
        proof {
            old_self.lemma_inv_dev(d as int);
        }
        let dev = &mut self.devs[d];
        let r = dev.read_into(on, at, src, slot, &w);
        if r.is_err() {
            self.live = false;
        }
        proof {
            assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
            self.lemma_submitted(
                old_self,
                d as int,
                old_self.devs@[d as int].view(),
                (
                    at@,
                    seq![copy_sent(B::copy_code(), seq![(*src, B::slot(&slot).range)])],
                    None,
                    on,
                ),
                (ticket_sets(w.device@), done_sets(w.host@)),
                (true, copy_result(r)),
            );
        }
        r
    }

    /// After a call on host `owner` that pushed one `Op` at `at`: the invariant holds.
    proof fn lemma_host_step(&self, old_self: Self, owner: int, at: EventRef)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            old_self.next_on_host(owner, at),
            self.devs == old_self.devs,
            self.live ==> old_self.live,
            self.hosts@.len() == old_self.hosts@.len(),
            forall|j: int|
                0 <= j < self.hosts@.len() && j != owner ==> #[trigger] self.hosts@[j]
                    == old_self.hosts@[j],
            self.hosts@[owner].wf() && self.hosts@[owner].sid() == old_self.hosts@[owner].sid()
                && self.hosts@[owner].host() == old_self.hosts@[owner].host(),
            self.hosts@[owner].log() == old_self.hosts@[owner].log().push(
                self.hosts@[owner].log().last(),
            ),
            self.hosts@[owner].log().last() is Op && self.hosts@[owner].log().last()->Op_at == at
                && self.hosts@[owner].log().last()->Op_stream == 0,
            self.hosts@[owner].log().last()->Op_staged is None,
            appended_ok(
                old_self.logs(),
                old_self.sid(),
                ISet::empty(),
                old_self.hosts@[owner].log(),
                self.hosts@[owner].log().last(),
                at,
            ),
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
    {
        lemma_push_ordered(old_self.hosts@[owner].log(), false, self.hosts@[owner].log().last());
        self.lemma_logs_host(old_self, owner);
        reveal(Sides::logs_kept);
        reveal(appended_ok);
        lemma_log_before(old_self.hosts@[owner].log(), at);
        lemma_tokens_inv_one_more(
            old_self.logs(),
            old_self.sid(),
            old_self.hosts@[owner].host(),
            self.hosts@[owner].log().last(),
        );
        lemma_tickets_in_none(entry_known(self.hosts@[owner].log().last()), old_self.dev_ids());
        lemma_tickets_kept_one_more(
            old_self.logs(),
            old_self.dev_ids(),
            old_self.hosts@[owner].host(),
            self.hosts@[owner].log().last(),
        );
        lemma_saw_refs_one_more(
            old_self.logs(),
            old_self.hosts@[owner].host(),
            self.hosts@[owner].log().last(),
        );
        lemma_saws_list_nothing_one_more(
            old_self.logs(),
            old_self.hosts@[owner].host(),
            self.hosts@[owner].log().last(),
        );
        assert forall|j: int, n: int|
            0 <= j < self.hosts().len() && 0 <= n < self.hosts()[j].log().len() implies ((
        #[trigger] self.hosts()[j].log()[n]) is Op && self.hosts()[j].log()[n]->Op_staged is None)
            || self.hosts()[j].log()[n] is Saw by {
            if j != owner {
                assert(self.hosts@[j] == old_self.hosts@[j]);
            } else if n < old_self.hosts@[owner].log().len() {
                assert(self.hosts@[owner].log()[n] == old_self.hosts@[owner].log()[n]);
            }
        }
        reveal(Sides::dev_ids);
        assert(self.dev_ids() =~= old_self.dev_ids());
        assert forall|d: int| 0 <= d < self.devs@.len() implies self.dev_ok(
            #[trigger] self.devs@[d],
        ) by {
            assert(old_self.dev_ok(old_self.devs@[d]));
        }
        assert forall|j: int, d: int|
            0 <= j < self.hosts@.len() && 0 <= d < self.devs@.len() implies (
        #[trigger] self.hosts@[j]).host() != (#[trigger] self.devs@[d]).view().device by {
            assert(old_self.hosts@[j].host() != old_self.devs@[d].view().device);
        }
        assert forall|j1: int, j2: int| 0 <= j1 < j2 < self.hosts@.len() implies (
        #[trigger] self.hosts@[j1]).host() != (#[trigger] self.hosts@[j2]).host() by {
            assert(old_self.hosts@[j1].host() != old_self.hosts@[j2].host());
        }
        self.lemma_registrations_kept(old_self);
    }

    /// Host unit `unit.1` of host kernel `unit.0` on host `at_row.1`, the home host of device
    /// `at_row.0`, as occurrence `call.0` under the record's arguments `call.1` (the entry records
    /// the call `sent` gives): it copies `from.0` (named by the ghost host range `from.1`) into
    /// slot `dst`, holding `held`. Returns the unit's `Done`, which the upload after it holds, and
    /// the slot.
    pub fn host_unit<K: HostKernel<B>>(
        &mut self,
        at_owner: (usize, usize),
        unit: (&K, &K::Unit),
        call: (Ghost<EventRef>, Ghost<Args>),
        from: LiveHostSlice<'_>,
        dst: B::Slot,
        held: Tracked<Seq<&Done>>,
    ) -> (r: (Tracked<Done>, B::Slot))
        requires
            old(self).inv(),
            old(self).live(),
            at_owner.0 < old(self).devices().len(),
            old(self).next_on_host(at_owner.1 as int, call.0@),
            old(self).hosts()[at_owner.1 as int].host() == old(
                self,
            ).devices()[at_owner.0 as int].view().host,
            dones_of_session(held@, old(self).sid()),
            tokens_before_event(done_sets(held@), call.0@),
            known_named(old(self).logs(), old(self).sid(), held_known(Seq::empty(), held@)),
            from.sid() == old(self).sid(),
            from.range().device() == old(self).devices()[at_owner.0 as int].view().host,
            B::slot(&dst).bytes.len() == B::slot(&dst).range.len(),
            B::slot(&dst).range.device() == old(self).hosts()[at_owner.1 as int].host(),
            B::slot(&dst).on == (
                old(self).sid(),
                old(self).devices()[at_owner.0 as int].view().device,
                old(self).devices()[at_owner.0 as int].view().number,
            ),
            unit.0.binds(*unit.1, call.1@, from.range(), B::slot(&dst).range),
        ensures
            final(self).inv(),
            final(self).live(),
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid(),
            final(self).devices() == old(self).devices(),
            final(self).hosts().len() == old(self).hosts().len(),
            r.0@.sid() == old(self).sid(),
            r.0@.tokens() == entry_dones(
                old(self).sid(),
                old(self).hosts()[at_owner.1 as int].host(),
                final(self).hosts()[at_owner.1 as int].log().last(),
            ),
            final(self).hosts()[at_owner.1 as int].log() == old(
                self,
            ).hosts()[at_owner.1 as int].log().push(
                final(self).hosts()[at_owner.1 as int].log().last(),
            ),
            final(self).hosts()[at_owner.1 as int].log().last() is Op
                && final(self).hosts()[at_owner.1 as int].log().last()->Op_at == call.0@,
            final(self).hosts()[at_owner.1 as int].log().last()->Op_sent == unit.0.sent(
                *unit.1,
                from.range(),
                B::slot(&dst).range,
            ),
            final(self).hosts()[at_owner.1 as int].log().last()->Op_stream == STEPS,
            final(self).hosts()[at_owner.1 as int].log().last()->Op_waits == held_waits(
                Seq::empty(),
                held@,
            ),
            final(self).hosts()[at_owner.1 as int].log().last()->Op_known == held_known(
                Seq::empty(),
                held@,
            ),
            forall|j: int|
                0 <= j < old(self).hosts().len() && j != at_owner.1
                    ==> #[trigger] final(self).hosts()[j] == old(self).hosts()[j],
            final(self).hosts()[at_owner.1 as int].host() == old(
                self,
            ).hosts()[at_owner.1 as int].host(),
            unit.0.runs(*unit.1, from@, from.range(), B::slot(&r.1)),
            B::slot(&r.1).device == B::slot(&dst).device && B::slot(&r.1).range == B::slot(
                &dst,
            ).range && B::slot(&r.1).holds is None,
            B::slot(&r.1).bytes.len() == B::slot(&dst).bytes.len() && B::slot(&r.1).on == B::slot(
                &dst,
            ).on,
            final(self).hosts()[at_owner.1 as int].ran() == old(
                self,
            ).hosts()[at_owner.1 as int].ran().push(
                HostWorkEntry::Unit {
                    src: from.range()@,
                    from: from@,
                    dst: B::slot(&dst).range@,
                    after: B::slot(&r.1).bytes,
                },
            ),
    {
        let (d, owner) = at_owner;
        let at = call.0;
        let ghost old_self = *self;
        let side = &mut self.hosts[owner];
        let c = HostCall { at, from, args: call.1, dones: held };
        let ghost log0 = side.log();
        let r = side.run_host_unit(&self.devs[d], unit.0, unit.1, c, dst);
        proof {
            let s = self.hosts@[owner as int].log().last();
            assert(self.hosts@[owner as int].log() == log0.push(s));
            assert forall|j: int|
                0 <= j < self.hosts@.len() && j != owner implies #[trigger] self.hosts@[j]
                == old_self.hosts@[j] by {}
            let hs = done_sets(held@);
            assert forall|i: int| 0 <= i < held@.len() implies (#[trigger] held@[i]).tokens()
                == hs[i] && held@[i].sid() == old_self.sid() by {}
            lemma_held(
                Seq::<&Submitted>::empty(),
                held@,
                old_self.sid(),
                Seq::<ISet<Know>>::empty(),
                hs,
            );
            lemma_known_before_empty(at@);
            lemma_held_no_ticket(held@);
            lemma_appended_of(
                old_self.logs(),
                old_self.sid(),
                ISet::empty(),
                log0,
                s,
                at@,
                (Seq::<ISet<Know>>::empty(), hs),
            );
            self.lemma_host_step(old_self, owner as int, at@);
            lemma_done_sid(r.0@, old_self.sid(), old_self.hosts@[owner as int].host(), s);
        }
        r
    }

    /// After device `d`'s handle logged one `Saw` that lists nothing and holds `Done`s of earlier
    /// entries of its own log (the device's own calls it saw finish): the invariant holds.
    proof fn lemma_saw_step(&self, old_self: Self, d: int, new: Submission)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            0 <= d < old_self.devs@.len(),
            self.hosts == old_self.hosts,
            self.devs@ == old_self.devs@.update(d, self.devs@[d]),
            self.devs@[d].wf(),
            same_handle(old_self.devs@[d].view(), self.devs@[d].view()),
            self.devs@[d].view().usable ==> self.devs@[d].view().maybe_in_flight.len() == 0,
            self.live ==> old_self.live && self.devs@[d].view().usable,
            run_log(self.devs@[d].view()) == run_log(old_self.devs@[d].view()).push(new),
            new is Saw,
            entry_saw(new) == ISet::<EventRef>::empty(),
            num_after(run_log(old_self.devs@[d].view()), entry_known(new), entry_num(new)),
            known_named(old_self.logs(), old_self.sid(), entry_known(new)),
            forall|t: Know| #[trigger]
                entry_known(new).contains(t) ==> t is Done && t->Done_3
                    == old_self.devs@[d].view().device,
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
    {
        reveal(same_handle);
        let l0 = run_log(old_self.devs@[d].view());
        let id = old_self.devs@[d].view().device;
        assert(old_self.dev_ok(old_self.devs@[d]));
        assert forall|d2: int|
            0 <= d2 < self.devs@.len() && d2 != d implies #[trigger] self.devs@[d2]
            == old_self.devs@[d2] by {}
        self.lemma_logs_dev(old_self, d);
        reveal(Sides::logs_kept);
        lemma_push_saw_ordered(l0, self.uses_copy_stream(), new);
        lemma_tokens_inv_saw(old_self.logs(), old_self.sid(), id, new);
        assert(tickets_in(entry_known(new), old_self.dev_ids())) by {
            reveal(tickets_in);
        }
        assert(old_self.dev_ids().contains(id)) by {
            reveal(Sides::dev_ids);
            assert(old_self.devices()[d].view().device == id);
        }
        lemma_tickets_kept_one_more(old_self.logs(), old_self.dev_ids(), id, new);
        lemma_saw_refs_one_more(old_self.logs(), id, new);
        lemma_saws_list_nothing_one_more(old_self.logs(), id, new);
        if d != 0 {
            assert(self.devs@[0] == old_self.devs@[0]);
        }
        assert(self.sid() == old_self.sid());
        assert forall|d2: int| 0 <= d2 < self.devs@.len() implies self.dev_ok(
            #[trigger] self.devs@[d2],
        ) by {
            if d2 != d {
                assert(old_self.dev_ok(old_self.devs@[d2]));
            }
        }
        assert forall|d1: int, d2: int| 0 <= d1 < d2 < self.devs@.len() implies (
        #[trigger] self.devs@[d1]).view().device != (#[trigger] self.devs@[d2]).view().device by {
            assert(old_self.devs@[d1].view().device != old_self.devs@[d2].view().device);
        }
        assert forall|j: int, d2: int|
            0 <= j < self.hosts@.len() && 0 <= d2 < self.devs@.len() implies (
        #[trigger] self.hosts@[j]).host() != (#[trigger] self.devs@[d2]).view().device by {
            assert(old_self.hosts@[j].host() != old_self.devs@[d2].view().device);
        }
        self.lemma_registrations_kept(old_self);
    }

    /// Device `d` saw its own earlier calls finish: one `Saw` on its log that lists no occurrence
    /// and holds the evidence `done` (each a `Done` of this device, of this session, named by the
    /// logs). Nothing is handed to the device; the entry records only what was known, for the
    /// session's last-finished record.
    pub fn saw(&mut self, d: usize, done: Tracked<Seq<&B::Completed>>)
        requires
            old(self).inv(),
            d < old(self).devices().len(),
            old(self).live(),
            forall|i: int|
                0 <= i < done@.len() ==> (#[trigger] done@[i]).done().sid() == old(self).sid()
                    && done@[i].done().dev() == old(self).devices()[d as int].view().device,
            known_named(
                old(self).logs(),
                old(self).sid(),
                known_of(Seq::empty(), done_sets(done@)),
            ),
        ensures
            final(self).inv(),
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid()
                && final(self).hosts() == old(self).hosts(),
            final(self).devices().len() == old(self).devices().len(),
            forall|d2: int|
                0 <= d2 < old(self).devices().len() && d2 != d
                    ==> #[trigger] final(self).devices()[d2] == old(self).devices()[d2],
            same_handle(
                old(self).devices()[d as int].view(),
                final(self).devices()[d as int].view(),
            ),
            final(self).live(),
            saw_pushed(
                run_log(old(self).devices()[d as int].view()),
                run_log(final(self).devices()[d as int].view()),
                done_sets(done@),
            ),
    {
        hide(Sides::inv);
        let ghost old_self = *self;
        proof {
            self.lemma_inv_dev(d as int);
            assert(coral_runtime_plugin::plugin::held::evidence_of(done@, self.sid())) by {
                reveal(coral_runtime_plugin::plugin::held::evidence_of);
            }
        }
        let dev = &mut self.devs[d];
        dev.saw(done);
        proof {
            assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
            let ds = done_sets(done@);
            assert(Seq::new(done@.len(), |i: int| dones(done@[i])) =~= ds);
            assert forall|i: int, t: Know|
                0 <= i < ds.len() && #[trigger] ds[i].contains(t) implies t is Done && t->Done_3
                == old_self.devs@[d as int].view().device by {
                reveal(coral_runtime_submission::tokens::Done::tokens);
                assert(ds[i] == done@[i].done().tokens());
            }
            self.lemma_saw_logged(old_self, d as int, ds);
        }
    }

    /// The step of `saw`: the handle's log grew by the `Saw` `saw_pushed` names, so the invariant
    /// holds.
    proof fn lemma_saw_logged(&self, old_self: Self, d: int, ds: Seq<ISet<Know>>)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            0 <= d < old_self.devs@.len(),
            self.hosts == old_self.hosts,
            self.devs@ == old_self.devs@.update(d, self.devs@[d]),
            self.devs@[d].wf(),
            same(old_self.devs@[d].view(), self.devs@[d].view()),
            self.devs@[d].view().usable,
            self.live ==> old_self.live,
            self.devs@[d].view().maybe_in_flight == old_self.devs@[d].view().maybe_in_flight,
            old_self.devs@[d].view().usable,
            saw_pushed(old_self.devs@[d].view().log, self.devs@[d].view().log, ds),
            known_named(old_self.logs(), old_self.sid(), known_of(Seq::empty(), ds)),
            forall|i: int, t: Know|
                0 <= i < ds.len() && #[trigger] ds[i].contains(t) ==> t is Done && t->Done_3
                    == old_self.devs@[d].view().device,
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
    {
        reveal(saw_pushed);
        old_self.lemma_inv_dev(d);
        let v0 = old_self.devs@[d].view();
        let v1 = self.devs@[d].view();
        let k = known_of(Seq::empty(), ds);
        assert(run_log(v0) =~= v0.log);
        assert(run_log(v1) =~= v1.log);
        let n = choose|n: nat| #[trigger]
            num_after(v0.log, k, n) && v1.log == v0.log.push(
                Submission::Saw { refs: ISet::empty(), num: n, known: k },
            );
        let new = Submission::Saw { refs: ISet::empty(), num: n, known: k };
        assert forall|t: Know| #[trigger] entry_known(new).contains(t) implies t is Done
            && t->Done_3 == v0.device by {
            reveal(known_of);
            let i = choose|i: int| 0 <= i < ds.len() && #[trigger] ds[i].contains(t);
        }
        self.lemma_saw_step(old_self, d, new);
    }

    /// After host `owner`'s side logged one `Saw` that lists nothing and holds `Done`s of earlier
    /// entries of that owner's log: the invariant holds.
    proof fn lemma_host_saw_step(&self, old_self: Self, owner: int, new: Submission)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            0 <= owner < old_self.hosts@.len(),
            self.devs == old_self.devs,
            self.live ==> old_self.live,
            self.hosts@.len() == old_self.hosts@.len(),
            forall|j: int|
                0 <= j < self.hosts@.len() && j != owner ==> #[trigger] self.hosts@[j]
                    == old_self.hosts@[j],
            self.hosts@[owner].wf() && self.hosts@[owner].sid() == old_self.hosts@[owner].sid()
                && self.hosts@[owner].host() == old_self.hosts@[owner].host(),
            self.hosts@[owner].log() == old_self.hosts@[owner].log().push(new),
            new is Saw,
            entry_saw(new) == ISet::<EventRef>::empty(),
            num_after(old_self.hosts@[owner].log(), entry_known(new), entry_num(new)),
            known_named(old_self.logs(), old_self.sid(), entry_known(new)),
            forall|t: Know| #[trigger]
                entry_known(new).contains(t) ==> t is Done && t->Done_3
                    == old_self.hosts@[owner].host(),
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
    {
        let h = old_self.hosts@[owner].host();
        lemma_push_saw_ordered(old_self.hosts@[owner].log(), false, new);
        self.lemma_logs_host(old_self, owner);
        reveal(Sides::logs_kept);
        lemma_tokens_inv_saw(old_self.logs(), old_self.sid(), h, new);
        assert(tickets_in(entry_known(new), ISet::empty())) by {
            reveal(tickets_in);
        }
        lemma_tickets_in_none(entry_known(new), old_self.dev_ids());
        lemma_tickets_kept_one_more(old_self.logs(), old_self.dev_ids(), h, new);
        lemma_saw_refs_one_more(old_self.logs(), h, new);
        lemma_saws_list_nothing_one_more(old_self.logs(), h, new);
        assert forall|j: int, n: int|
            0 <= j < self.hosts().len() && 0 <= n < self.hosts()[j].log().len() implies ((
        #[trigger] self.hosts()[j].log()[n]) is Op && self.hosts()[j].log()[n]->Op_staged is None)
            || self.hosts()[j].log()[n] is Saw by {
            if j != owner {
                assert(self.hosts@[j] == old_self.hosts@[j]);
            } else if n < old_self.hosts@[owner].log().len() {
                assert(self.hosts@[owner].log()[n] == old_self.hosts@[owner].log()[n]);
            }
        }
        reveal(Sides::dev_ids);
        assert(self.dev_ids() =~= old_self.dev_ids());
        assert forall|d: int| 0 <= d < self.devs@.len() implies self.dev_ok(
            #[trigger] self.devs@[d],
        ) by {
            assert(old_self.dev_ok(old_self.devs@[d]));
        }
        assert forall|j: int, d: int|
            0 <= j < self.hosts@.len() && 0 <= d < self.devs@.len() implies (
        #[trigger] self.hosts@[j]).host() != (#[trigger] self.devs@[d]).view().device by {
            assert(old_self.hosts@[j].host() != old_self.devs@[d].view().device);
        }
        assert forall|j1: int, j2: int| 0 <= j1 < j2 < self.hosts@.len() implies (
        #[trigger] self.hosts@[j1]).host() != (#[trigger] self.hosts@[j2]).host() by {
            assert(old_self.hosts@[j1].host() != old_self.hosts@[j2].host());
        }
        assert forall|j: int| 0 <= j < self.hosts@.len() implies (#[trigger] self.hosts@[j]).wf()
            && self.hosts@[j].sid() == self.sid() && ordered(self.hosts@[j].log(), false) by {
            if j != owner {
                assert(self.hosts@[j] == old_self.hosts@[j]);
            }
        }
        self.lemma_registrations_kept(old_self);
    }

    /// Host `owner` saw its own earlier entries finish: one `Saw` on its log that lists no
    /// occurrence and holds the evidence `dones` (each a `Done` of this owner, of this session,
    /// named by the logs). It runs no host work.
    pub fn host_saw(&mut self, owner: usize, dones: Tracked<Seq<&Done>>)
        requires
            old(self).inv(),
            old(self).live(),
            owner < old(self).hosts().len(),
            dones_of_session(dones@, old(self).sid()),
            forall|i: int|
                0 <= i < dones@.len() ==> (#[trigger] dones@[i]).dev() == old(
                    self,
                ).hosts()[owner as int].host(),
            known_named(old(self).logs(), old(self).sid(), held_known(Seq::empty(), dones@)),
        ensures
            final(self).inv(),
            final(self).live(),
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid(),
            final(self).devices() == old(self).devices(),
            final(self).hosts().len() == old(self).hosts().len(),
            forall|j: int|
                0 <= j < old(self).hosts().len() && j != owner ==> #[trigger] final(self).hosts()[j]
                    == old(self).hosts()[j],
            final(self).hosts()[owner as int].host() == old(self).hosts()[owner as int].host(),
            final(self).hosts()[owner as int].log() == old(self).hosts()[owner as int].log().push(
                final(self).hosts()[owner as int].log().last(),
            ),
            final(self).hosts()[owner as int].log().last() == (Submission::Saw {
                refs: ISet::empty(),
                num: entry_num(final(self).hosts()[owner as int].log().last()),
                known: held_known(Seq::empty(), dones@),
            }),
            final(self).hosts()[owner as int].ran() == old(self).hosts()[owner as int].ran().push(
                HostWorkEntry::Saw,
            ),
    {
        let ghost old_self = *self;
        let side = &mut self.hosts[owner];
        proof {
            assert(old_self.hosts@[owner as int] == *side);
            assert forall|i: int| 0 <= i < dones@.len() implies (#[trigger] dones@[i]).sid()
                == side.sid() by {
                lemma_held_of_elim(dones@, old_self.sid(), i);
                old_self.lemma_inv_host(owner as int);
            }
        }
        side.saw(dones);
        proof {
            let new = self.hosts@[owner as int].log().last();
            assert forall|j: int|
                0 <= j < self.hosts@.len() && j != owner implies #[trigger] self.hosts@[j]
                == old_self.hosts@[j] by {}
            assert forall|t: Know| #[trigger] entry_known(new).contains(t) implies t is Done
                && t->Done_3 == old_self.hosts@[owner as int].host() by {
                reveal(held_known);
                reveal(coral_runtime_submission::tokens::Done::tokens);
            }
            self.lemma_host_saw_step(old_self, owner as int, new);
        }
    }

    /// Whether the work a ticket of device `d` names has finished: wait for it, or ask once.
    /// Submits nothing.
    pub fn observe(&mut self, d: usize, t: &B::Ticket, wait: bool) -> (r: Result<
        Option<Tracked<B::Completed>>,
        Fault,
    >)
        requires
            old(self).inv(),
            d < old(self).devices().len(),
            B::ticket_on(t) == (
                old(self).sid(),
                old(self).devices()[d as int].view().device,
                old(self).devices()[d as int].view().number,
            ),
        ensures
            final(self).inv(),
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid()
                && final(self).hosts() == old(self).hosts(),
            final(self).devices().len() == old(self).devices().len(),
            forall|d2: int|
                0 <= d2 < old(self).devices().len() && d2 != d
                    ==> #[trigger] final(self).devices()[d2] == old(self).devices()[d2],
            kept(
                old(self).devices()[d as int].view(),
                final(self).devices()[d as int].view(),
                r is Ok,
            ),
            final(self).live() == (old(self).live() && r is Ok),
            wait && r is Ok ==> r->Ok_0 is Some,
            r matches Ok(Some(c)) ==> dones_of(tokens(t), dones(&c@)) && completes(
                t.submitted(),
                c@.done(),
            ),
    {
        hide(Sides::inv);
        let ghost old_self = *self;
        proof {
            old_self.lemma_inv_dev(d as int);
        }
        let dev = &mut self.devs[d];
        let r = if wait {
            match dev.host_wait(t) {
                Ok(c) => Ok(Some(c)),
                Err(f) => Err(f),
            }
        } else {
            dev.host_query(t)
        };
        if r.is_err() {
            self.live = false;
        }
        proof {
            assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
            self.lemma_kept_step(old_self, d as int, r is Ok);
        }
        r
    }

    /// The end of a finished ticket of device `d`: its event goes back to the pool and the slot it
    /// held, if any, comes back.
    pub fn release(&mut self, d: usize, t: B::Ticket, c: Tracked<&B::Completed>) -> (s: Option<
        B::Slot,
    >)
        requires
            old(self).inv(),
            d < old(self).devices().len(),
            B::ticket_on(&t) == (
                old(self).sid(),
                old(self).devices()[d as int].view().device,
                old(self).devices()[d as int].view().number,
            ),
            completes(t.submitted(), c@.done()),
        ensures
            final(self).inv(),
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid()
                && final(self).hosts() == old(self).hosts(),
            final(self).devices().len() == old(self).devices().len(),
            forall|d2: int|
                0 <= d2 < old(self).devices().len() && d2 != d
                    ==> #[trigger] final(self).devices()[d2] == old(self).devices()[d2],
            kept(
                old(self).devices()[d as int].view(),
                final(self).devices()[d as int].view(),
                true,
            ),
            final(self).live() == old(self).live(),
            s is Some <==> B::ticket_slot(&t) is Some,
            s matches Some(s) ==> Some(B::slot(&s)) == B::ticket_slot(&t),
    {
        hide(Sides::inv);
        let ghost old_self = *self;
        proof {
            old_self.lemma_inv_dev(d as int);
        }
        let dev = &mut self.devs[d];
        let s = dev.recycle_event(t, c);
        proof {
            assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
            self.lemma_kept_step(old_self, d as int, true);
        }
        s
    }

    /// **A slot of device `d` goes back for good**: the handle no longer owns its memory. Nothing
    /// that a session reads of the handle changes.
    pub fn free_slot(&mut self, d: usize, s: B::Slot)
        requires
            old(self).inv(),
            d < old(self).devices().len(),
            B::slot(&s).on == (
                old(self).sid(),
                old(self).devices()[d as int].view().device,
                old(self).devices()[d as int].view().number,
            ),
        ensures
            final(self).inv(),
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid()
                && final(self).hosts() == old(self).hosts(),
            final(self).devices().len() == old(self).devices().len(),
            forall|d2: int|
                0 <= d2 < old(self).devices().len() && d2 != d
                    ==> #[trigger] final(self).devices()[d2] == old(self).devices()[d2],
            same_handle(
                old(self).devices()[d as int].view(),
                final(self).devices()[d as int].view(),
            ),
            run_log(final(self).devices()[d as int].view()) == run_log(
                old(self).devices()[d as int].view(),
            ),
            final(self).live() == old(self).live(),
    {
        hide(Sides::inv);
        let ghost old_self = *self;
        proof {
            old_self.lemma_inv_dev(d as int);
        }
        let dev = &mut self.devs[d];
        dev.free_slot(s);
        proof {
            assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
            self.lemma_device_kept(old_self, d as int);
        }
    }

    /// The ids of the devices, which are their indexes in the deployment's table, in the order of
    /// the devices. The map of the owners is made from them at open.
    pub fn device_ids(&self) -> (r: Vec<u64>)
        requires
            self.inv(),
        ensures
            r@.len() == self.devices().len(),
            forall|s: int|
                0 <= s < r@.len() ==> DeviceId((#[trigger] r@[s]) as nat)
                    == self.devices()[s].view().device,
    {
        let mut r: Vec<u64> = Vec::new();
        let mut s: usize = 0;
        while s < self.devs.len()
            invariant
                self.inv(),
                s <= self.devs@.len(),
                r@.len() == s,
                forall|s2: int|
                    0 <= s2 < s ==> DeviceId((#[trigger] r@[s2]) as nat)
                        == self.devs@[s2].view().device,
            decreases self.devs@.len() - s,
        {
            proof {
                self.lemma_inv_dev(s as int);
            }
            r.push(self.devs[s].device_id());
            s += 1;
        }
        r
    }

    /// The ids of the hosts, which are their indexes in the deployment's table, in the order of the
    /// hosts. The map of the owners is made from them at open.
    pub fn host_ids(&self) -> (r: Vec<u64>)
        requires
            self.inv(),
        ensures
            r@.len() == self.hosts().len(),
            forall|j: int|
                0 <= j < r@.len() ==> DeviceId((#[trigger] r@[j]) as nat) == self.hosts()[j].host(),
    {
        let mut r: Vec<u64> = Vec::new();
        let mut j: usize = 0;
        while j < self.hosts.len()
            invariant
                self.inv(),
                j <= self.hosts@.len(),
                r@.len() == j,
                forall|j2: int|
                    0 <= j2 < j ==> DeviceId((#[trigger] r@[j2]) as nat) == self.hosts@[j2].host(),
            decreases self.hosts@.len() - j,
        {
            proof {
                assert(self.hosts@[j as int].wf());
            }
            r.push(self.hosts[j].host_id());
            j += 1;
        }
        r
    }

    /// What a call on device `d` needs of the invariant: the handle is well formed and of the
    /// session.
    proof fn lemma_inv_dev(&self, d: int)
        requires
            self.inv(),
            0 <= d < self.devs@.len(),
        ensures
            self.dev_ok(self.devs@[d]),
            self.devs@[d].wf(),
            self.devs@[d].view().sid == self.sid(),
            self.devs@[d].view().usable ==> self.devs@[d].view().maybe_in_flight.len() == 0,
            self.live() ==> self.devs@[d].view().usable,
    {
    }

    /// There is a device, and it is of the session.
    pub proof fn lemma_first_sid(&self)
        requires
            self.inv(),
        ensures
            self.devices().len() > 0 && self.devices()[0].view().sid == self.sid(),
    {
    }

    /// What a call on host `j` needs of the invariant: the side is well formed and of the session.
    proof fn lemma_inv_host(&self, j: int)
        requires
            self.inv(),
            0 <= j < self.hosts@.len(),
        ensures
            self.hosts@[j].wf(),
            self.hosts@[j].sid() == self.sid(),
    {
    }

    /// After a call on device `d` that `kept` its handle (nothing submitted): the invariant holds.
    proof fn lemma_kept_step(&self, old_self: Self, d: int, ok: bool)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            0 <= d < old_self.devs@.len(),
            self.hosts == old_self.hosts,
            self.devs@ == old_self.devs@.update(d, self.devs@[d]),
            self.devs@[d].wf(),
            kept(old_self.devs@[d].view(), self.devs@[d].view(), ok),
            self.live ==> old_self.live && ok,
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
    {
        reveal(kept);
        reveal(same_handle);
        old_self.lemma_inv_dev(d);
        self.lemma_device_kept(old_self, d);
    }

    /// After a call on device `d` that kept its handle and its run log: the invariant holds.
    proof fn lemma_device_kept(&self, old_self: Self, d: int)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            0 <= d < old_self.devs@.len(),
            self.hosts == old_self.hosts,
            self.devs@ == old_self.devs@.update(d, self.devs@[d]),
            self.devs@[d].wf(),
            same_handle(old_self.devs@[d].view(), self.devs@[d].view()),
            run_log(self.devs@[d].view()) == run_log(old_self.devs@[d].view()),
            self.devs@[d].view().maybe_in_flight == old_self.devs@[d].view().maybe_in_flight,
            self.devs@[d].view().usable ==> old_self.devs@[d].view().usable,
            self.live ==> old_self.live && self.devs@[d].view().usable,
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
    {
        reveal(same_handle);
        assert(old_self.dev_ok(old_self.devs@[d]));
        self.lemma_logs_dev(old_self, d);
        assert(self.logs() =~= old_self.logs());
        reveal(Sides::logs_kept);
        if d != 0 {
            assert(self.devs@[0] == old_self.devs@[0]);
        }
        assert forall|d2: int| 0 <= d2 < self.devs@.len() implies self.dev_ok(
            #[trigger] self.devs@[d2],
        ) by {
            if d2 != d {
                assert(old_self.dev_ok(old_self.devs@[d2]));
            }
        }
        assert forall|d1: int, d2: int| 0 <= d1 < d2 < self.devs@.len() implies (
        #[trigger] self.devs@[d1]).view().device != (#[trigger] self.devs@[d2]).view().device by {
            assert(old_self.devs@[d1].view().device != old_self.devs@[d2].view().device);
        }
        assert forall|j: int, d2: int|
            0 <= j < self.hosts@.len() && 0 <= d2 < self.devs@.len() implies (
        #[trigger] self.hosts@[j]).host() != (#[trigger] self.devs@[d2]).view().device by {
            assert(old_self.hosts@[j].host() != old_self.devs@[d2].view().device);
        }
        self.lemma_registrations_kept(old_self);
    }
}

} // verus!
