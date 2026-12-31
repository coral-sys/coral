//! What a backend's tickets and evidence hold, and the record call's `Held` built from a call's
//! waits (a `Waits`'s tickets and evidence; over those types, not `B: Backend`, so an impl of the
//! trait can call it). A ticket holds one `Submitted` and evidence one `Done` (the records crate's
//! tokens): `HoldsSubmitted` and `HoldsDone` name it, so the tokens a ticket gives are the
//! `Submitted`'s own (`tokens`, `dones`), never a second definition an impl could get wrong.
//! `held_of` hands the record functions exactly the tokens and waits the trait's ensures name
//! (`known_of`, `waits_of`), and `lemma_recorded_pushed` turns a record function's `recorded` into
//! the trait's `pushed`.
#[cfg(verus_keep_ghost)]
use crate::plugin::backend::{known_of, kept, pushed, same, waits_of, FaultKind, HandleView};
use coral_runtime_submission::tokens::{Done, Held, Submitted};
use coral_spec::execution::run::SessionId;
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{
    entry_tokens, held_in, held_known, held_waits, num_after, recorded, Log,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, entry_num, EventRef, Know, Submission, Wait};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::modes::tracked_static_ref;

verus! {

/// A value that holds one `Submitted` token set: a backend's ticket.
pub trait HoldsSubmitted {
    /// The `Submitted` it holds.
    spec fn submitted(&self) -> Submitted;

    /// A borrow of it, for a record call's `Held`.
    fn held(&self) -> (r: Tracked<&Submitted>)
        ensures
            *r@ == self.submitted(),
    ;
}

/// Evidence that holds one `Done` token set: a backend's completion evidence.
pub trait HoldsDone {
    /// The `Done` it holds.
    spec fn done(&self) -> Done;

    /// A borrow of it, for a record call's `Held`.
    proof fn held_done(tracked &self) -> (tracked r: &Done)
        ensures
            *r == self.done(),
    ;
}

/// A `Done` is evidence by itself: a device call waits on `Done`s, whoever made them (a device
/// op's, through its backend's `held_done`, or a host unit's, from `HostSide::run_host_unit`).
impl HoldsDone for Done {
    // verus-lint: allow(no-new-open-spec): a Done holds itself; a caller's waits are stated over its tokens
    open spec fn done(&self) -> Done {
        *self
    }

    proof fn held_done(tracked &self) -> (tracked r: &Done) {
        self
    }
}

/// **An end that the host saw, which several holders can share**: the evidence of a slot, and the
/// next record that has to come after that end. An end that was reported stays reported, so holding
/// it twice says nothing new. A ticket is never put in one: its one holder takes the event back.
#[allow(dead_code, reason = "proofs alone read its field: plain cargo sees no reader")]
pub tracked struct SeenEnd {
    tracked d: &'static Done,
}

impl SeenEnd {
    /// The `Done` itself.
    pub closed spec fn done(&self) -> Done {
        *self.d
    }

    /// Its session.
    // verus-lint: allow(no-new-open-spec): the Done's own word, so that a statement reads alike of both
    pub open spec fn sid(&self) -> SessionId {
        self.done().sid()
    }

    /// Its tokens.
    // verus-lint: allow(no-new-open-spec): the Done's own word, so that a statement reads alike of both
    pub open spec fn tokens(&self) -> ISet<Know> {
        self.done().tokens()
    }

    /// The end `d`, for its first holder.
    pub proof fn of(tracked d: Done) -> (tracked e: SeenEnd)
        ensures
            e.done() == d,
    {
        SeenEnd { d: tracked_static_ref(d) }
    }

    /// The same end, for one more holder.
    pub proof fn again(tracked &self) -> (tracked e: SeenEnd)
        ensures
            e.done() == self.done(),
    {
        SeenEnd { d: self.d }
    }

    /// A borrow of the `Done`, for a record call's `Held`.
    pub proof fn held(tracked &self) -> (tracked d: &Done)
        ensures
            *d == self.done(),
    {
        self.d
    }
}

/// Both hold one end, or none.
// verus-lint: allow(no-new-open-spec): an equation of two `Done`s
pub open spec fn same_end(a: Option<SeenEnd>, b: Option<SeenEnd>) -> bool {
    a is Some == b is Some && (a matches Some(x) ==> b matches Some(y) && y.done() == x.done())
}

/// Evidence whose end can be held once more, beside whoever keeps the evidence.
pub trait SharesCompletion: HoldsDone {
    /// Its end.
    proof fn end(tracked &self) -> (tracked e: SeenEnd)
        ensures
            e.done() == self.done(),
    ;
}

/// The `Submitted` tokens a ticket holds.
// verus-lint: allow(no-new-open-spec): the trait's ensures name a ticket's tokens; the body says they are its Submitted's
pub open spec fn tokens<T: HoldsSubmitted>(t: &T) -> ISet<Know> {
    t.submitted().tokens()
}

/// The `Done` tokens evidence holds.
// verus-lint: allow(no-new-open-spec): the trait's ensures name evidence's tokens; the body says they are its Done's
pub open spec fn dones<C: HoldsDone>(c: &C) -> ISet<Know> {
    c.done().tokens()
}

/// The token sets of the tickets a call waits on, in order. (Over the tickets, not the `Waits`: the
/// trait's own specs use it, and a spec fn over `B: Backend` would make the trait refer to itself.)
// verus-lint: allow(no-new-open-spec): the submit methods' ensures are stated over it; held_of's ensures match it
pub open spec fn ticket_sets<T: HoldsSubmitted>(ts: Seq<&T>) -> Seq<ISet<Know>> {
    Seq::new(ts.len(), |i: int| tokens(ts[i]))
}

/// The token sets of the evidence a call holds, in order.
// verus-lint: allow(no-new-open-spec): the submit methods' ensures are stated over it; held_of's ensures match it
pub open spec fn done_sets<C: HoldsDone>(cs: Seq<&C>) -> Seq<ISet<Know>> {
    Seq::new(cs.len(), |i: int| dones(cs[i]))
}

/// Every ticket `ts` and every evidence `cs` is of session `sid`.
#[verifier::opaque]
pub open spec fn waits_in<T: HoldsSubmitted, C: HoldsDone>(
    ts: Seq<&T>,
    cs: Seq<&C>,
    sid: SessionId,
) -> bool {
    &&& forall|i: int| 0 <= i < ts.len() ==> (#[trigger] ts[i]).submitted().sid() == sid
    &&& forall|i: int| 0 <= i < cs.len() ==> (#[trigger] cs[i]).done().sid() == sid
}

/// Each evidence of `cs` is of session `sid`.
// verus-lint: allow(no-new-open-spec): the trait's `saw` asks it, and each caller shows it of its own evidence
#[verifier::opaque]
pub open spec fn evidence_of<C: HoldsDone>(cs: Seq<&C>, sid: SessionId) -> bool {
    forall|i: int| 0 <= i < cs.len() ==> (#[trigger] cs[i]).done().sid() == sid
}

/// The `Done`s the first `n` evidence hold, in order.
pub proof fn dones_held<'t, C: HoldsDone>(tracked cs: &Seq<&'t C>, n: nat) -> (tracked r: Seq<
    &'t Done,
>)
    requires
        n <= cs.len(),
    ensures
        r.len() == n,
        forall|i: int| 0 <= i < n ==> *(#[trigger] r[i]) == cs[i].done(),
    decreases n,
{
    if n == 0 {
        Seq::tracked_empty()
    } else {
        let tracked mut r = dones_held(cs, (n - 1) as nat);
        let tracked c: &'t C = *cs.tracked_borrow(n - 1);
        let tracked d: &'t Done = c.held_done();
        r.tracked_push(d);
        r
    }
}

/// Tickets and evidence whose token sets are `tsets` and `dsets`, all of session `sid`, hold
/// exactly the tokens `known_of` names and back exactly the waits `waits_of` names.
pub proof fn lemma_held(
    ts: Seq<&Submitted>,
    ds: Seq<&Done>,
    sid: SessionId,
    tsets: Seq<ISet<Know>>,
    dsets: Seq<ISet<Know>>,
)
    requires
        ts.len() == tsets.len(),
        ds.len() == dsets.len(),
        forall|i: int|
            0 <= i < ts.len() ==> (#[trigger] ts[i]).tokens() == tsets[i] && ts[i].sid() == sid,
        forall|i: int|
            0 <= i < ds.len() ==> (#[trigger] ds[i]).tokens() == dsets[i] && ds[i].sid() == sid,
    ensures
        held_in(sid, ts, ds),
        held_known(ts, ds) == known_of(tsets, dsets),
        held_waits(ts, ds) == waits_of(sid, tsets, dsets),
{
    reveal(held_in);
    assert(held_known(ts, ds) =~= known_of(tsets, dsets)) by {
        reveal(held_known);
        reveal(known_of);
        assert forall|k: Know|
            held_known(ts, ds).contains(k) <==> #[trigger] known_of(tsets, dsets).contains(k) by {
            if exists|i: int| 0 <= i < ts.len() && #[trigger] ts[i].tokens().contains(k) {
                let i = choose|i: int| 0 <= i < ts.len() && #[trigger] ts[i].tokens().contains(k);
                assert(tsets[i].contains(k));
            }
            if exists|i: int| 0 <= i < ds.len() && #[trigger] ds[i].tokens().contains(k) {
                let i = choose|i: int| 0 <= i < ds.len() && #[trigger] ds[i].tokens().contains(k);
                assert(dsets[i].contains(k));
            }
            if exists|i: int| 0 <= i < tsets.len() && #[trigger] tsets[i].contains(k) {
                let i = choose|i: int| 0 <= i < tsets.len() && #[trigger] tsets[i].contains(k);
                assert(ts[i].tokens().contains(k));
            }
            if exists|i: int| 0 <= i < dsets.len() && #[trigger] dsets[i].contains(k) {
                let i = choose|i: int| 0 <= i < dsets.len() && #[trigger] dsets[i].contains(k);
                assert(ds[i].tokens().contains(k));
            }
        }
    }
    reveal(held_waits);
    reveal(waits_of);
    reveal(Submitted::tokens);
    reveal(Done::tokens);
    assert forall|x: Wait|
        held_waits(ts, ds).contains(x) <==> #[trigger] waits_of(sid, tsets, dsets).contains(x) by {
        match x {
            Wait::Device(e, dev) => {
                if held_waits(ts, ds).contains(x) {
                    let i = choose|i: int|
                        0 <= i < ts.len() && #[trigger] ts[i].refs().contains(e) && ts[i].dev()
                            == dev;
                    assert(tsets[i].contains(Know::Submitted(sid, ts[i].num(), e, dev)));
                }
                if waits_of(sid, tsets, dsets).contains(x) {
                    let (i, n) = choose|i: int, n: nat|
                        0 <= i < tsets.len() && #[trigger] tsets[i].contains(
                            Know::Submitted(sid, n, e, dev),
                        );
                    assert(ts[i].tokens().contains(Know::Submitted(sid, n, e, dev)));
                    assert(ts[i].refs().contains(e));
                }
            },
            Wait::HostObserved(e, dev) => {
                if held_waits(ts, ds).contains(x) {
                    let i = choose|i: int|
                        0 <= i < ds.len() && #[trigger] ds[i].refs().contains(e) && ds[i].dev()
                            == dev;
                    assert(dsets[i].contains(Know::Done(sid, ds[i].num(), e, dev)));
                }
                if waits_of(sid, tsets, dsets).contains(x) {
                    let (i, n) = choose|i: int, n: nat|
                        0 <= i < dsets.len() && #[trigger] dsets[i].contains(
                            Know::Done(sid, n, e, dev),
                        );
                    assert(ds[i].tokens().contains(Know::Done(sid, n, e, dev)));
                    assert(ds[i].refs().contains(e));
                }
            },
        }
    }
    assert(held_waits(ts, ds) =~= waits_of(sid, tsets, dsets));
}

/// **A call that is given a ticket waits for what the ticket names.** `ts[i]` is the ticket of
/// entry `s` of `dev`'s log, and `e` is an occurrence that `s` holds. Then the ticket is of session
/// `sid`, and the waits of a call with the tickets `ts` and any evidence `cs` name `e`'s part on
/// `dev`. So a client that submits work after other work can show the order without opening the
/// definition of a token.
pub proof fn lemma_ticket_waits<T: HoldsSubmitted, C: HoldsDone>(
    ts: Seq<&T>,
    i: int,
    cs: Seq<&C>,
    sid: SessionId,
    dev: DeviceId,
    s: Submission,
    e: EventRef,
)
    requires
        0 <= i < ts.len(),
        tokens(ts[i]) == entry_tokens(sid, dev, s),
        entry_has(s, e),
    ensures
        ts[i].submitted().sid() == sid,
        waits_of(sid, ticket_sets(ts), done_sets(cs)).contains(Wait::Device(e, dev)),
{
    reveal(entry_tokens);
    reveal(Submitted::tokens);
    reveal(waits_of);
    let (tsets, dsets, n) = (ticket_sets(ts), done_sets(cs), entry_num(s));
    let k = Know::Submitted(sid, n, e, dev);
    assert(entry_tokens(sid, dev, s).contains(k));
    assert(ts[i].submitted().tokens().contains(k));
    assert(tsets.len() == ts.len() && tsets[i] == tokens(ts[i]));
    // The wait is taken apart as `waits_of` does it, so that Verus finds the ticket and the number
    // there.
    assert forall|x: Wait| x == Wait::Device(e, dev) implies #[trigger] waits_of(
        sid,
        tsets,
        dsets,
    ).contains(x) by {
        match x {
            Wait::Device(e, dev) => {
                assert(tsets[i].contains(Know::Submitted(sid, n, e, dev)));
                assert(exists|a: int, m: nat|
                    0 <= a < tsets.len() && #[trigger] tsets[a].contains(
                        Know::Submitted(sid, m, e, dev),
                    ));
            },
            Wait::HostObserved(..) => {},
        }
    }
    assert(waits_of(sid, tsets, dsets).contains(Wait::Device(e, dev)));
}

/// The record call's `Held` for a call's waits: its tokens are exactly the ones the trait's ensures
/// name, and the waits they back are exactly `waits_of`.
pub fn held_of<'t, T: HoldsSubmitted, C: HoldsDone>(
    device: &'t [&'t T],
    host: &Tracked<Seq<&'t C>>,
    sid: Ghost<SessionId>,
) -> (h: Held<'t>)
    requires
        waits_in(device@, host@, sid@),
    ensures
        held_in(sid@, h.tickets@, h.dones@),
        held_known(h.tickets@, h.dones@) == known_of(ticket_sets(device@), done_sets(host@)),
        held_waits(h.tickets@, h.dones@) == waits_of(sid@, ticket_sets(device@), done_sets(host@)),
{
    let tracked mut ts: Seq<&'t Submitted> = Seq::tracked_empty();
    let mut i: usize = 0;
    while i < device.len()
        invariant
            i <= device.len(),
            ts.len() == i,
            forall|j: int| 0 <= j < i ==> *(#[trigger] ts[j]) == device@[j].submitted(),
        decreases device.len() - i,
    {
        let r: Tracked<&'t Submitted> = device[i].held();
        proof {
            ts.tracked_push(r.get());
        }
        i += 1;
    }
    let tracked ds = dones_held(host.borrow(), host@.len());
    proof {
        reveal(waits_in);
        let tsets = ticket_sets(device@);
        let dsets = done_sets(host@);
        assert forall|i: int| 0 <= i < ts.len() implies (#[trigger] ts[i]).tokens() == tsets[i]
            && ts[i].sid() == sid@ by {}
        assert forall|i: int| 0 <= i < ds.len() implies (#[trigger] ds[i]).tokens() == dsets[i]
            && ds[i].sid() == sid@ by {}
        lemma_held(ts, ds, sid@, tsets, dsets);
    }
    Held { tickets: Tracked(ts), dones: Tracked(ds) }
}

/// A submit call that recorded `entry(n)` and was otherwise kept: the trait's `pushed`, success
/// arm. The recorded entry is the log's last; `t` is the record function's ticket, and the call
/// gives its tokens.
pub proof fn lemma_recorded_pushed(
    v0: HandleView,
    v1: HandleView,
    log: &Log,
    entry: spec_fn(nat) -> Submission,
    known: ISet<Know>,
    record: bool,
    t: Option<Submitted>,
)
    requires
        same(v0, v1),
        v1.usable,
        v1.settled == v0.settled && v1.maybe_in_flight == v0.maybe_in_flight,
        v1.log == log.entries(),
        v1.log.len() > 0,
        v1.log.last() == entry(entry_num(v1.log.last())),
        recorded(v0.log, log, v0.sid, v0.device, known, v1.log.last(), record, t),
    ensures
        pushed(
            v0,
            v1,
            entry,
            known,
            record,
            match t {
                Some(t) => Ok(Some(t.tokens())),
                None => Ok(None),
            },
        ),
{
    reveal(recorded);
    reveal(pushed);
    let n = entry_num(v1.log.last());
    assert(num_after(v0.log, known, n) && v1.log == v0.log.push(entry(n)));
}

/// The `NotEnqueued` arm of `pushed`: nothing changed and the handle stays usable.
pub proof fn lemma_kept_pushed(
    v0: HandleView,
    v1: HandleView,
    entry: spec_fn(nat) -> Submission,
    known: ISet<Know>,
    record: bool,
)
    requires
        kept(v0, v1, true),
    ensures
        pushed(v0, v1, entry, known, record, Err(FaultKind::NotEnqueued)),
{
    reveal(pushed);
    reveal(kept);
}

/// The arm of `pushed` for a fault after the device may have received the entry: the entry,
/// numbered after the log and the held tokens, is in quarantine, the log is unchanged and the
/// handle is dead.
pub proof fn lemma_quarantined_pushed(
    v0: HandleView,
    v1: HandleView,
    entry: spec_fn(nat) -> Submission,
    known: ISet<Know>,
    record: bool,
    k: FaultKind,
    n: nat,
)
    requires
        same(v0, v1),
        !(k is NotEnqueued),
        !v1.usable,
        !v1.settled,
        v1.log == v0.log,
        num_after(v0.log, known, n),
        v1.maybe_in_flight == seq![entry(n)],
    ensures
        pushed(v0, v1, entry, known, record, Err(k)),
{
    reveal(pushed);
}

} // verus!
