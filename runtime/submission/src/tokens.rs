//! The submission records: a device log entry, a ticket's `Submitted` tokens, completion `Done`
//! tokens and a captured graph's read-back. A backend calls the function that records a vendor call
//! right after that call (one trust assumption each). Fields and constructors are private: a log or
//! capture record comes only from a `DeviceRegistration` (`crate::registration`). Whoever holds one
//! can record on it; rule `submit-records-callsite`, in this repository, names the files that may.
//!
//! **This file is counted as trusted, though Verus proves it**: nothing says that a record function
//! says the right thing of the call beside it but a reader of its contract. No other file of the
//! crate reaches the private fields here. So `crate::registration` and `crate::entry_facts` make
//! nothing that a function here does not give them, and `SessionIds::fresh` gives the records of a
//! device id once a session.
//!
//! Entry numbers need no global counter: an entry's number is one more than the largest number in
//! its log and in the tokens its call holds (`num_after`, rule `tokens_ok`). One record call makes
//! one entry, so a vendor call can never give two tokens for one part.
#[cfg(verus_keep_ghost)]
use crate::entry_facts::{lemma_next_num, lemma_num_after_push, lemma_ticket_of_entry, next_num};
#[cfg(verus_keep_ghost)]
pub use crate::entry_facts::{lemma_done_of_entry, lemma_number_after};
use crate::grants::Grants;
use crate::in_flight::MaybeRunning;
use crate::mark::MarkRight;
use crate::number::SessionNumber;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::CommPlace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::CommId;
use coral_spec::execution::memory::{DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, entry_num, Know, Wait};
use coral_spec::execution::run::{EventRef, RecordedGraph, Sent, SessionId, Submission, SubmitLog};
use vstd::prelude::*;
use vstd::resource::map::GhostMapAuth;
use vstd::resource::Loc;

verus! {

/// A token's entry number.
pub open spec fn token_num(k: Know) -> nat {
    match k {
        Know::Submitted(_, n, _, _) => n,
        Know::Done(_, n, _, _) => n,
    }
}

/// `n` may number the next entry of `log` whose call holds `known`: it is larger than every entry's
/// number in `log` and than every held token's.
#[verifier::opaque]
pub open spec fn num_after(log: SubmitLog, known: ISet<Know>, n: nat) -> bool {
    &&& forall|i: int| 0 <= i < log.len() ==> entry_num(#[trigger] log[i]) < n
    &&& forall|k: Know| #[trigger] known.contains(k) ==> token_num(k) < n
}

/// The `Submitted` tokens of `entry` on `dev` in session `sid`: one per occurrence the entry holds,
/// numbered as the entry.
#[verifier::opaque]
pub open spec fn entry_tokens(sid: SessionId, dev: DeviceId, entry: Submission) -> ISet<Know> {
    ISet::new(
        |k: Know|
            exists|e: EventRef| #[trigger]
                entry_has(entry, e) && k == Know::Submitted(sid, entry_num(entry), e, dev),
    )
}

/// The `Done` tokens for the same parts.
#[verifier::opaque]
pub open spec fn entry_dones(sid: SessionId, dev: DeviceId, entry: Submission) -> ISet<Know> {
    ISet::new(
        |k: Know|
            exists|e: EventRef| #[trigger]
                entry_has(entry, e) && k == Know::Done(sid, entry_num(entry), e, dev),
    )
}

/// A live ticket's tokens: the `Submitted` token of each occurrence `refs` that entry `num` of
/// `dev`'s log holds, in session `sid`. Linear: never copied, and used up only by the backend's
/// recycle.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
pub tracked struct Submitted {
    ghost sid: SessionId,
    ghost num: nat,
    ghost dev: DeviceId,
    ghost refs: ISet<EventRef>,
}

impl Submitted {
    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.sid
    }

    /// The entry's number.
    pub closed spec fn num(&self) -> nat {
        self.num
    }

    /// The device.
    pub closed spec fn dev(&self) -> DeviceId {
        self.dev
    }

    /// The occurrences.
    pub closed spec fn refs(&self) -> ISet<EventRef> {
        self.refs
    }

    /// The tokens.
    #[verifier::opaque]
    pub open spec fn tokens(&self) -> ISet<Know> {
        ISet::new(
            |k: Know|
                exists|e: EventRef| #[trigger]
                    self.refs().contains(e) && k == Know::Submitted(
                        self.sid(),
                        self.num(),
                        e,
                        self.dev(),
                    ),
        )
    }
}

/// Completion evidence for the same parts as a ticket: the driver reported its event complete.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
pub tracked struct Done {
    ghost sid: SessionId,
    ghost num: nat,
    ghost dev: DeviceId,
    ghost refs: ISet<EventRef>,
}

impl Done {
    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.sid
    }

    /// The entry's number.
    pub closed spec fn num(&self) -> nat {
        self.num
    }

    /// The device.
    pub closed spec fn dev(&self) -> DeviceId {
        self.dev
    }

    /// The occurrences.
    pub closed spec fn refs(&self) -> ISet<EventRef> {
        self.refs
    }

    /// The tokens.
    #[verifier::opaque]
    pub open spec fn tokens(&self) -> ISet<Know> {
        ISet::new(
            |k: Know|
                exists|e: EventRef| #[trigger]
                    self.refs().contains(e) && k == Know::Done(
                        self.sid(),
                        self.num(),
                        e,
                        self.dev(),
                    ),
        )
    }
}

/// The tokens a call holds: every ticket's and every evidence's.
#[verifier::opaque]
pub open spec fn held_known(tickets: Seq<&Submitted>, dones: Seq<&Done>) -> ISet<Know> {
    ISet::new(
        |k: Know|
            (exists|i: int| 0 <= i < tickets.len() && #[trigger] tickets[i].tokens().contains(k))
                || (exists|i: int|
                0 <= i < dones.len() && #[trigger] dones[i].tokens().contains(k)),
    )
}

/// The waits those tokens back: a device wait per ticket token, a host-observed wait per evidence
/// token.
#[verifier::opaque]
pub open spec fn held_waits(tickets: Seq<&Submitted>, dones: Seq<&Done>) -> ISet<Wait> {
    ISet::new(
        |w: Wait|
            match w {
                Wait::Device(e, x) => exists|i: int|
                    0 <= i < tickets.len() && #[trigger] tickets[i].refs().contains(e)
                        && tickets[i].dev() == x,
                Wait::HostObserved(e, x) => exists|i: int|
                    0 <= i < dones.len() && #[trigger] dones[i].refs().contains(e) && dones[i].dev()
                        == x,
            },
    )
}

/// Every token held is of session `sid`.
#[verifier::opaque]
pub open spec fn held_in(sid: SessionId, tickets: Seq<&Submitted>, dones: Seq<&Done>) -> bool {
    &&& forall|i: int| 0 <= i < tickets.len() ==> (#[trigger] tickets[i]).sid() == sid
    &&& forall|i: int| 0 <= i < dones.len() ==> (#[trigger] dones[i]).sid() == sid
}

/// The tokens handed to one record call: tickets borrowed for device waits, evidence for
/// host-observed ones.
pub struct Held<'a> {
    /// The tickets.
    pub tickets: Tracked<Seq<&'a Submitted>>,
    /// The evidence.
    pub dones: Tracked<Seq<&'a Done>>,
}

/// One device's submission log in one session. Only the record functions below append to it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
pub struct Log {
    entries: Ghost<SubmitLog>,
    top: Ghost<nat>,
    sid: Ghost<SessionId>,
    dev: Ghost<DeviceId>,
}

impl Log {
    /// The entries, in order.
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

    /// The largest entry number so far bounds every entry's.
    pub closed spec fn wf(&self) -> bool {
        forall|i: int|
            0 <= i < self.entries@.len() ==> entry_num(#[trigger] self.entries@[i]) <= self.top@
    }

    /// Adds entry `s`, whose call held `tickets` and `dones`, and gives its ticket exactly when
    /// `record`.
    fn enter(
        &mut self,
        s: Ghost<Submission>,
        tickets: Ghost<Seq<&Submitted>>,
        dones: Ghost<Seq<&Done>>,
        record: bool,
    ) -> (t: Tracked<Option<Submitted>>)
        requires
            old(self).wf(),
            entry_num(s@) == next_num(old(self).entries(), tickets@, dones@),
        ensures
            final(self).entries() == old(self).entries().push(s@),
            recorded(
                old(self).entries(),
                final(self),
                old(self).sid(),
                old(self).dev(),
                held_known(tickets@, dones@),
                s@,
                record,
                t@,
            ),
    {
        let ghost refs = ISet::new(|e: EventRef| entry_has(s@, e));
        let tracked tok = Submitted { sid: self.sid@, num: entry_num(s@), dev: self.dev@, refs };
        proof {
            lemma_next_num(self.entries@, tickets@, dones@);
            lemma_num_after_push(self.entries@, held_known(tickets@, dones@), s@);
            lemma_ticket_of_entry(tok, s@);
            reveal(recorded);
        }
        self.entries = Ghost(self.entries@.push(s@));
        self.top = Ghost(entry_num(s@));
        if record {
            Tracked(Some(tok))
        } else {
            Tracked(None)
        }
    }
}

/// What every record function keeps and gives: the log grew by entry `s` with a number after the
/// log and the held tokens, and `t` holds the entry's `Submitted` tokens exactly when `record`.
#[verifier::opaque]
pub open spec fn recorded(
    old_log: SubmitLog,
    log: &Log,
    sid: SessionId,
    dev: DeviceId,
    known: ISet<Know>,
    s: Submission,
    record: bool,
    t: Option<Submitted>,
) -> bool {
    &&& log.wf() && log.sid() == sid && log.dev() == dev
    &&& num_after(old_log, known, entry_num(s))
    &&& log.entries() == old_log.push(s)
    &&& (t is Some <==> record)
    &&& t matches Some(t) ==> t.sid() == sid && t.dev() == dev && t.num() == entry_num(s)
        && t.tokens() == entry_tokens(sid, dev, s) && forall|e: EventRef|
        t.refs().contains(e) <==> #[trigger] entry_has(s, e)
}

/// Record one op: this device's launches of occurrence `at` on `stream`, as the vendor call
/// received them (`sent`, one
/// per launch; `staged`, an upload's staged bytes), after the waits the held tokens back. Trust assumption `record-op`:
/// called right after the vendor accepted that call, with what it was given.
pub fn record_op(
    log: &mut Log,
    at: Ghost<EventRef>,
    stream: u32,
    sent: Ghost<Seq<Sent>>,
    staged: Ghost<Option<Mem>>,
    held: Held,
    record: bool,
) -> (t: Tracked<Option<Submitted>>)
    requires
        old(log).wf(),
        held_in(old(log).sid(), held.tickets@, held.dones@),
    ensures
        recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            held_known(held.tickets@, held.dones@),
            Submission::Op {
                at: at@,
                num: entry_num(final(log).entries().last()),
                stream: stream as nat,
                sent: sent@,
                staged: staged@,
                waits: held_waits(held.tickets@, held.dones@),
                known: held_known(held.tickets@, held.dones@),
            },
            record,
            t@,
        ),
{
    let ghost waits = held_waits(held.tickets@, held.dones@);
    let ghost s = Submission::Op {
        at: at@,
        num: next_num(log.entries@, held.tickets@, held.dones@),
        stream: stream as nat,
        sent: sent@,
        staged: staged@,
        waits,
        known: held_known(held.tickets@, held.dones@),
    };
    log.enter(Ghost(s), Ghost(held.tickets@), Ghost(held.dones@), record)
}

/// What a replay entry says it runs: the (occurrence, launch index) of each launch, the node each
/// runs, and the order it claims between occurrences.
pub type ReplayShape = (Seq<(EventRef, nat)>, Seq<nat>, ISet<(EventRef, EventRef)>);

/// Record one replay of captured graph `graph` on `stream`: this device's launches, the node of
/// each and the order it claims (`shape`), after the waits the held tokens back. A ticket exactly
/// when `record`. Trust assumption `record-replay`: called right after the vendor accepted the graph launch.
pub fn record_replay(
    log: &mut Log,
    shape: Ghost<ReplayShape>,
    stream: u32,
    graph: Ghost<nat>,
    held: Held,
    record: bool,
) -> (t: Tracked<Option<Submitted>>)
    requires
        old(log).wf(),
        held_in(old(log).sid(), held.tickets@, held.dones@),
    ensures
        recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            held_known(held.tickets@, held.dones@),
            Submission::Replay {
                launches: shape@.0,
                num: entry_num(final(log).entries().last()),
                stream: stream as nat,
                graph: graph@,
                node_of: shape@.1,
                edges: shape@.2,
                waits: held_waits(held.tickets@, held.dones@),
                known: held_known(held.tickets@, held.dones@),
            },
            record,
            t@,
        ),
{
    let ghost s = Submission::Replay {
        launches: shape@.0,
        num: next_num(log.entries@, held.tickets@, held.dones@),
        stream: stream as nat,
        graph: graph@,
        node_of: shape@.1,
        edges: shape@.2,
        waits: held_waits(held.tickets@, held.dones@),
        known: held_known(held.tickets@, held.dones@),
    };
    log.enter(Ghost(s), Ghost(held.tickets@), Ghost(held.dones@), record)
}

/// Record that the host held the evidence `dones` at this point of the log; nothing goes to the
/// device. The entry names no
/// occurrence: what the host saw is in the evidence it holds. Trust assumption `record-saw`: called only after that evidence was
/// in hand.
pub fn record_saw(log: &mut Log, dones: Tracked<Seq<&Done>>)
    requires
        old(log).wf(),
        held_in(old(log).sid(), Seq::empty(), dones@),
    ensures
        recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            held_known(Seq::empty(), dones@),
            Submission::Saw {
                refs: ISet::empty(),
                num: entry_num(final(log).entries().last()),
                known: held_known(Seq::empty(), dones@),
            },
            false,
            None,
        ),
{
    let ghost s = Submission::Saw {
        refs: ISet::empty(),
        num: next_num(log.entries@, Seq::empty(), dones@),
        known: held_known(Seq::empty(), dones@),
    };
    let t = log.enter(Ghost(s), Ghost(Seq::empty()), Ghost(dones@), false);
    proof {
        reveal(recorded);
        assert(t@ == None::<Submitted>);
    }
}

/// The evidence that the parts of ticket `t` are done. Trust assumption `observe-done`: called only right after the driver
/// reported `t`'s vendor event complete (an event query that answered done, or an event wait that returned), or, for a host op and the
/// CPU device, right after the op's own call returned. `log` is
/// the log `t` belongs to, which a backend keeps private, so a borrowed ticket alone gives no evidence:
///
/// ```
/// use coral_runtime_submission::tokens::{observe_done, Done, Log, Submitted};
/// use vstd::prelude::Tracked;
/// fn with_log(log: &Log, t: Tracked<&Submitted>) -> Tracked<Done> {
///     observe_done(log, t)
/// }
/// ```
///
/// ```compile_fail,E0061
/// use coral_runtime_submission::tokens::{observe_done, Done, Submitted};
/// use vstd::prelude::Tracked;
/// fn without_log(t: Tracked<&Submitted>) -> Tracked<Done> {
///     observe_done(t)
/// }
/// ```
pub fn observe_done(log: &Log, t: Tracked<&Submitted>) -> (d: Tracked<Done>)
    requires
        t@.sid() == log.sid() && t@.dev() == log.dev(),
    ensures
        d@.sid() == t@.sid() && d@.num() == t@.num() && d@.dev() == t@.dev() && d@.refs()
            == t@.refs(),
        forall|s: SessionId, n: nat, e: EventRef, x: DeviceId| #[trigger]
            d@.tokens().contains(Know::Done(s, n, e, x)) <==> t@.tokens().contains(
                Know::Submitted(s, n, e, x),
            ),
        forall|k: Know| #[trigger] d@.tokens().contains(k) ==> k is Done,
{
    let tracked d = Done { sid: t@.sid, num: t@.num, dev: t@.dev, refs: t@.refs };
    proof {
        reveal(Submitted::tokens);
        reveal(Done::tokens);
    }
    Tracked(d)
}

/// Run host op `at` (a kernel whose device is the host, such as a table builder or a load slice),
/// record it in the
/// host's log after the waits the held evidence backs, and return its `Done`. Trust assumption `run-host`: `work` is the
/// op's kernel, and running it to its return is the whole effect of the op; what it returns (the slot it wrote) comes
/// back beside the `Done`.
pub fn run_host<R, F: FnOnce() -> R>(
    log: &mut Log,
    at: Ghost<EventRef>,
    sent: Ghost<Seq<Sent>>,
    dones: Tracked<Seq<&Done>>,
    work: F,
) -> (r: (Tracked<Done>, R))
    requires
        old(log).wf(),
        held_in(old(log).sid(), Seq::empty(), dones@),
        work.requires(()),
    ensures
        recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            held_known(Seq::empty(), dones@),
            Submission::Op {
                at: at@,
                num: entry_num(final(log).entries().last()),
                stream: 0,
                sent: sent@,
                staged: None,
                waits: held_waits(Seq::empty(), dones@),
                known: held_known(Seq::empty(), dones@),
            },
            false,
            None,
        ),
        r.0@.tokens() == entry_dones(old(log).sid(), old(log).dev(), final(log).entries().last()),
        work.ensures((), r.1),
{
    let tracked none: Seq<&Submitted> = Seq::tracked_empty();
    let t = record_op(log, at, 0, sent, Ghost(None), Held { tickets: Tracked(none), dones }, true);
    let out = work();
    proof {
        reveal(recorded);
    }
    let tracked tok = t.get().tracked_unwrap();
    let d = observe_done(log, Tracked(&tok));
    proof {
        lemma_done_of_entry(tok, d@, log.entries().last());
    }
    (d, out)
}

/// One device's captured graphs, as the backend recorded them, by id (how far each was compared
/// with the vendor's read-back: trust assumption `record-capture`). Only `record_capture` adds one,
/// under an id this record does not hold; none is ever removed or rewritten, so every replay entry
/// keeps the record it named. Ending a graph in the driver drops the vendor handle only.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
pub struct Captures {
    graphs: Ghost<IMap<nat, RecordedGraph>>,
    sid: Ghost<SessionId>,
    dev: Ghost<DeviceId>,
}

impl Captures {
    /// The graphs.
    pub closed spec fn graphs(&self) -> IMap<nat, RecordedGraph> {
        self.graphs@
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.sid@
    }

    /// The device.
    pub closed spec fn dev(&self) -> DeviceId {
        self.dev@
    }
}

/// Record captured graph `id`. Trust assumption `record-capture`: `read.nodes` are the calls the backend captured, one node a
/// call, accepted against the vendor's read-back (a kernel's node in full; a library call only by its nodes' place), and
/// `read.edges` the read-back's edges between two calls.
pub fn record_capture(c: &mut Captures, id: Ghost<nat>, read: Ghost<RecordedGraph>)
    requires
        !old(c).graphs().contains_key(id@),
    ensures
        final(c).graphs() == old(c).graphs().insert(id@, read@),
        final(c).sid() == old(c).sid() && final(c).dev() == old(c).dev(),
{
    c.graphs = Ghost(c.graphs@.insert(id@, read@));
}

/// **The device ids of one session that have records already.** The one maker of a device id's four
/// records asks for it. Linear, and only [`SessionIds::open`] makes one.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
pub(crate) tracked struct SessionIds {
    /// The session's number, which no other has.
    tracked number: SessionNumber,
    /// One line for each of the device ids ([`crate::mark`]).
    tracked table: GhostMapAuth<DeviceId, Loc>,
}

/// **The right to make one new record of one device id.** Only [`SessionIds::fresh`] makes one, and
/// it keeps it: so nobody else can call `Grants::new` or `MaybeRunning::new`.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
pub(crate) tracked struct RecordsPermit {
    ghost sid: SessionId,
    ghost dev: DeviceId,
}

impl RecordsPermit {
    /// The session.
    pub(crate) closed spec fn sid(&self) -> SessionId {
        self.sid
    }

    /// The device.
    pub(crate) closed spec fn dev(&self) -> DeviceId {
        self.dev
    }
}

impl SessionIds {
    /// The table is the one that the session's number names.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        self.table.id() == self.number.table()
    }

    /// The session.
    pub(crate) closed spec fn sid(&self) -> SessionId {
        self.number.sid()
    }

    /// The device ids that have their records.
    pub(crate) closed spec fn taken(&self) -> ISet<DeviceId> {
        ISet::new(|d: DeviceId| self.table@.contains_key(d))
    }

    /// A new session, in which no device id has records.
    // Never ensure anything about `u@.sid()`: a caller that could name it could make two of one
    // session, and so two logs of one device id.
    pub(crate) fn open() -> (u: Tracked<SessionIds>)
        ensures
            u@.taken() == ISet::<DeviceId>::empty(),
    {
        let tracked (table, _) = GhostMapAuth::<DeviceId, Loc>::new(Map::empty());
        let tracked u = SessionIds { number: SessionNumber::fresh(table.id()), table };
        assert(u.taken() =~= ISet::<DeviceId>::empty());
        Tracked(u)
    }

    /// The four records of device id `dev`, all empty, and the right to say which handle it has. It
    /// asks that the device id had none.
    pub(crate) fn fresh(u: Tracked<&mut SessionIds>, dev: Ghost<DeviceId>) -> (r: (
        Log,
        Captures,
        Grants,
        MaybeRunning,
        Tracked<MarkRight>,
    ))
        requires
            !old(u@).taken().contains(dev@),
        ensures
            final(u@).sid() == old(u@).sid(),
            final(u@).taken() == old(u@).taken().insert(dev@),
            r.0.wf(),
            r.0.entries() == Seq::<Submission>::empty(),
            r.0.sid() == old(u@).sid() && r.0.dev() == dev@,
            r.1.graphs() == IMap::<nat, RecordedGraph>::empty(),
            r.1.sid() == old(u@).sid() && r.1.dev() == dev@,
            r.2.given() == Seq::<(DeviceId, int, nat)>::empty(),
            r.2.joins() == IMap::<CommId, CommPlace>::empty(),
            r.2.sid() == old(u@).sid() && r.2.dev() == dev@,
            r.3.entries() == Seq::<Submission>::empty(),
            r.3.sid() == old(u@).sid() && r.3.dev() == dev@,
            r.4@.sid() == old(u@).sid() && r.4@.dev() == dev@,
        no_unwind
    {
        let tracked u = u.get();
        let ghost (sid, before) = (u.sid(), u.taken());
        proof {
            use_type_invariant(&*u);
        }
        let tracked right = MarkRight::of(&u.number, &mut u.table, dev@);
        assert(u.taken() =~= before.insert(dev@)) by {
            assert forall|d: DeviceId|
                u.table@.contains_key(d) <==> before.contains(d) || d == dev@ by {
                assert(u.table@.dom().contains(d) <==> before.contains(d) || d == dev@);
            }
        }
        let tracked new = RecordsPermit { sid, dev: dev@ };
        (
            Log { entries: Ghost(Seq::empty()), top: Ghost(0), sid: Ghost(sid), dev },
            Captures { graphs: Ghost(IMap::empty()), sid: Ghost(sid), dev },
            Grants::new(Tracked(&new)),
            MaybeRunning::new(Tracked(&new)),
            Tracked(right),
        )
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::run_host;
    use crate::registration::SessionAuthority;
    use std::cell::Cell;
    use vstd::prelude::{Ghost, Tracked};

    /// A host op's work runs exactly once.
    #[test]
    fn run_host_runs_its_work_once() {
        // Trust assumption `run-host`: the test's ghost arguments are erased by plain cargo.
        let (mut log, _, _, _) = SessionAuthority::open().register(0).unwrap().into_records();
        let runs = Cell::new(0);
        let _done = run_host(
            &mut log,
            Ghost::assume_new(),
            Ghost::assume_new(),
            Tracked::assume_new(),
            || runs.set(runs.get() + 1),
        );
        assert_eq!(runs.get(), 1);
    }
}
