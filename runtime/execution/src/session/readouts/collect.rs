//! The calls of [`Readouts`] ([`ReadoutCalls`], proved in `live`) and of early sending
//! (`ReadyLink`), as contracts.
//!
//! For each finished record, the session's `observe` makes one host read of its outputs through the
//! path, then calls `collect`, which decodes them. At the end it calls `sweep`. `collect` takes in
//! a whole record or nothing, so a fault leaves the readouts between two calls: `collected_more` is
//! what holds then, and `lemma_observed` gives `observed` once `sweep` has run too.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "contracts: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::early::feeds_ready;
use super::notes::{InFlight, OutNote, OwedRead};
use super::*;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use coral_spec::serving::request::ReqId;
use coral_runtime_output_streams::emit::Emitter;
use crate::session::control::deliver::StepNote;
use crate::session::control::{EngineHandle, StepsToLink, LinkInputs, CallRefusal};
use coral_collections::few::FewOwned;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::step_rule::StepRule;
use coral_spec::model::value::{TensorDataV, WordKindData};
use coral_plan_verifier::output_fact::OutputFact;
use coral_runtime_runner::runner::record::kept::LoggedHostRead;
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::host::HostReadBytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::ReadOf;
#[cfg(verus_keep_ghost)]
use crate::session::host_read::listed_read;
#[cfg(verus_keep_ghost)]
use super::emit::read_bytes;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorCodec;
use coral_spec::model::eval::CodecEnv;
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::EventRef;

verus! {

// ---------------------------------------------------------------- What `observe` leaves
/// Records were collected and nothing else happened: the log of outputs is the old one or longer,
/// every waiting output keeps its number, and each request waits for as many outputs as before.
/// **`observe` leaves this on `Err` too**: the outputs of the record that failed are still owed.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn collected_more(old: Readouts, new: Readouts) -> bool {
    let n = new.collected() - old.collected();
    &&& 0 <= n <= old.flights().len() && new.flights() == old.flights().skip(n)
    &&& old.emitted().is_prefix_of(new.emitted()) && old.next_number() <= new.next_number()
    &&& forall|x: u64|
        #![trigger new.output(x)]
        #![trigger old.output(x)]
        old.output(x) is Some ==> new.output(x) == old.output(x)
    &&& forall|x: u64| old.output(x) is Some ==> #[trigger] new.given(x) == old.given(x)
    &&& forall|x: u64|
        x < old.next_number() && old.output(x) is None ==> #[trigger] new.output(x) is None
    &&& notes_read(old.notes(), new.notes())
    &&& new.waits() == old.waits()
}

/// The notes are of the same steps, each with the same record, request and place. A note that says
/// which read brought the output stays the same: collecting only adds that to a note without it.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn notes_read(old: Map<nat, OutNote>, new: Map<nat, OutNote>) -> bool {
    &&& forall|s: nat| #[trigger] new.contains_key(s) == old.contains_key(s)
    &&& forall|s: nat|
        old.contains_key(s) ==> {
            &&& (#[trigger] new[s]).record == old[s].record && new[s].req == old[s].req
                && new[s].place == old[s].place
            &&& old[s].read is Some ==> new[s] == old[s]
        }
}

/// **What `observe` leaves on `Ok`**: records were collected, and no output waits for a request
/// that is over. Every output that waited for a live request keeps its number, and such a request
/// waits for as many outputs as before.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn observed(old: Readouts, new: Readouts, live: spec_fn(ReqId) -> bool) -> bool {
    let n = new.collected() - old.collected();
    &&& 0 <= n <= old.flights().len() && new.flights() == old.flights().skip(n)
    &&& old.emitted().is_prefix_of(new.emitted()) && old.next_number() <= new.next_number()
    &&& forall|x: u64| #[trigger] new.output(x) matches Some(o) ==> live(o.note.req)
    &&& forall|x: u64| #[trigger]
        old.output(x) matches Some(o) ==> live(o.note.req) ==> new.output(x) == old.output(x)
    &&& forall|x: u64|
        old.output(x) matches Some(o) ==> live(o.note.req) ==> #[trigger] new.given(x) == old.given(
            x,
        )
    &&& forall|x: u64|
        x < old.next_number() && old.output(x) is None ==> #[trigger] new.output(x) is None
    &&& notes_read(old.notes(), new.notes())
    &&& forall|q: ReqId| live(q) ==> #[trigger] new.waits().count(q) == old.waits().count(q)
}

/// Only the outputs of requests that are over were dropped.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn swept(old: Readouts, new: Readouts, live: spec_fn(ReqId) -> bool) -> bool {
    &&& new.collected() == old.collected() && new.flights() == old.flights() && new.owed()
        == old.owed()
    &&& new.emitted() == old.emitted() && new.notes() == old.notes() && new.next_number()
        == old.next_number()
    &&& forall|x: u64| #[trigger]
        new.output(x) == match old.output(x) {
            Some(o) => if live(o.note.req) {
                Some(o)
            } else {
                None
            },
            None => None,
        }
    &&& forall|q: ReqId| #[trigger]
        new.waits().count(q) == if live(q) {
            old.waits().count(q)
        } else {
            old.owes(q)
        }
    &&& forall|x: u64| #[trigger] new.given(x) == (old.given(x) && new.output(x) is Some)
    &&& forall|r: u64, p: nat| #[trigger]
        new.number_at_place(r, p) is Some ==> new.number_at_place(r, p) == old.number_at_place(r, p)
}

/// `collected_more` is transitive.
pub proof fn lemma_collected_trans(a: Readouts, b: Readouts, c: Readouts)
    requires
        collected_more(a, b),
        collected_more(b, c),
    ensures
        collected_more(a, c),
{
    let (n, m) = (b.collected() - a.collected(), c.collected() - b.collected());
    assert(a.flights().skip(n).skip(m) =~= a.flights().skip(n + m));
    assert(a.emitted().is_prefix_of(c.emitted())) by {
        assert(a.emitted() =~= c.emitted().subrange(0, a.emitted().len() as int));
    }
    assert forall|x: u64|
        #![trigger c.output(x)]
        #![trigger a.output(x)]
        a.output(x) is Some implies c.output(x) == a.output(x) by {
        assert(b.output(x) == a.output(x));
    }
    assert forall|x: u64| a.output(x) is Some implies #[trigger] c.given(x) == a.given(x) by {
        assert(b.output(x) == a.output(x) && b.given(x) == a.given(x));
    }
    assert forall|x: u64| x < a.next_number() && a.output(x) is None implies #[trigger] c.output(
        x,
    ) is None by {
        assert(b.output(x) is None);
    }
    assert(notes_read(a.notes(), c.notes())) by {
        assert forall|s: nat| #[trigger] c.notes().contains_key(s) == a.notes().contains_key(s) by {
            assert(b.notes().contains_key(s) == a.notes().contains_key(s));
        }
        assert forall|s: nat| a.notes().contains_key(s) implies ({
            let (o, n) = (a.notes()[s], #[trigger] c.notes()[s]);
            &&& n.record == o.record && n.req == o.req && n.place == o.place
            &&& o.read is Some ==> n == o
        }) by {
            assert(b.notes().contains_key(s) && b.notes()[s].record == a.notes()[s].record);
        }
    }
}

/// `observe` on `Ok`: it collected, then swept.
pub proof fn lemma_observed(a: Readouts, b: Readouts, c: Readouts, live: spec_fn(ReqId) -> bool)
    requires
        collected_more(a, b),
        swept(b, c, live),
    ensures
        observed(a, c, live),
{
    assert forall|x: u64| (#[trigger] c.output(x) matches Some(o) ==> live(o.note.req)) by {
        assert(c.output(x) == match b.output(x) {
            Some(o) => if live(o.note.req) {
                Some(o)
            } else {
                None
            },
            None => None,
        });
    }
    assert forall|x: u64|
        (#[trigger] a.output(x) matches Some(o) ==> live(o.note.req) ==> c.output(x) == a.output(
            x,
        )) by {
        assert(a.output(x) is Some ==> b.output(x) == a.output(x));
        assert(c.output(x) == match b.output(x) {
            Some(o) => if live(o.note.req) {
                Some(o)
            } else {
                None
            },
            None => None,
        });
    }
    assert forall|x: u64|
        (a.output(x) matches Some(o) ==> live(o.note.req) ==> #[trigger] c.given(x) == a.given(
            x,
        )) by {
        assert(a.output(x) is Some ==> b.output(x) == a.output(x) && b.given(x) == a.given(x));
        assert(c.given(x) == (b.given(x) && c.output(x) is Some));
    }
    assert forall|x: u64| x < a.next_number() && a.output(x) is None implies #[trigger] c.output(
        x,
    ) is None by {
        assert(b.output(x) is None);
        assert(c.output(x) == match b.output(x) {
            Some(o) => if live(o.note.req) {
                Some(o)
            } else {
                None
            },
            None => None,
        });
    }
}

// ---------------------------------------------------------------- The calls
/// **The bytes `b` are what the host read `x` returned in this session.** The token names the read
/// (its host, its index there, its occurrence and the slot), and the bytes are the ones that
/// the host's own list of work has at that index. The token alone does not say this: it
/// names no session, and two hosts may each have read for one occurrence.
#[verifier::opaque]
pub open spec fn read_here<B: Backend>(s: Sides<B>, x: LoggedHostRead, b: HostReadBytes) -> bool {
    &&& listed_read(s, x) && b@ == read_bytes(s, x)
    &&& b.of() == (ReadOf { host_id: s.hosts()[x.j as int].host(), n: x.n, at: x.at, src: x.src })
}

/// Control: the bytes of another host for the same occurrence are refused.
proof fn lemma_other_row_refused<B: Backend>(s: Sides<B>, x: LoggedHostRead, b: HostReadBytes)
    requires
        b.of().at == x.at && b.of().host_id != s.hosts()[x.j as int].host(),
    ensures
        !read_here(s, x, b),
{
    reveal(read_here);
}

/// Control: bytes other than those that this session's host has at that index are refused,
/// even if the token names the same read.
proof fn lemma_other_session_refused<B: Backend>(s: Sides<B>, x: LoggedHostRead, b: HostReadBytes)
    requires
        b.of() == (ReadOf { host_id: s.hosts()[x.j as int].host(), n: x.n, at: x.at, src: x.src }),
        b@ != read_bytes(s, x),
    ensures
        !read_here(s, x, b),
{
    reveal(read_here);
}

/// The `n` output rows that the plan puts at `f` in the bytes `b` of a host read, in words of kind
/// `w` (`emitted_from` asks for these).
// verus-lint: allow(bytes): what a host read brought back is bytes, and this is where they become rows
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn read_rows(b: Seq<u8>, f: OutputFact, w: WordKindData, n: nat) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(w),
        shape: seq![n, f.n as nat],
        bytes: b.subrange(f.at as int, f.at + n * f.n * f.width),
    }
}

/// The first `n` rows that the plan puts at `f` lie in the bytes `b`, each `len` bytes of words of
/// kind `w`.
// verus-lint: allow(bytes): the bytes a host read returned, as `read_rows` cuts them
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn rows_there(b: Seq<u8>, f: OutputFact, w: WordKindData, n: nat, len: nat) -> bool {
    &&& f.n > 0 && f.width == word_width(w.den()) && len == f.n * f.width && f.at + n * len
        <= b.len()
}

/// `r` is the output that `x` owes, with the values `t`.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn comes_as(x: OwedRead, t: TensorDataV, r: Readout) -> bool {
    r.note == x.note && r.invocation.0 == x.record && r.batch_index == x.batch_index && r.out@ == t
        && r.out@.wf()
}

/// `e` is the log entry of the output `x`, which the read of `back` returned: the value of node
/// `node` at `x`'s step.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn written_for(
    x: OwedRead,
    e: Emission,
    back: (HostReadBytes, OutputFact, WordKindData),
    node: GraphNodeId,
) -> bool {
    &&& e.value == (ValueId { step: StepId(x.note.step as nat), node }) && e.invocation == x.record
        && e.out.len() > 0
    &&& e.read == back.0.of().at && e.via == back.1.exit
}

/// The requests of the outputs `ids` that wait in `x`.
pub(crate) open spec fn reqs_of(x: Readouts, ids: Seq<u64>) -> Multiset<ReqId> {
    Seq::new(ids.len(), |i: int| x.output(ids[i])->0.note.req).to_multiset()
}

/// No number occurs twice.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn all_distinct(ids: Seq<u64>) -> bool {
    forall|i: int, j: int| 0 <= i < j < ids.len() ==> #[trigger] ids[i] != #[trigger] ids[j]
}

/// A reader sees no difference. The waiting outputs may be in another order, which means nothing.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn same_ready(old: Readouts, new: Readouts) -> bool {
    &&& new.collected() == old.collected() && new.flights() == old.flights() && new.owed()
        == old.owed()
    &&& new.emitted() == old.emitted() && new.notes() == old.notes() && new.next_number()
        == old.next_number()
    &&& forall|x: u64| #[trigger] new.output(x) == old.output(x)
    &&& forall|x: u64| #[trigger] new.given(x) == old.given(x)
    &&& forall|r: u64, p: nat| #[trigger] new.number_at_place(r, p) == old.number_at_place(r, p)
    &&& new.waits() == old.waits()
}

/// The calls of [`Readouts`]. The session proves every `requires` here; plain Rust calls none of
/// these functions.
pub trait ReadoutCalls: Sized {
    /// The state.
    spec fn readouts(&self) -> Readouts;

    /// No record is in flight: records `0..collected` were waited for and owe nothing. There are no
    /// outputs and no names, and no request waits.
    fn new(collected: u64) -> (r: Self)
        ensures
            readouts_holds(r.readouts()),
            r.readouts().collected() == collected && r.readouts().flights().len() == 0
                && r.readouts().owed().len() == 0,
            r.readouts().ready().len() == 0 && r.readouts().emitted().len() == 0
                && r.readouts().notes() == Map::<nat, OutNote>::empty(),
            r.readouts().next_record() == collected && r.readouts().next_number() == 0
                && r.readouts().waits() == Multiset::<ReqId>::empty(),
            forall|x: u64| #[trigger] r.readouts().output(x) is None,
            forall|x: u64, p: nat| #[trigger] r.readouts().number_at_place(x, p) is None,
    ;

    /// **Notes the record that was just submitted whole**: its plan (`None`: it only updates the
    /// block table), how many steps the run has with it, and its steps that emit, in the order of
    /// the batched requests, each with the batch index of its batched request. A record that was
    /// refused or failed half way is not noted.
    fn note(&mut self, plan: Option<usize>, ran: u64, reads: Vec<(StepNote, u32)>)
        requires
            readouts_holds(old(self).readouts()),
            old(self).readouts().next_record() < u64::MAX,
            forall|i: int|
                0 <= i < reads@.len() ==> !old(self).readouts().notes().contains_key(
                    (#[trigger] reads@[i]).0.step as nat,
                ),
            forall|i: int, j: int|
                0 <= i < j < reads@.len() ==> (#[trigger] reads@[i]).0.step != (
                #[trigger] reads@[j]).0.step,
        ensures
            readouts_holds(final(self).readouts()),
            ({
                let (a, b) = (old(self).readouts(), final(self).readouts());
                let new = b.owed().skip(a.owed().len() as int);
                &&& b.collected() == a.collected() && b.next_record() == a.next_record() + 1
                &&& b.flights() == a.flights().push(
                    InFlight { output_count: reads@.len() as usize, plan, steps_through: ran },
                )
                &&& a.owed().is_prefix_of(b.owed()) && new.len() == reads@.len()
                &&& forall|i: int|
                    0 <= i < new.len() ==> (#[trigger] new[i]) == (OwedRead {
                        record: a.next_record() as u64,
                        place: i as usize,
                        batch_index: reads@[i].1,
                        note: reads@[i].0,
                    })
                &&& b.waits() == a.waits().add(
                    owed_reqs(new),
                )
                // The older notes stay, and each new output's step has one.
                &&& forall|s: nat| #[trigger]
                    b.notes().contains_key(s) == (a.notes().contains_key(s) || exists|i: int|
                        0 <= i < reads@.len() && (#[trigger] reads@[i]).0.step == s)
                &&& forall|s: nat|
                    a.notes().contains_key(s) ==> #[trigger] b.notes()[s] == a.notes()[s]
                &&& b.emitted() == a.emitted() && b.next_number() == a.next_number() && b.ready()
                    == a.ready()
                &&& forall|x: u64| #[trigger] b.output(x) == a.output(x)
                &&& forall|x: u64| #[trigger] b.given(x) == a.given(x)
                &&& forall|r: u64, p: nat| #[trigger]
                    b.number_at_place(r, p) == a.number_at_place(r, p)
            }),
    ;

    /// **Takes in the outputs of the oldest record**, which has finished. `back`: what the one host
    /// read of its outputs returned (the token says which read), where the plan puts the output
    /// rows in it, and the kind of their words. `None`: the record owes nothing. `at`: the rule's
    /// output node, what the words mean, and the read's index in the path's list. `run`: the
    /// session's devices and hosts, and that entry of the list.
    ///
    /// Returns `false`, and changes nothing, exactly if the rows do not lie in the bytes
    /// (`rows_there`): there are too few bytes for the rows owed, a row has no words, or the plan's
    /// words have another width than their kind. The session then stops.
    fn collect<B: Backend>(
        &mut self,
        back: Option<(HostReadBytes, OutputFact, WordKindData)>,
        Ghost(at): Ghost<(GraphNodeId, CodecEnv, nat)>,
        Ghost(run): Ghost<(Sides<B>, LoggedHostRead)>,
    ) -> (ok: bool)
        requires
            readouts_holds(old(self).readouts()),
            old(self).readouts().flights().len() > 0,
            back is None <==> old(self).readouts().flights()[0].output_count == 0,
            back matches Some(x) ==> x.0.of().at == (EventRef {
                step: old(self).readouts().collected(),
                unit: x.1.unit as nat,
                local: 0,
            }),
            back matches Some(x) ==> read_here(run.0, run.1, x.0),
            old(self).readouts().next_number() + old(self).readouts().flights()[0].output_count
                <= u64::MAX,
        ensures
            readouts_holds(final(self).readouts()),
            !ok ==> final(self).readouts() == old(self).readouts(),
            !ok ==> (back matches Some(x) && !rows_there(
                x.0@,
                x.1,
                x.2,
                old(self).readouts().flights()[0].output_count as nat,
                (x.1.n * x.1.width) as nat,
            )),
            ok ==> collected_more(old(self).readouts(), final(self).readouts()),
            // The rows lie in the bytes, and the plan's words have the width of their kind.
            ok ==> (back matches Some(x) ==> rows_there(
                x.0@,
                x.1,
                x.2,
                old(self).readouts().flights()[0].output_count as nat,
                (x.1.n * x.1.width) as nat,
            )),
            ok ==> ({
                let (a, b) = (old(self).readouts(), final(self).readouts());
                let n = a.flights()[0].output_count as nat;
                let new = b.emitted().skip(a.emitted().len() as int);
                &&& b.collected() == a.collected() + 1 && b.owed() == a.owed().skip(n as int)
                &&& b.next_number() == a.next_number() + n && new.len()
                    == n
                // The new outputs wait after the older ones, in their order. The older records keep
                // their names, and this one has only the names of its outputs.
                &&& a.ready().is_prefix_of(b.ready()) && b.ready().len() == a.ready().len() + n
                &&& forall|i: int|
                    0 <= i < n ==> b.output((a.next_number() + i) as u64) == Some(
                        #[trigger] b.ready()[a.ready().len() + i],
                    )
                &&& forall|r: u64, p: nat|
                    r != a.collected() ==> #[trigger] b.number_at_place(r, p) == a.number_at_place(
                        r,
                        p,
                    )
                &&& forall|p: nat|
                    p >= n ==> #[trigger] b.number_at_place(a.collected() as u64, p) is None
                &&& back matches Some(x) ==> forall|i: int|
                    #![trigger new[i]]
                    0 <= i < n ==> {
                        let t = read_rows(x.0@, x.1, x.2, n);
                        &&& written_for(a.owed()[i], new[i], x, at.0) && t.row(i).meaning(at.1)
                            == Some(new[i].out)
                        &&& b.output((a.next_number() + i) as u64) matches Some(r) && comes_as(
                            a.owed()[i],
                            t.row(i),
                            r,
                        )
                        &&& b.number_at_place(a.collected() as u64, i as nat) == Some(
                            (a.next_number() + i) as u64,
                        )
                        &&& !b.given((a.next_number() + i) as u64)
                        &&& b.notes()[a.owed()[i].note.step as nat].read == Some(
                            (at.2, a.emitted().len() + i as nat),
                        )
                    }
            }),
    ;

    /// Drops the outputs that wait for requests that are over, and their names.
    fn sweep<S, W>(&mut self, emit: &Emitter<S, W>)
        requires
            readouts_holds(old(self).readouts()),
        ensures
            readouts_holds(final(self).readouts()),
            swept(
                old(self).readouts(),
                final(self).readouts(),
                |q: ReqId| emit.request_is_served(q),
            ),
    ;

    /// **The number of output `place` of invocation `invocation`.** This uses up the output's name,
    /// so it works once. Refused: a record that is not collected (`NotCompleted`), and a name that
    /// was used up, was dropped or never existed (`NotLive`).
    fn readback(&mut self, record: u64, place: u64) -> (r: Result<u64, CallRefusal>)
        requires
            readouts_holds(old(self).readouts()),
        ensures
            readouts_holds(final(self).readouts()),
            match r {
                Ok(n) => {
                    let (a, b) = (old(self).readouts(), final(self).readouts());
                    &&& a.number_at_place(record, place as nat) == Some(n) && b.number_at_place(
                        record,
                        place as nat,
                    ) is None
                    &&& b.output(n) matches Some(x) && x.invocation.0 == record
                    &&& b.collected() == a.collected() && b.flights() == a.flights() && b.owed()
                        == a.owed() && b.ready() == a.ready()
                    &&& b.emitted() == a.emitted() && b.notes() == a.notes() && b.next_number()
                        == a.next_number() && b.waits() == a.waits()
                    &&& forall|x: u64| #[trigger] b.output(x) == a.output(x)
                    &&& forall|x: u64| #[trigger] b.given(x) == (x == n || a.given(x))
                    &&& forall|k: u64, p: nat|
                        (k, p) != (record, place as nat) ==> #[trigger] b.number_at_place(k, p)
                            == a.number_at_place(k, p)
                },
                Err(why) => {
                    &&& final(self).readouts() == old(self).readouts() && old(
                        self,
                    ).readouts().number_at_place(record, place as nat) is None
                    &&& why == if record >= old(self).readouts().collected() {
                        CallRefusal::NotCompleted
                    } else {
                        CallRefusal::NotLive
                    }
                },
            },
    ;

    /// The waiting output with number `n`, if `readback` gave the number out, found by one lookup.
    /// An output that nobody asked for yet is not found.
    fn find(&self, n: u64) -> (r: Option<&Readout>)
        requires
            readouts_holds(self.readouts()),
        ensures
            match r {
                Some(x) => self.readouts().given(n) && self.readouts().output(n) == Some(*x),
                None => !self.readouts().given(n),
            },
    ;

    /// **Takes out the outputs `ids`, to deliver them.** Refused, with nothing changed, in this
    /// order: a repeated number (`OutputNamedTwice`), a number that names nothing or that
    /// `readback` did not give out (`NotLive`), an empty list (`Empty`), and outputs of two
    /// requests or records (`MixedOutputs`).
    fn take(&mut self, ids: &[u64]) -> (r: Result<FewOwned<Readout>, CallRefusal>)
        requires
            readouts_holds(old(self).readouts()),
        ensures
            readouts_holds(final(self).readouts()),
            ({
                let (a, b) = (old(self).readouts(), final(self).readouts());
                match r {
                    Ok(outs) => {
                        &&& ids@.len() > 0 && all_distinct(ids@) && outs@.len() == ids@.len()
                        &&& forall|i: int|
                            0 <= i < ids@.len() ==> a.given(#[trigger] ids@[i]) && a.output(ids@[i])
                                == Some(outs@[i])
                        &&& forall|x: u64| #[trigger]
                            b.given(x) == (a.given(x) && !ids@.contains(x))
                        &&& forall|r: u64, p: nat| #[trigger]
                            b.number_at_place(r, p) == a.number_at_place(r, p)
                        &&& forall|i: int|
                            0 <= i < outs@.len() ==> (#[trigger] outs@[i]).note.req
                                == outs@[0].note.req && outs@[i].invocation == outs@[0].invocation
                        &&& forall|x: u64| #[trigger]
                            b.output(x) == if ids@.contains(x) {
                                None
                            } else {
                                a.output(x)
                            }
                        &&& a.waits() == b.waits().add(ready_reqs(outs@))
                        &&& b.collected() == a.collected() && b.flights() == a.flights() && b.owed()
                            == a.owed()
                        &&& b.emitted() == a.emitted() && b.notes() == a.notes() && b.next_number()
                            == a.next_number()
                    },
                    Err(why) => {
                        &&& b == a
                        &&& why == if !all_distinct(ids@) {
                            CallRefusal::OutputNamedTwice
                        } else if exists|i: int|
                            0 <= i < ids@.len() && !a.given(#[trigger] ids@[i]) {
                            CallRefusal::NotLive
                        } else if ids@.len() == 0 {
                            CallRefusal::Empty
                        } else {
                            CallRefusal::MixedOutputs
                        }
                        &&& why is MixedOutputs ==> exists|i: int|
                            0 <= i < ids@.len() && ((a.output(#[trigger] ids@[i])->0).note.req != (
                            a.output(ids@[0])->0).note.req || (a.output(ids@[i])->0).invocation != (
                            a.output(ids@[0])->0).invocation)
                    },
                }
            }),
    ;

    /// Puts back what `take` took, after the delivery was refused. `was`: the state before `take`.
    fn put_back(&mut self, ids: &[u64], outs: FewOwned<Readout>, Ghost(was): Ghost<Readouts>)
        requires
            readouts_holds(old(self).readouts()) && readouts_holds(was),
            all_distinct(ids@) && outs@.len() == ids@.len(),
            forall|i: int|
                0 <= i < ids@.len() ==> was.given(#[trigger] ids@[i]) && was.output(ids@[i])
                    == Some(outs@[i]),
            forall|x: u64| #[trigger]
                old(self).readouts().given(x) == (was.given(x) && !ids@.contains(x)),
            forall|r: u64, p: nat| #[trigger]
                old(self).readouts().number_at_place(r, p) == was.number_at_place(r, p),
            forall|x: u64| #[trigger]
                old(self).readouts().output(x) == if ids@.contains(x) {
                    None
                } else {
                    was.output(x)
                },
            was.waits() == old(self).readouts().waits().add(ready_reqs(outs@)),
            old(self).readouts().collected() == was.collected() && old(self).readouts().flights()
                == was.flights() && old(self).readouts().owed() == was.owed(),
            old(self).readouts().emitted() == was.emitted() && old(self).readouts().notes()
                == was.notes(),
            old(self).readouts().next_number() == was.next_number(),
        ensures
            readouts_holds(final(self).readouts()),
            same_ready(was, final(self).readouts()),
    ;

    /// How many outputs the records in flight owe request `q`.
    fn owes(&self, q: &ReqId) -> (n: u64)
        requires
            readouts_holds(self.readouts()),
        ensures
            n == self.readouts().owes(*q),
    ;

    /// Whether request `q` waits for an output: one that a record in flight owes it, or one that
    /// was collected but not delivered. The second kind is searched for among all waiting outputs.
    fn waits_for(&self, q: &ReqId) -> (b: bool)
        requires
            readouts_holds(self.readouts()),
        ensures
            b == (self.readouts().waits().count(*q) > 0),
    ;

    /// The number of the first record that was not collected.
    fn collected(&self) -> (n: u64)
        ensures
            n == self.readouts().collected(),
    ;

    /// How many records are in flight.
    fn on_way(&self) -> (n: usize)
        ensures
            n == self.readouts().flights().len(),
    ;

    /// Record `i` of those in flight, oldest first.
    fn flight(&self, i: usize) -> (f: &InFlight)
        requires
            i < self.readouts().flights().len(),
        ensures
            *f == self.readouts().flights()[i as int],
    ;

    /// The number that the next output gets.
    fn next_number(&self) -> (n: u64)
        ensures
            n == self.readouts().next_number(),
    ;
}

/// An output that is not delivered yet, for a link that feeds it, and the most steps that its
/// request may have.
#[derive(Clone, Copy)]
pub struct ReadyFeed<'a> {
    /// The number of the request whose step the link continues. In a later run of a request, this
    /// is the later run's own number.
    pub req: u64,
    /// The output, once it is collected. `None`: only the GPU has it.
    pub out: Option<&'a Readout>,
    /// The most steps that the request may have: at most the rule's `max_steps` for it.
    pub most: u64,
}

/// `most` is at most the rule's `max_steps` for the request, which the lineage registered, and a
/// collected output is noted under the request's number, or under its client's (`Outputs::client`).
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn feed_matches_request<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    x: ReadyFeed<'_>,
) -> bool {
    let reqs = h.steps().requests().reqs;
    &&& reqs.contains_key(ReqId(x.req)) && x.most <= h.rule().max_steps(reqs[ReqId(x.req)].input)
    &&& x.out matches Some(o) ==> o.out@.wf() && o.note.req == h.outputs().client(ReqId(x.req))
}

/// **`EngineHandle::check_link` for a link that may feed an output before its delivery.** `ready`:
/// the output that the link names, if it waits for delivery or only the GPU has it. The link then
/// continues from it and from no delivered output. `None`: only delivered outputs count. A refusal
/// names the cause: `NotCompleted` if the output is of another request or step than the chain
/// parent's, `TokensDiffer` for other bytes, `OutOfRange` for a rule of a greater width or a chain
/// that would pass its limit.
pub(crate) trait ReadyLink<O: OpList, R: StepRule<O>> {
    /// The engine.
    spec fn engine(&self) -> EngineHandle<O, R>;

    /// Checks everything that linking `l` requires.
    fn check_link_from(&self, l: &StepsToLink<'_>, ready: Option<&ReadyFeed<'_>>) -> (r: Result<
        (),
        CallRefusal,
    >)
        requires
            self.engine().inv(),
            ready matches Some(x) ==> feed_matches_request(self.engine(), *x),
        ensures
            r is Ok ==> self.engine().available(*l)
                && self.engine().steps().inputs_continue_request(*l),
            r is Ok && l.take is Fed ==> match ready {
                Some(ReadyFeed { out: Some(o), .. }) => feeds_ready(self.engine(), *l, **o),
                Some(ReadyFeed { out: None, .. }) => self.engine().gpu_feed_ok(*l),
                None => self.engine().feed_ok(*l),
            },
    ;
}

} // verus!
