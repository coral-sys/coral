//! **What a wait shows**: a submission that finished is collected (`submission_collected`), a wait
//! or a read that failed stops the session (`lost`), and at the end the outputs of requests that
//! are over are dropped (`dropped`). A call of `observe` is these turns, one after another.
//!
//! | Lemma | Where | A false run that it refuses |
//! | --- | --- | --- |
//! | `lemma_back_quiet` | proved in `readouts_back` | a wait puts a record on the list |
//! | `lemma_back_state` | proved in `readouts_back` | a record is counted as collected before its last outbox was read |
//! | `lemma_back_emitted` | proved in `readouts_back` | the bytes of one row are written down under another row's step |
//! | `lemma_back_outputs` | proved in `readouts_back` | an output comes back under a request that its step is not of |
//! | `lemma_back_delivery` | proved in `clients` | a delivered output is written down no more |
//! | `lemma_lost_all` | proved in `readouts_run` | a read fails, and the update before its record counts as done, though nobody saw it finish |
//! | `lemma_dropped_all` | proved in `readouts_run` | an output of a request that is served is dropped |
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::requests::lemma_quiet_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::readouts_back::{
    lemma_back_emitted, lemma_back_outputs, lemma_back_quiet, lemma_back_state,
};
#[cfg(verus_keep_ghost)]
use super::super::proved::clients::lemma_back_delivery;
#[cfg(verus_keep_ghost)]
use super::super::has_run::lemma_has_run;
use super::super::*;
use super::quiet::*;
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::submit::run_later;
use coral_runtime_execution::session::backed::Returned;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::backed::fact_of_plan;
use coral_runtime_execution::session::control::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::apart_rows::pages_waited;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::listed_read;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::lasts_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::collect::{comes_as, notes_read, swept};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::counted::counts_seen;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::read_bytes;
use coral_spec::model::value::TensorDataV;
use coral_spec::serving::request::ReqId;
use coral_spec::model::graph::{StepId, ValueId};
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::Emission;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::tables_stay;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::stores_waited;
use vstd::prelude::*;

verus! {

/// **What came back of one submission**: how many records it had, and the outputs of its token
/// record. For each output it has what was written down, which host read of the path's list brought
/// it, and what the plan says of the bytes.
pub(crate) ghost struct CameBack {
    /// How many records the submission had.
    pub(crate) records: nat,
    /// The outputs, decoded.
    pub(crate) outs: Seq<TensorDataV>,
    /// What was written down of each.
    pub(crate) written: Seq<Emission>,
    /// The place of each output in the bytes that its read returned.
    pub(crate) at: Seq<Returned>,
}

/// **Output `i` was read as the plan says.** A read since the wait, which its host row logged
/// (`listed_read`), returned the bytes that hold the output (`read_bytes`), at the plan's read unit
/// and exit fact. What is written down is what the output's row decodes to.
pub(in crate::execution_state) open spec fn output_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    b: CameBack,
    i: int,
) -> bool {
    let (p1, owed, e, o) = (new.path.view(), old.reads.owed()[i], b.written[i], b.at[i]);
    exists|q: int|
        {
            let x = #[trigger] p1.lists.1[q];
            let bytes = read_bytes(p1.sides, x);
            &&& old.path.view().lists.1.len() <= q < p1.lists.1.len() && listed_read(p1.sides, x)
            &&& x.at == e.read && e.read.step == e.invocation && e.read.local == 0
            &&& e.invocation == owed.record && o.output_index == owed.place
            &&& e.value == (ValueId {
                step: StepId(owed.note.step as nat),
                node: old.links().output,
            })
            &&& fact_of_plan(w.sem.codecs, w.d, w.r, e.invocation as int, old.links().output, o)
                && o.output_fact.exit == e.via && o.output_fact.unit == e.read.unit
            &&& p1.sides.hosts()[x.j as int].host() == DeviceId(o.output_fact.host as nat)
            &&& 0 <= o.output_index < o.tensor.shape[0] && o.tensor.row(o.output_index).meaning(
                w.sem.codecs,
            ) == Some(e.out) && e.out.len() > 0
            &&& o.output_fact.at + o.tensor.bytes.len() <= bytes.len() && o.tensor.bytes
                == bytes.subrange(o.output_fact.at as int, o.output_fact.at + o.tensor.bytes.len())
            &&& b.outs[i].wf() && b.outs[i].meaning(w.sem.codecs) == Some(e.out)
            &&& old.path.view().opened.0.spec_plans()[w.r.invocations[e.invocation as int].plan as int].spec_output()
                == Some(o.output_fact)
        }
}

/// Output `i` of the list `owed` is output `place` of record `record`.
pub(crate) open spec fn owed_at(
    owed: Seq<coral_runtime_execution::session::readouts::notes::OwedRead>,
    i: int,
    record: u64,
    place: nat,
) -> bool {
    owed[i].record == record && owed[i].place == place
}

/// The engine was told that `collected` records were collected. The request slots' pages have what
/// they had, and only know of more records that are over.
pub(crate) open spec fn engine_learned_collected<O: OpList, R: StepRule<O>>(
    h0: EngineHandle<O, R>,
    h1: EngineHandle<O, R>,
    collected: nat,
) -> bool {
    &&& h1.steps() == h0.steps() && h1.outputs() == h0.outputs() && h1.rule() == h0.rule()
        && h1.chain_stores() == h0.chain_stores() && h1.issuer() == h0.issuer() && h1.name()
        == h0.name() && h1.states_name() == h0.states_name()
    &&& h1.taken() == h0.taken() && h1.finished_record_count() <= collected && pages_waited(
        h0.pages(),
        h1.pages(),
    ) && h1.names_stay(h0)
}

/// **Nothing that a record was looked up with has changed**: only more records are known to have
/// finished.
pub(crate) open spec fn engine_waited<O: OpList, R: StepRule<O>>(
    h0: EngineHandle<O, R>,
    h1: EngineHandle<O, R>,
) -> bool {
    &&& h1.steps() == h0.steps() && h1.outputs() == h0.outputs() && h1.rule() == h0.rule()
        && h1.chain_stores() == h0.chain_stores() && h1.issuer() == h0.issuer() && h1.name()
        == h0.name() && h1.states_name() == h0.states_name()
    &&& pages_waited(h0.pages(), h1.pages())
}

/// **Nothing that a record was made with has changed**: not what its batched requests were looked
/// up with (`engine_waited`), nor the path's plans, nor its block tables while the path goes on. A
/// wait that failed leaves no block tables.
pub(in crate::execution_state) open(in crate::execution_state) spec fn waited<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(a: ExecutionState<'a, P, L, R, F, B, K, W>, b: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    &&& engine_waited(a.handle, b.handle)
    &&& b.path.startup() == a.path.startup() && b.path.view().opened == a.path.view().opened
        && b.path.view().kept_sides() == a.path.view().kept_sides()
    &&& tables_stay(
        a.path.table(),
        b.path.table(),
    )
    // What the stores said that a record does in them still holds, and the next record has the
    // number that it had.
    &&& stores_waited(a.own, b.own) && b.path.view().next == a.path.view().next
}

/// **A submission was collected**: the path waited for it and read all its outboxes (`wait_oldest`,
/// `read`), the readouts took its outputs in (`Readouts::collect`, once a record), and the engine
/// was told how many records are over.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn submission_collected<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, b: CameBack) -> bool {
    let (p0, p1, x, y) = (t.old.path.view(), t.new.path.view(), t.old.reads, t.new.reads);
    let n = b.outs.len() as int;
    &&& t.old.fault is None && t.new == (ExecutionState {
        path: t.new.path,
        reads: y,
        handle: t.new.handle,
        own: t.new.own,
        ..t.old
    })
    // The library's stores were told that the records have ended.
    &&& own_quiet(t.old.own, t.new.own, (x.collected() as nat, y.collected() as nat))
        && stores_waited(t.old.own, t.new.own)
    // The path.
    &&& t.new.path.startup() == t.old.path.startup() && path_later(p0, p1) && path_state(
        p1,
        t.new.path.startup().served().d(),
    ) && t.new.path.inv()
    &&& tables_stay(t.old.path.table(), t.new.path.table())
    &&& p1.lists.0 == p0.lists.0 && p1.lists.2 == p0.lists.2 && p1.tables == p0.tables && p1.next
        == p0.next && p1.sides.live()
    &&& p0.landed.len() == 0 && p1.landed.len() == 0 && p0.in_flight.len() > 0 && p1.in_flight
        == p0.in_flight.drop_first()
    &&& p1.finished_records == x.collected() + b.records && b.records > 0 && (p1.in_flight.len()
        == 0 ==> p1.finished_records == p1.next)
    // The readouts.
    &&& readouts_holds(y) && n <= x.owed().len() && b.written.len() == n && b.at.len() == n
    &&& y.collected() == x.collected() + b.records && y.next_record() == x.next_record() && y.owed()
        == x.owed().skip(n)
    &&& forall|i: int|
        0 <= i < x.owed().len() ==> ((#[trigger] x.owed()[i]).record < y.collected() <==> i < n)
    &&& y.emitted() == x.emitted() + b.written && y.next_number() == x.next_number() + n
        && y.waits() == x.waits()
    &&& forall|i: int|
        0 <= i < n ==> #[trigger] output_read(t.old, t.new, t.w, b, i) && (y.output(
            (x.next_number() + i) as u64,
        ) matches Some(r) && comes_as(x.owed()[i], b.outs[i], r))
    &&& y.ready().len() == x.ready().len() + n && forall|i: int|
        0 <= i < x.ready().len() ==> #[trigger] y.ready()[i] == x.ready()[i]
    &&& forall|i: int|
        0 <= i < n ==> comes_as(x.owed()[i], b.outs[i], #[trigger] y.ready()[x.ready().len() + i])
    &&& forall|m: u64| #[trigger]
        x.output(m) is Some ==> y.output(m) == x.output(
            m,
        )
    // The outputs' names: the name of output `place` of a record stands for the output at that
    // place.
    &&& y.flights() == x.flights().skip(b.records as int) && forall|k: u64, p: nat|
        (#[trigger] y.number_at_place(k, p)) == if x.collected() <= k < y.collected() {
            if exists|i: int| 0 <= i < n && #[trigger] owed_at(x.owed(), i, k, p) {
                Some(
                    (x.next_number() + choose|i: int|
                        0 <= i < n && #[trigger] owed_at(x.owed(), i, k, p)) as u64,
                )
            } else {
                None
            }
        } else {
            x.number_at_place(k, p)
        }
        // The notes are of the same steps, each with the same record, request and place. A number
        // that named no output before the call names none after it, except the new ones.
    &&& notes_read(x.notes(), y.notes())
    &&& forall|m: u64| m < x.next_number() && x.output(m) is None ==> #[trigger] y.output(m) is None
    &&& forall|i: int|
        0 <= i < n ==> y.notes().contains_key((#[trigger] x.owed()[i]).note.step as nat)
            && y.notes()[x.owed()[i].note.step as nat].place
            == x.owed()[i].place
    // For each record that is over, the GPUs were seen to have decided alike.
    &&& forall|k: int|
        x.collected() <= k < y.collected() ==> #[trigger] counts_seen(
            t.new.session(),
            t.w,
            k,
        )
    // The engine (`note_collected`): the records that are over.
    &&& t.new.handle.inv() && engine_learned_collected(t.old.handle, t.new.handle, y.collected())
        && t.new.handle.broken() == t.old.handle.broken()
}

/// **The `c` oldest records in flight were collected, and owed nothing.** They are the updates of
/// the block table that go before a token record. Nothing else that a reader sees is different.
pub(crate) open spec fn empty_collected(x: Readouts, y: Readouts, c: nat) -> bool {
    &&& c <= x.flights().len() && y.flights() == x.flights().skip(c as int)
    &&& forall|j: int|
        0 <= j < c ==> (#[trigger] x.flights()[j]).output_count == 0 && x.flights()[j].plan is None
    &&& y.collected() == x.collected() + c && y.next_record() == x.next_record() && y.owed()
        == x.owed() && notes_read(x.notes(), y.notes())
    &&& y.emitted() == x.emitted() && y.next_number() == x.next_number() && y.waits() == x.waits()
        && y.ready() == x.ready()
    &&& forall|n: u64| #[trigger] y.output(n) == x.output(n)
    &&& forall|k: u64, p: nat| #[trigger] y.number_at_place(k, p) == x.number_at_place(k, p)
}

/// **The session was lost while it waited**, or was given up: it stopped, and it had no reason to
/// stop before. What the path had waited for and read stays on its lists, and no output came back.
/// `c`: how many records before the one that failed were collected all the same.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn lost<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    let (p0, p1, x, y) = (t.old.path.view(), t.new.path.view(), t.old.reads, t.new.reads);
    let c = (y.collected() - x.collected()) as nat;
    &&& t.old.fault is None && t.new.fault is Some
    &&& t.new == (ExecutionState {
        path: t.new.path,
        reads: y,
        handle: t.new.handle,
        fault: t.new.fault,
        ..t.old
    })
    &&& t.new.path.startup() == t.old.path.startup() && path_later(p0, p1) && path_state(
        p1,
        t.new.path.startup().served().d(),
    ) && t.new.path.inv()
    &&& tables_stay(t.old.path.table(), t.new.path.table())
    &&& p1.lists.0 == p0.lists.0 && p1.lists.2 == p0.lists.2 && p1.tables == p0.tables && p1.next
        == p0.next
    // A wait or a read that failed counts nothing as seen. The oldest submission is seen only if
    // every outbox of it was read and the session could not go on for another reason. Then its
    // token record is not collected, though the updates before it may be. If it is not seen, none
    // of them is collected, since a record that was collected and not seen could still be at work.
    &&& p1.finished_records == p0.finished_records || p0.in_flight.len() > 0 && p1.finished_records
        == lasts_of(p0.in_flight)[0] + 1
    &&& readouts_holds(y) && empty_collected(x, y, c) && (c > 0 ==> p0.in_flight.len() > 0
        && p1.finished_records == lasts_of(p0.in_flight)[0] + 1 && y.collected()
        < p1.finished_records)
    &&& t.new.handle.inv() && engine_learned_collected(t.old.handle, t.new.handle, y.collected())
        && t.new.handle.broken()
}

/// Control: a stop is refused if a record was collected that the path has not seen finished. Here
/// an update was counted, and the read of the token record after it failed.
proof fn lemma_unseen_collected_refused<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.old.reads.collected() < t.new.reads.collected(),
        t.new.path.view().finished_records <= t.new.reads.collected(),
    ensures
        !lost(t),
{
    reveal(lost);
}

/// **The outputs of requests that are over were dropped** (`Readouts::sweep`), and nothing else
/// changed that a clause reads.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn dropped<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    let emit = t.old.delivery.emitter();
    &&& t.new == (ExecutionState {
        reads: t.new.reads,
        ends: t.new.ends,
        late: t.new.late,
        passes: t.new.passes,
        ..t.old
    })
        && t.passes_kept()
    // The noted ends of requests that wait for no more output may be forgotten.
    &&& forall|i: int|
        0 <= i < t.new.ends@.len() ==> t.old.ends@.contains(#[trigger] t.new.ends@[i])
    &&& forall|i: int|
        0 <= i < t.old.ends@.len() && t.new.reads.waits().count(
            ReqId((#[trigger] t.old.ends@[i]).0),
        ) > 0 ==> t.new.ends@.contains(
            t.old.ends@[i],
        )
    // `swept` also says that the notes stay.
    &&& readouts_holds(t.new.reads) && swept(
        t.old.reads,
        t.new.reads,
        |q: ReqId| emit.request_is_served(q),
    ) && t.new.reads.next_record() == t.old.reads.next_record()
    &&& forall|i: int|
        0 <= i < t.new.reads.ready().len() ==> t.old.reads.ready().contains(
            #[trigger] t.new.reads.ready()[i],
        )
}

/// **Collecting a submission keeps the invariant.**
pub(in crate::execution_state) proof fn lemma_back_holds<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, b: CameBack)
    requires
        t.before(),
        submission_collected(t, b),
    ensures
        t.new.holds(),
        t.new.grew(&t.old),
{
    lemma_back_quiet::<P, L, R, F, B, K, W>(t, b);
    lemma_back_state::<P, L, R, F, B, K, W>(t, b);
    lemma_quiet_state::<P, L, R, F, B, K, W>(t);
    lemma_has_run(t.new);
    let w2 = choose|w2: Served| #[trigger] t.new.is_run(w2);
    let t2 = SessionTransition { w2, ..t };
    assert(quiet(t2) && quiet_beside(t2)) by {
        reveal(quiet);
        reveal(quiet_beside);
    }
    assert(submission_collected(t2, b) && t.old.reads.emitted().is_prefix_of(t.new.reads.emitted()))
        by {
        reveal(submission_collected);
        assert((t.old.reads.emitted() + b.written).subrange(0, t.old.reads.emitted().len() as int)
            =~= t.old.reads.emitted());
    }
    lemma_quiet_run::<P, L, R, F, B, K, W>(t2);
    lemma_back_emitted::<P, L, R, F, B, K, W>(t2, b);
    lemma_back_outputs::<P, L, R, F, B, K, W>(t2, b);
    lemma_back_delivery::<P, L, R, F, B, K, W>(t2, b);
    lemma_quiet_holds::<P, L, R, F, B, K, W>(t2);
}

} // verus!
