//! **The session after a wait that brought the outputs of one submission** (`lemma_back_quiet`,
//! `lemma_back_state`, `lemma_back_emitted` and `lemma_back_outputs`, as `steps` states them).
//!
//! The records and the steps stay the same, so only the readouts change. `n` outputs went from
//! those owed to those that wait for delivery. Each is written down under the step that it was owed
//! under, and each has a name for its place.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::tables_stay;
use super::super::clauses::*;
use super::super::steps::observe::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::run_later;
use super::super::*;
use coral_runtime_execution::session::backed::Returned;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::backed::fact_of_plan;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::candidates::readout_proved;
use coral_runtime_execution::session::control::deliver::Readout;
use coral_runtime_execution::session::control::OpList;
use coral_runtime_execution::session::opened_plans::PlanOpened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_hosts_later, lemma_later_parts};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::collect::comes_as;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::listed_read;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::{
    emitted_from, lemma_comes_back, lemma_emitted_later, noted, output_place, read_bytes,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::counted::{
    compared_right, counts_seen, lemma_seen_later,
};
use coral_runtime_execution::session::readouts::notes::{InFlight, OwedRead};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::{lemma_name_waits, lemma_next_record};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use super::stitched::{lemma_history_later, lemma_outputs_same, lemma_same_stitched};
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{emitted_at, records_extend, run_extends};
use coral_spec::model::graph::{StepId, ValueId};
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::written::SubmittedInvocation;
use vstd::prelude::*;

verus! {

/// **What the wait left alone**: everything but the path, the readouts and what the engine was
/// told, and of the engine its steps, outputs and rule.
proof fn lemma_back_same<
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
        submission_collected(t, b),
    ensures
        t.old.fault is None,
        t.new == (ExecutionState {
            path: t.new.path,
            reads: t.new.reads,
            handle: t.new.handle,
            own: t.new.own,
            ..t.old
        }),
        own_quiet(
            t.old.own,
            t.new.own,
            (t.old.reads.collected() as nat, t.new.reads.collected() as nat),
        ),
        t.new.path.startup() == t.old.path.startup() && path_later(
            t.old.path.view(),
            t.new.path.view(),
        ) && tables_stay(t.old.path.table(), t.new.path.table()),
        t.new.path.view().lists.0 == t.old.path.view().lists.0 && t.new.path.view().lists.2
            == t.old.path.view().lists.2,
        t.new.path.view().tables == t.old.path.view().tables && t.new.path.view().next
            == t.old.path.view().next,
        path_state(t.new.path.view(), t.new.path.startup().served().d()) && t.new.path.inv(),
        t.new.handle.inv() && engine_learned_collected(
            t.old.handle,
            t.new.handle,
            t.new.reads.collected(),
        ),
        t.new.handle.broken() == t.old.handle.broken(),
        t.new.reads.collected() == t.old.reads.collected() + b.records,
        t.new.reads.emitted() == t.old.reads.emitted() + b.written,
        t.new.links() == t.old.links() && t.new.ran() == t.old.ran() && t.new.runs == t.old.runs,
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    reveal(submission_collected);
}

/// Collecting submits nothing, and what was submitted or written down stays.
pub(in crate::execution_state) proof fn lemma_back_quiet<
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
        quiet(t),
        t.new.grew(&t.old),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, new) = (t.old, t.new);
    let p1 = new.path.view();
    lemma_back_same(t, b);
    assert(old.policy.inv(old.handle.name())) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    assert(reqs_later(old.handle.steps().requests(), new.handle.steps().requests())) by {
        reveal(reqs_later);
    }
    assert(new.handle.name() == old.handle.name());
    Emitter::lemma_extends_refl(&old.delivery.emitter());
    lemma_history_later(old.delivery.history());
    super::learned_kept::lemma_learned_same(t.old, t.new.handle.steps(), t.w);
    assert(quiet(t)) by {
        // The pages were only told of a wait: what the copies hold is as it was.
        reveal(coral_runtime_table_checks::request_cells::RequestSlotPages::same_but_completed);
        reveal(quiet);
        reveal(quiet_beside);
    }
    let (steps, wrote) = (old.handle.steps().step_graph().steps, old.reads.emitted());
    assert(steps.is_prefix_of(steps) && old.kinds@.is_prefix_of(old.kinds@)
        && old.delivery.history().is_prefix_of(old.delivery.history()));
    assert(wrote.is_prefix_of(new.reads.emitted())) by {
        assert((wrote + b.written).subrange(0, wrote.len() as int) =~= wrote);
    }
    assert(requests_kept(old.table@, old.table@)) by {
        reveal(requests_kept);
    }
    assert(took_later(old.took@, old.took@, old.ran())) by {
        reveal(took_later);
    }
}

// ---------------------------------------------------------------- The state
/// Both count the same records: all that was collected was seen finished.
proof fn lemma_back_numbers<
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
        numbers_right(t.new.reads, t.new.path.view(), t.new.fault is Some),
{
    lemma_back_same(t, b);
    lemma_state(t.new.path.view(), t.new.path.startup().served().d());
    assert(numbers_right(t.old.reads, t.old.path.view(), false)) by {
        reveal(ExecutionState::state_holds);
    }
    reveal(numbers_right);
    reveal(submission_collected);
}

/// **Each output that came back has the name of its place**, and the older names stand for the same
/// outputs.
proof fn lemma_back_names<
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
        places_named(t.old.reads),
        submission_collected(t, b),
    ensures
        places_named(t.new.reads),
{
    let (x, y) = (t.old.reads, t.new.reads);
    reveal(submission_collected);
    reveal(places_named);
    assert forall|k: u64, p: nat| (#[trigger] y.number_at_place(k, p)) is Some implies {
        let n = y.number_at_place(k, p)->0;
        &&& y.output(n) matches Some(o) && o.invocation.0 == k
        &&& y.notes().contains_key(y.output(n)->0.note.step as nat) && y.notes()[y.output(
            n,
        )->0.note.step as nat].place == p
    } by {
        let n = y.number_at_place(k, p)->0;
        if x.collected() <= k < y.collected() {
            let i = choose|i: int| 0 <= i < b.outs.len() && #[trigger] owed_at(x.owed(), i, k, p);
            assert(owed_at(x.owed(), i, k, p) && n == (x.next_number() + i) as u64);
            assert(output_read(t.old, t.new, t.w, b, i));
            assert(comes_as(x.owed()[i], b.outs[i], y.output(n)->0));
        } else {
            assert(x.number_at_place(k, p) == Some(n));
            assert(x.output(n) is Some && y.output(n) == x.output(n));
            let s = x.output(n)->0.note.step as nat;
            assert(y.notes().contains_key(s) == x.notes().contains_key(s));
        }
    }
}

/// What `owed_right` says of one owed output.
#[verifier::opaque]
spec fn owed_fits(o: OwedRead, kinds: Seq<SubmittedAs>) -> bool {
    o.record < kinds.len() && output_place(
        kinds[o.record as int],
        o.place as int,
        StepId(o.note.step as nat),
    )
}

/// What `owed_right` says of record `k`, which is in flight as `f`.
#[verifier::opaque]
pub(super) open spec fn flight_fits<U>(
    f: InFlight,
    k: int,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
) -> bool {
    &&& k < kinds.len() && k < records.len()
    &&& f.output_count as int == if opened[records[k].plan as int].spec_plan_host_reads().len()
        > 0 {
        outputs_of(kinds[k])
    } else {
        0
    }
    &&& f.steps_through as nat == steps_ran(records.take(k + 1))
    &&& match f.plan {
        Some(p) => p as nat == records[k].plan && !(kinds[k] is Update),
        None => kinds[k] is Update,
    }
}

/// What `owed_right` says of owed output `i`.
proof fn lemma_owed_one<U>(
    x: Readouts,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
    i: int,
)
    requires
        owed_right(x, kinds, records, opened),
        0 <= i < x.owed().len(),
    ensures
        owed_fits(x.owed()[i], kinds),
{
    reveal(owed_right);
    reveal(owed_fits);
}

/// What `owed_right` says of the `j`-th record in flight.
proof fn lemma_flight_one<U>(
    x: Readouts,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
    j: int,
)
    requires
        owed_right(x, kinds, records, opened),
        0 <= j < x.flights().len(),
    ensures
        flight_fits(x.flights()[j], x.collected() + j, kinds, records, opened),
{
    reveal(owed_right);
    reveal(flight_fits);
}

/// `owed_right` follows from what holds of each owed output and each record in flight.
proof fn lemma_owed_all<U>(
    x: Readouts,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
)
    requires
        forall|i: int| 0 <= i < x.owed().len() ==> owed_fits(#[trigger] x.owed()[i], kinds),
        forall|j: int|
            0 <= j < x.flights().len() ==> flight_fits(
                #[trigger] x.flights()[j],
                x.collected() + j,
                kinds,
                records,
                opened,
            ),
    ensures
        owed_right(x, kinds, records, opened),
{
    reveal(owed_right);
    reveal(owed_fits);
    reveal(flight_fits);
}

/// `owed_right` stays when the first `c` records in flight and the first `n` owed outputs are taken
/// away: each of the others is what it was.
proof fn lemma_owed_skip<U>(
    x: Readouts,
    y: Readouts,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
    n: int,
    c: int,
)
    requires
        owed_right(x, kinds, records, opened),
        0 <= n <= x.owed().len() && y.owed() == x.owed().skip(n),
        0 <= c <= x.flights().len() && y.flights() == x.flights().skip(c),
        y.collected() == x.collected() + c,
    ensures
        owed_right(y, kinds, records, opened),
{
    assert forall|i: int| 0 <= i < y.owed().len() implies owed_fits(
        #[trigger] y.owed()[i],
        kinds,
    ) by {
        assert(y.owed()[i] == x.owed()[i + n]);
        lemma_owed_one(x, kinds, records, opened, i + n);
    }
    assert forall|j: int| 0 <= j < y.flights().len() implies flight_fits(
        #[trigger] y.flights()[j],
        y.collected() + j,
        kinds,
        records,
        opened,
    ) by {
        assert(y.flights()[j] == x.flights()[j + c]);
        assert(y.collected() + j == x.collected() + (j + c));
        lemma_flight_one(x, kinds, records, opened, j + c);
    }
    lemma_owed_all(y, kinds, records, opened);
}

/// After the wait, the records in flight are the old ones without those collected, and owe what
/// they owed.
proof fn lemma_back_owed<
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
        owed_right(
            t.old.reads,
            t.old.kinds@,
            t.old.path.view().lists.2,
            t.old.path.view().opened.0.spec_plans(),
        ),
        submission_collected(t, b),
    ensures
        owed_right(
            t.new.reads,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
{
    let (x, y, n) = (t.old.reads, t.new.reads, b.outs.len() as int);
    lemma_back_same(t, b);
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    lemma_next_record(x);
    lemma_next_record(y);
    assert(n <= x.owed().len() && y.owed() == x.owed().skip(n) && y.flights() == x.flights().skip(
        b.records as int,
    ) && y.next_record() == x.next_record()) by {
        reveal(submission_collected);
    }
    lemma_owed_skip(
        x,
        y,
        t.old.kinds@,
        t.old.path.view().lists.2,
        t.old.path.view().opened.0.spec_plans(),
        n,
        b.records as int,
    );
}

/// **The readouts and the path count the same records**, the engine knows which steps have
/// finished, and every place stays held: an output that came back waits under a new number.
pub(in crate::execution_state) proof fn lemma_back_state<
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
        own_state(t.new),
{
    let (old, new) = (t.old, t.new);
    let emit = old.delivery.emitter();
    lemma_back_same(t, b);
    assert(own_state(old)) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_back_numbers(t, b);
    lemma_back_names(t, b);
    lemma_back_owed(t, b);
    assert(readouts_holds(new.reads) && new.reads.waits() == old.reads.waits()) by {
        reveal(submission_collected);
    }
    assert(notes_ran(new.reads, new.ran())) by {
        reveal(submission_collected);
        reveal(notes_ran);
    }
    assert(watermark_right(new.handle, new.reads.collected(), false)) by {
        reveal(watermark_right);
    }
    assert(queue_right(new.intake, emit, new.handle, new.path.startup().spec_rule_index())) by {
        reveal(queue_right);
    }
    assert(requests_admitted(emit, new.handle, new.later())) by {
        reveal(requests_admitted);
    }
    assert(gave_right(new.gave@, new.reads, new.handle)) by {
        reveal(submission_collected);
        reveal(gave_right);
    }
}

// ---------------------------------------------------------------- Of a run
/// **Output `i` came out of the host read that brought it**, under the step of its own batched
/// request: the step that the record's batch has at the output's place.
proof fn lemma_read_from<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, b: CameBack, i: int)
    requires
        output_read(t.old, t.new, t.w, b, i),
        owed_right(
            t.old.reads,
            t.old.kinds@,
            t.old.path.view().lists.2,
            t.old.path.view().opened.0.spec_plans(),
        ),
        0 <= i < t.old.reads.owed().len(),
        t.old.kinds@.len() == t.w.r.invocations.len(),
        t.new.kinds == t.old.kinds && t.new.links() == t.old.links() && t.new.path.view().opened
            == t.old.path.view().opened,
        t.w2.d == t.w.d && t.w2.sem == t.w.sem && records_extend(
            t.w.r.invocations,
            t.w2.r.invocations,
        ),
    ensures
        exists|q: int, o: Returned| emitted_from(t.new.session(), t.w2, b.written[i], q, o),
{
    let (p1, owed, e, o) = (t.new.path.view(), t.old.reads.owed()[i], b.written[i], b.at[i]);
    let s = t.new.session();
    let node = t.old.links().output;
    let q = choose|q: int|
        {
            let x = #[trigger] p1.lists.1[q];
            let bytes = read_bytes(p1.sides, x);
            &&& t.old.path.view().lists.1.len() <= q < p1.lists.1.len() && listed_read(p1.sides, x)
            &&& x.at == e.read && e.read.step == e.invocation && e.read.local == 0
            &&& e.invocation == owed.record && o.output_index == owed.place
            &&& e.value == (ValueId { step: StepId(owed.note.step as nat), node })
            &&& fact_of_plan(t.w.sem.codecs, t.w.d, t.w.r, e.invocation as int, node, o)
                && o.output_fact.exit == e.via && o.output_fact.unit == e.read.unit
            &&& p1.sides.hosts()[x.j as int].host() == DeviceId(o.output_fact.host as nat)
            &&& 0 <= o.output_index < o.tensor.shape[0] && o.tensor.row(o.output_index).meaning(
                t.w.sem.codecs,
            ) == Some(e.out) && e.out.len() > 0
            &&& o.output_fact.at + o.tensor.bytes.len() <= bytes.len() && o.tensor.bytes
                == bytes.subrange(o.output_fact.at as int, o.output_fact.at + o.tensor.bytes.len())
            &&& b.outs[i].wf() && b.outs[i].meaning(t.w.sem.codecs) == Some(e.out)
            &&& t.old.path.view().opened.0.spec_plans()[t.w.r.invocations[e.invocation as int].plan as int].spec_output()
                == Some(o.output_fact)
        };
    reveal(owed_right);
    reveal(records_extend);
    assert(t.w2.r.invocations[e.invocation as int].plan
        == t.w.r.invocations[e.invocation as int].plan);
    assert(output_place(s.kinds[e.invocation as int], o.output_index, e.value.step));
    assert(emitted_from(s, t.w2, e, q, o)) by {
        reveal(emitted_from);
    }
}

/// **What was written down before the wait** came out of host reads that the list still has, with
/// the same bytes.
proof fn lemma_back_older<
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
        emitted_right(t.old.session(), t.w, t.old.reads.collected()),
        submission_collected(t, b),
        t.new.reads.collected() <= t.w.r.invocations.len(),
        t.w2.d == t.w.d && t.w2.sem == t.w.sem && records_extend(
            t.w.r.invocations,
            t.w2.r.invocations,
        ),
    ensures
        emitted_right(
            SessionParts { emitted: t.old.reads.emitted(), ..t.new.session() },
            t.w2,
            t.new.reads.collected(),
        ),
{
    let (p0, p1, s0) = (t.old.path.view(), t.new.path.view(), t.old.session());
    let mid = SessionParts { emitted: t.old.reads.emitted(), ..t.new.session() };
    lemma_back_same(t, b);
    lemma_later_parts(p0, p1);
    lemma_hosts_later(p0, p1);
    reveal(records_extend);
    assert(s0.kinds.is_prefix_of(mid.kinds));
    // The records that the wait collected, whose counts were seen.
    assert forall|k: int|
        t.old.reads.collected() <= k < t.new.reads.collected() implies #[trigger] counts_seen(
        mid,
        t.w2,
        k,
    ) by {
        assert(counts_seen(t.new.session(), t.w, k)) by {
            reveal(submission_collected);
        }
        lemma_seen_later(t.new.session(), mid, t.w, t.w2, k);
    }
    lemma_emitted_later(s0, mid, t.w, t.w2, t.old.reads.collected(), t.new.reads.collected());
}

/// **What was written down came out of the host reads** (`lemma_emitted_more`, once for each
/// output), each under the step of its own batched request (`owed_right`).
pub(in crate::execution_state) proof fn lemma_back_emitted<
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
        t.turned(),
        submission_collected(t, b),
        same_steps_run(t.w, t.w2),
        run_later(t.w, t.w2),
    ensures
        emitted_right(t.new.session(), t.w2, t.new.reads.collected()),
{
    let (old, new, w, w2) = (t.old, t.new, t.w, t.w2);
    let (p0, x, y) = (old.path.view(), old.reads, new.reads);
    let (s0, s1, n) = (old.session(), new.session(), b.written.len() as int);
    lemma_back_same(t, b);
    assert(emitted_right(s0, w, x.collected()) && path_holds(p0, w.d, w.r)) by {
        assert(old.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    assert(owed_right(x, old.kinds@, p0.lists.2, p0.opened.0.spec_plans()) && old.kinds@.len()
        == p0.lists.2.len()) by {
        reveal(ExecutionState::state_holds);
        reveal(written_right);
    }
    lemma_path(p0, w.d, w.r);
    lemma_records_are(p0.lists.2, w.r);
    assert(w2.d == w.d && w2.sem == w.sem && records_extend(w.r.invocations, w2.r.invocations)) by {
        reveal(run_later);
        reveal(run_extends);
    }
    lemma_later_parts(p0, new.path.view());
    // The older outputs, in the session with the longer lists.
    let mid = SessionParts { emitted: s0.emitted, ..s1 };
    assert(y.collected() <= w.r.invocations.len()) by {
        // The last record that was collected was in flight, so it is on the list.
        assert(readouts_holds(x) && readouts_holds(y) && y.next_record() == x.next_record()
            && y.collected() == x.collected() + b.records && b.records > 0) by {
            reveal(ExecutionState::state_holds);
            reveal(submission_collected);
        }
        lemma_next_record(x);
        lemma_next_record(y);
        assert(b.records <= x.flights().len());
        let last = x.flights()[b.records - 1];
        assert(y.collected() - 1 < old.kinds@.len()) by {
            reveal(owed_right);
        }
    }
    lemma_back_older(t, b);
    // The new outputs.
    assert(n <= x.owed().len() && b.outs.len() == n) by {
        reveal(submission_collected);
    }
    assert forall|i: int| 0 <= i < n implies (#[trigger] b.written[i]).invocation < y.collected()
        && exists|q: int, o: Returned| emitted_from(s1, w2, b.written[i], q, o) by {
        assert(output_read(old, new, w, b, i) && x.owed()[i].record < y.collected()) by {
            reveal(submission_collected);
        }
        lemma_read_from(t, b, i);
    }
    reveal(emitted_right);
    reveal(compared_right);
    assert forall|k: int| 0 <= k < y.collected() implies #[trigger] counts_seen(s1, w2, k) by {
        assert(counts_seen(mid, w2, k));
        lemma_seen_later(mid, s1, w2, w2, k);
    }
    assert forall|i: int| 0 <= i < s1.emitted.len() implies (#[trigger] s1.emitted[i]).invocation
        < y.collected() && exists|q: int, o: Returned|
        emitted_from(s1, w2, s1.emitted[i], q, o) by {
        if i < s0.emitted.len() {
            assert(s1.emitted[i] == mid.emitted[i]);
            let (q, o) = choose|q: int, o: Returned| emitted_from(mid, w2, mid.emitted[i], q, o);
            assert(emitted_from(s1, w2, s1.emitted[i], q, o)) by {
                reveal(emitted_from);
            }
        } else {
            assert(s1.emitted[i] == b.written[i - s0.emitted.len()]);
        }
    }
}

/// Output `i` is written down in the run under its record and its step, as the value that `r`
/// holds.
proof fn lemma_read_written<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, b: CameBack, i: int, r: Readout)
    requires
        output_read(t.old, t.new, t.w, b, i) && comes_as(t.old.reads.owed()[i], b.outs[i], r),
        0 <= i < b.written.len(),
        t.w2.sem == t.w.sem && t.w2.r.emitted == t.old.reads.emitted() + b.written,
    ensures
        emitted_at(
            t.w2.sem,
            t.w2.r,
            r.invocation.0 as nat,
            StepId(r.note.step as nat),
            t.old.links().output,
            r.out@,
        ),
{
    reveal(emitted_at);
    assert(t.w2.r.emitted[t.old.reads.emitted().len() + i] == b.written[i]);
}

/// Each output that came back is of the step it was noted for (`lemma_comes_back`).
pub(in crate::execution_state) proof fn lemma_back_outputs<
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
        t.turned(),
        submission_collected(t, b),
        same_steps_run(t.w, t.w2),
        run_later(t.w, t.w2),
    ensures
        outputs_right(t.new.reads, t.seen()),
{
    let (old, new, w, w2) = (t.old, t.new, t.w, t.w2);
    let (x, y, n) = (old.reads, new.reads, b.outs.len() as int);
    let v = SeenOutputs {
        served: old.stitched(w),
        links: old.links(),
        schema: old.handle.steps().schema(),
    };
    let v2 = t.seen();
    lemma_back_same(t, b);
    assert(outputs_right(x, v)) by {
        assert(old.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    lemma_same_stitched::<P, L, R, F, B, K, W>(t, w2);
    lemma_outputs_same(x, v, v2.served);
    assert(outputs_right(x, v2));
    assert(w2.r.emitted == x.emitted() + b.written) by {
        reveal(ExecutionState::is_run);
    }
    reveal(outputs_right);
    assert(y.owed() == x.owed().skip(n) && n <= x.owed().len() && b.written.len() == n
        && y.ready().len() == x.ready().len() + n) by {
        reveal(submission_collected);
    }
    assert forall|k: int| 0 <= k < y.owed().len() implies noted(
        v2,
        (#[trigger] y.owed()[k]).note,
        y.owed()[k].record as nat,
    ) by {
        assert(y.owed()[k] == x.owed()[k + n]);
    }
    assert forall|i: int| 0 <= i < y.ready().len() implies readout_proved(
        v2,
        #[trigger] y.ready()[i],
    ) by {
        if i < x.ready().len() {
            assert(y.ready()[i] == x.ready()[i]) by {
                reveal(submission_collected);
            }
        } else {
            let j = i - x.ready().len();
            let r = y.ready()[i];
            assert(output_read(old, new, w, b, j) && comes_as(
                x.owed()[j],
                b.outs[j],
                y.ready()[x.ready().len() + j],
            )) by {
                reveal(submission_collected);
            }
            assert(w2.sem == w.sem) by {
                reveal(same_steps_run);
            }
            lemma_read_written(t, b, j, r);
            assert(v2.served.r.emitted == w2.r.emitted && v2.served.sem == w2.sem && v2.links.output
                == old.links().output);
            assert(emitted_at(
                v2.served.sem,
                v2.served.r,
                r.invocation.0 as nat,
                StepId(r.note.step as nat),
                v2.links.output,
                r.out@,
            )) by {
                reveal(emitted_at);
                let i = choose|i: int|
                    0 <= i < w2.r.emitted.len() && (#[trigger] w2.r.emitted[i]).invocation
                        == r.invocation.0 && w2.r.emitted[i].value == (ValueId {
                        step: StepId(r.note.step as nat),
                        node: old.links().output,
                    }) && r.out@.meaning(w2.sem.codecs) == Some(w2.r.emitted[i].out);
                assert(v2.served.r.emitted[i] == w2.r.emitted[i]);
            }
            assert(noted(v2, x.owed()[j].note, x.owed()[j].record as nat));
            lemma_comes_back(v2, r);
        }
    }
}

} // verus!
