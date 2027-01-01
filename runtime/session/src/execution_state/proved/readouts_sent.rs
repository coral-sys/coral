//! **What a submission leaves of the outputs that are owed and of those written down.** The
//! statements are in `steps::submit`.
//!
//! The proofs never ask of which kind the token record is: `sent_notes` says how many outputs it
//! owes and which step each is of, in the same words for a batch and for a record of one request.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
use coral_runtime_execution::session::control::deliver::StepNote;
use coral_runtime_execution::session::control::OpList;
use coral_runtime_execution::session::opened_plans::PlanOpened;
#[cfg(verus_keep_ghost)]
use super::readouts_back::flight_fits;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::row_grew;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_hosts_later, lemma_later_parts, lemma_no_steps, lemma_submit_listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::{lemma_emitted_later, output_place};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::lemma_next_record;
use coral_runtime_execution::session::readouts::notes::InFlight;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{lemma_ran, listed_of, steps_ran};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::frame_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::lemma_linked_in_turn;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{records_extend, run_extends};
use coral_spec::model::graph::StepId;
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use super::passed::lemma_passed;
use vstd::prelude::*;

verus! {

/// The records of a submission on the path's list, from number `l0.len()` on: `u` runs of the block
/// table, which run no step and name only the load step, then the token record. After a failure the
/// last ones may be missing.
pub(super) open spec fn added(
    l0: Seq<SubmittedInvocation>,
    l1: Seq<SubmittedInvocation>,
    u: nat,
) -> bool {
    &&& l0.is_prefix_of(l1) && l1.len() <= l0.len() + u + 1
    &&& forall|i: int|
        l0.len() <= i < l1.len() && i < l0.len() + u ==> (#[trigger] l1[i]).steps == Seq::<
            StepId,
        >::empty() && l1[i].names == frame_names(Seq::empty(), StepId(0))
}

/// **The session that a submission starts from**: it had not stopped, so every linked step had run
/// and every record was noted.
proof fn lemma_sent_from<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        ({
            let (p, a) = (t.old.path.view(), t.old.handle.steps());
            &&& path_state(p, t.old.path.startup().served().d()) && a.inv() && t.old.ran()
                == a.step_graph().steps.len()
            &&& t.old.kinds@.len() == p.lists.2.len() && t.old.reads.next_record()
                == p.lists.2.len()
        }),
{
    let p = t.old.path.view();
    assert(t.old.fault is None) by {
        reveal(sent_links);
    }
    t.old.lemma_path_state_and_numbers();
    t.old.lemma_engine_right();
    t.old.lemma_caught_up();
    t.old.lemma_written_right();
    assert(t.old.handle.inv() && t.old.ran() == t.old.handle.steps().step_graph().steps.len()) by {
        reveal(engine_right);
        reveal(caught_up);
    }
    t.old.handle.lemma_steps();
    lemma_state(p, t.old.path.startup().served().d());
    assert(p.lists.0.len() == p.lists.2.len() && t.old.kinds@.len() == p.lists.2.len()) by {
        reveal(written_right);
    }
    assert(p.sides.live() && t.old.reads.next_record() == p.next) by {
        reveal(numbers_right);
    }
}

/// **The lists before and after**: what the calls' contracts say of the records, of their kinds and
/// of the steps that they run.
pub(super) proof fn lemma_sent_lists<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        ({
            let (p0, p1, a, b) = (
                t.old.path.view(),
                t.new.path.view(),
                t.old.handle.steps(),
                s.linked.steps(),
            );
            let (l0, l1, u) = (p0.lists.2, p1.lists.2, s.updates());
            let k = l0.len() + u as int;
            &&& t.new.path.startup() == t.old.path.startup() && t.new.links() == t.old.links()
            &&& path_later(p0, p1) && p1.opened == p0.opened && added(l0, l1, u) && listed_of(
                l0,
                l1,
                u,
                s.at.steps@.steps,
            )
            &&& l1.len() == k + 1 ==> l1[k].plan == s.at.plan && l1[k].steps == s.at.steps@.steps
                && l1[k].names == s.at.steps@.names
            &&& s.r is Ok ==> l1.len() == k + 1 && k < u64::MAX
            &&& t.old.reads.next_record() == l0.len() && t.old.kinds@.len() == l0.len()
            &&& t.new.kinds@ == (t.old.kinds@ + Seq::new(u, |i: int| SubmittedAs::Update).push(
                s.kind,
            )).take(l1.len() as int)
            &&& t.new.handle.steps() == b && a.inv() && b.inv() && b.schema() == a.schema()
                && a.step_graph().steps.is_prefix_of(b.step_graph().steps)
            &&& t.old.ran() == a.step_graph().steps.len() && t.new.ran() == steps_ran(l1)
                && t.new.ran() == if l1.len() == k + 1 {
                b.step_graph().steps.len()
            } else {
                a.step_graph().steps.len()
            }
        }),
{
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    let d = t.old.path.startup().served().d();
    let (a, b) = (t.old.handle.steps(), s.linked.steps());
    reveal(sent_path);
    reveal(sent_links);
    lemma_sent_from(t, s);
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    lemma_later_parts(p0, p1);
    lemma_no_steps();
    t.new.handle.lemma_steps();
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    assert(a.step_graph().steps.len() <= b.step_graph().steps.len());
    assert(s.at.steps@.steps.len() == b.step_graph().steps.len() - a.step_graph().steps.len()) by {
        reveal(sent_record);
    }
    lemma_ran(p0.lists.2, p1.lists.2, s.updates(), s.at.steps@.steps);
    reveal(sent_ghosts);
}

/// Up to any record of the block table, the steps that ran are those that ran before the
/// submission.
proof fn lemma_ran_between(
    l0: Seq<SubmittedInvocation>,
    l1: Seq<SubmittedInvocation>,
    u: nat,
    token: Seq<StepId>,
    n: int,
)
    requires
        listed_of(l0, l1, u, token),
        l0.len() <= n <= l0.len() + u,
        n <= l1.len(),
    ensures
        steps_ran(l1.take(n)) == steps_ran(l0),
{
    let m = l1.take(n);
    assert(listed_of(l0, m, u, token)) by {
        reveal(listed_of);
        assert(m.subrange(0, l0.len() as int) =~= l1.subrange(0, l0.len() as int));
        assert forall|i: int| l0.len() <= i < m.len() implies #[trigger] m[i] == l1[i] by {}
    }
    lemma_ran(l0, m, u, token);
}

/// **What is owed stays right under a longer list**: each clause is about a record that was there
/// before.
pub(super) proof fn lemma_owed_kept<U>(
    x: Readouts,
    kinds: (Seq<SubmittedAs>, Seq<SubmittedAs>),
    l: (Seq<SubmittedInvocation>, Seq<SubmittedInvocation>),
    opened: Seq<PlanOpened<U>>,
)
    requires
        owed_right(x, kinds.0, l.0, opened),
        kinds.0.is_prefix_of(kinds.1) && l.0.is_prefix_of(l.1),
    ensures
        owed_right(x, kinds.1, l.1, opened),
{
    reveal(owed_right);
    assert forall|k: int| 0 <= k < kinds.0.len() implies #[trigger] kinds.1[k] == kinds.0[k] by {
        assert(kinds.0[k] == kinds.1.subrange(0, kinds.0.len() as int)[k]);
    }
    assert forall|j: int| 0 <= j < x.flights().len() implies ({
        let (f, k) = (#[trigger] x.flights()[j], x.collected() + j);
        &&& k < kinds.1.len() && k < l.1.len() && l.1[k] == l.0[k]
        &&& steps_ran(l.1.take(k + 1)) == steps_ran(l.0.take(k + 1))
    }) by {
        let (f, k) = (x.flights()[j], x.collected() + j);
        assert(k < l.0.len());
        assert(l.0[k] == l.1.subrange(0, l.0.len() as int)[k]);
        assert(l.1.take(k + 1) =~= l.0.take(k + 1));
    }
}

/// **Each output that the token record owes is of the batched request that emits it**, and the
/// records of the table owe none. The names of the outputs that came back stay.
pub(in crate::execution_state) proof fn lemma_submit_owed<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        owed_right(
            t.new.reads,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
        places_named(t.new.reads),
        notes_ran(t.new.reads, t.new.ran()),
{
    lemma_sent_lists(t, s);
    let (a, b, u) = (t.old.reads, t.new.reads, s.updates());
    let (l0, l1, opened) = (
        t.old.path.view().lists.2,
        t.new.path.view().lists.2,
        t.new.path.view().opened.0.spec_plans(),
    );
    let (k0, k1) = (t.old.kinds@, t.new.kinds@);
    assert(owed_right(a, k0, l0, opened) && places_named(a) && notes_ran(a, t.old.ran())) by {
        reveal(ExecutionState::state_holds);
    }
    assert(k1.subrange(0, k0.len() as int) =~= k0);
    lemma_owed_kept(a, (k0, k1), (l0, l1), opened);
    if s.r is Ok {
        lemma_submit_owed_new(t, s);
        assert(places_named(b)) by {
            reveal(sent_notes);
            reveal(places_named);
        }
        assert(notes_ran(b, t.new.ran())) by {
            reveal(sent_notes);
            reveal(later_note);
            reveal(notes_ran);
        }
    } else {
        assert(b == a) by {
            reveal(sent_notes);
        }
        assert(notes_ran(b, t.new.ran())) by {
            reveal(notes_ran);
        }
    }
}

/// The records in flight after a submission: the older ones, those of the block table and the token
/// record. `s`: the number of block table records, the token record's plan, how many outputs it
/// owes, and the steps that it runs.
proof fn lemma_flights_more<U>(
    x: Readouts,
    new: Seq<InFlight>,
    kinds: Seq<SubmittedAs>,
    l: (Seq<SubmittedInvocation>, Seq<SubmittedInvocation>),
    opened: Seq<PlanOpened<U>>,
    s: (nat, usize, nat, Seq<StepId>),
)
    requires
        owed_right(x, kinds, l.1, opened),
        x.next_record() == l.0.len(),
        flights_more(x.flights(), new, (steps_ran(l.0), steps_ran(l.1)), s.0, s.1, s.2),
        listed_of(l.0, l.1, s.0, s.3),
        l.1.len() == l.0.len() + s.0 + 1 && kinds.len() == l.1.len(),
        forall|k: int| l.0.len() <= k < l.0.len() + s.0 ==> #[trigger] kinds[k] is Update,
        !(kinds.last() is Update) && l.1.last().plan == s.1,
        s.2 as int == if opened[s.1 as int].spec_plan_host_reads().len() > 0 {
            outputs_of(kinds.last())
        } else {
            0
        },
    ensures
        forall|j: int|
            0 <= j < new.len() ==> flight_fits(
                #[trigger] new[j],
                x.collected() + j,
                kinds,
                l.1,
                opened,
            ),
{
    let (old, n) = (x.flights(), x.flights().len() as int);
    lemma_next_record(x);
    reveal(flight_fits);
    assert forall|j: int| 0 <= j < new.len() implies flight_fits(
        #[trigger] new[j],
        x.collected() + j,
        kinds,
        l.1,
        opened,
    ) by {
        let k = x.collected() + j;
        if j < n {
            assert(old[j] == new.subrange(0, n)[j]);
            reveal(owed_right);
        } else if j < n + s.0 {
            lemma_ran_between(l.0, l.1, s.0, s.3, k + 1);
        } else {
            assert(new[j] == new.last() && k == l.1.len() - 1);
            assert(l.1.take(k + 1) =~= l.1);
        }
    }
}

/// `owed_right` holds with the outputs of record `at` added to the older ones, for the records that
/// are then in flight.
proof fn lemma_owed_more<U>(
    a: Readouts,
    b: Readouts,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
    at: nat,
    notes: Seq<(StepNote, u32)>,
)
    requires
        owed_right(a, kinds, records, opened),
        b.owed() == a.owed() + new_owed_outputs(at, notes) && notes.len() <= usize::MAX,
        at < kinds.len() && at < u64::MAX,
        forall|i: int|
            0 <= i < notes.len() ==> output_place(
                kinds[at as int],
                i,
                StepId((#[trigger] notes[i]).0.step as nat),
            ),
        forall|j: int|
            0 <= j < b.flights().len() ==> flight_fits(
                #[trigger] b.flights()[j],
                b.collected() + j,
                kinds,
                records,
                opened,
            ),
    ensures
        owed_right(b, kinds, records, opened),
{
    reveal(owed_right);
    reveal(flight_fits);
    assert forall|x: int| 0 <= x < b.owed().len() implies {
        let o = #[trigger] b.owed()[x];
        o.record < kinds.len() && output_place(
            kinds[o.record as int],
            o.place as int,
            StepId(o.note.step as nat),
        )
    } by {
        if x < a.owed().len() {
            assert(b.owed()[x] == a.owed()[x]);
        } else {
            let i = x - a.owed().len();
            assert(b.owed()[x] == new_owed_outputs(at, notes)[i] && output_place(
                kinds[at as int],
                i,
                StepId(notes[i].0.step as nat),
            ));
        }
    }
    assert forall|j: int| 0 <= j < b.flights().len() implies flight_fits(
        #[trigger] b.flights()[j],
        b.collected() + j,
        kinds,
        records,
        opened,
    ) by {}
}

/// What is owed once all records were submitted: what was owed before, and the token record's
/// outputs.
proof fn lemma_submit_owed_new<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
        s.r is Ok,
        owed_right(
            t.old.reads,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
    ensures
        owed_right(
            t.new.reads,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
{
    let (a, b, u) = (t.old.reads, t.new.reads, s.updates());
    let (l0, l1, opened) = (
        t.old.path.view().lists.2,
        t.new.path.view().lists.2,
        t.new.path.view().opened.0.spec_plans(),
    );
    let (kinds, at) = (t.new.kinds@, l0.len() + u as int);
    assert({
        &&& kinds.len() == at + 1 && kinds[at] == s.kind && forall|k: int|
            l0.len() <= k < at ==> #[trigger] kinds[k] is Update
        &&& t.old.reads.next_record() == l0.len() && listed_of(l0, l1, u, s.at.steps@.steps)
            && l1.len() == at + 1 && l1[at].plan == s.at.plan
        &&& t.new.path.view().opened == t.old.path.view().opened && at < u64::MAX && t.old.ran()
            == steps_ran(l0) && t.new.ran() == steps_ran(l1)
    }) by {
        lemma_sent_lists(t, s);
    }
    assert(s.kind is Tokens || s.kind is OneRequest) by {
        reveal(sent_record);
    }
    assert({
        &&& b.collected() == a.collected() && b.owed() == a.owed() + new_owed_outputs(
            at as nat,
            s.notes,
        )
        &&& flights_more(
            a.flights(),
            b.flights(),
            (t.old.ran(), t.new.ran()),
            u,
            s.at.plan,
            s.notes.len(),
        )
        &&& s.notes.len() == if opened[s.at.plan as int].spec_plan_host_reads().len() > 0 {
            outputs_of(s.kind)
        } else {
            0
        }
        &&& forall|i: int|
            0 <= i < s.notes.len() ==> output_place(
                s.kind,
                i,
                StepId((#[trigger] s.notes[i]).0.step as nat),
            )
    }) by {
        reveal(sent_notes);
    }
    lemma_flights_more(
        a,
        b.flights(),
        kinds,
        (l0, l1),
        opened,
        (u, s.at.plan, s.notes.len(), s.at.steps@.steps),
    );
    lemma_owed_more(a, b, kinds, l1, opened, at as nat, s.notes);
}

/// A submission writes no output down, and what was written down keeps its record under the longer
/// list.
pub(in crate::execution_state) proof fn lemma_submit_emitted<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
        run_later(t.w, t.w2),
    ensures
        emitted_right(t.new.session(), t.w2, t.new.reads.collected()),
{
    let (p0, p1, c) = (t.old.path.view(), t.new.path.view(), t.old.reads.collected());
    let (h, h2) = (t.old.session(), t.new.session());
    assert(emitted_right(h, t.w, c)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    assert(h2.links == h.links && h.lists.1.is_prefix_of(h2.lists.1) && h.kinds.is_prefix_of(
        h2.kinds,
    )) by {
        lemma_sent_lists(t, s);
        lemma_later_parts(p0, p1);
        assert(h2.kinds.subrange(0, h.kinds.len() as int) =~= h.kinds);
    }
    assert(h2.sides.hosts().len() == h.sides.hosts().len() && forall|j: int|
        0 <= j < h.sides.hosts().len() ==> #[trigger] row_grew(h.sides, h2.sides, j)) by {
        lemma_sent_lists(t, s);
        lemma_hosts_later(p0, p1);
    }
    assert(t.new.reads.collected() == c && h2.emitted == h.emitted) by {
        reveal(sent_notes);
    }
    reveal(run_later);
    reveal(run_extends);
    reveal(records_extend);
    assert(h2.opened == h.opened) by {
        lemma_sent_lists(t, s);
        lemma_later_parts(p0, p1);
    }
    lemma_emitted_later(h, h2, t.w, t.w2, c, c);
}

// ---------------------------------------------------------------- A pass
/// A pass writes no output down, and what was written down keeps its record under the list with the
/// pass at its end.
pub(in crate::execution_state) proof fn lemma_passed_emitted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.turned(),
        passed_out(t, s),
        run_later(t.w, t.w2),
    ensures
        emitted_right(t.new.session(), t.w2, t.new.reads.collected()),
{
    let (p0, p1, c) = (t.old.path.view(), t.new.path.view(), t.old.reads.collected());
    let (h, h2) = (t.old.session(), t.new.session());
    lemma_passed(t, s);
    assert(emitted_right(h, t.w, c)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    lemma_later_parts(p0, p1);
    lemma_hosts_later(p0, p1);
    reveal(passed_out);
    assert(h.kinds.is_prefix_of(h2.kinds)) by {
        assert(h2.kinds.subrange(0, h.kinds.len() as int) =~= h.kinds);
    }
    assert(h2.emitted == h.emitted);
    reveal(run_later);
    reveal(run_extends);
    reveal(records_extend);
    lemma_emitted_later(h, h2, t.w, t.w2, c, c);
}

} // verus!
