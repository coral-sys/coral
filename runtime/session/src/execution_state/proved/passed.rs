//! **What a pass leaves of the session's state** (`lemma_passed_state`): every clause that names no
//! run. The statements about the turn are in `steps::propose`. The list has one record more. That
//! record runs no step, takes no cell, uses no buffer part, keeps no output on the GPU and owes
//! nobody one.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::quiet::engine_same;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use super::super::preempt::{may_resume, runs_right, delivered_matches_outputs};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::feeds_kept::lemma_feed_goes_on;
#[cfg(verus_keep_ghost)]
use super::feeds_kept::lemma_steps_listed;
#[cfg(verus_keep_ghost)]
use super::{copies_kept::lemma_passed_copies, pages_came::lemma_came_chain};
#[cfg(verus_keep_ghost)]
use super::kept_outputs::{lemma_pass_keeps_none, lemma_update_keeps_none};
#[cfg(verus_keep_ghost)]
use super::{request_buffers::lemma_record_follows, pass_names::lemma_rows_go_on};
#[cfg(verus_keep_ghost)]
use super::written::{goes_on, lemma_note_goes_on, lemma_record_goes_on, lemma_update_goes_on};
#[cfg(verus_keep_ghost)]
use super::super::last_picks::lemma_kept_after;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    admission::answer::terms_of,
    prefix_cache::transfers::{copy_was_restored, took::lemma_list_longer},
};
use coral_runtime_execution::session::control::{
    prefix_cache::transfers::RestoreContents, EngineHandle, OpList,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_later_parts, lemma_no_steps};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::tables_later;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::frame_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::SpecUnitWords;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{
    states::{lemma_states_stay, state_cells},
    states_seen::{lemma_stamps_twice, stamps_rise, units_since},
    states_stamped::{
        lemma_restore_names_no_unit, lemma_untouched_names_no_unit, lemma_stamped_on,
        lemma_stamped_silent,
    },
    RequestSlotPages,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{restores_one_state, RestoredStateAt};
#[cfg(verus_keep_ghost)]
use super::super::own_state_restored::{lemma_state_restored, lemma_units_now};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::submit::{copy::lemma_copy_listed, pass::lemma_pass_listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::PlanOpened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::lemma_next_record;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{lemma_ran, listed_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use super::super::has_run::lemma_has_run;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::run_later;
#[cfg(verus_keep_ghost)]
use super::{
    clients::lemma_passed_delivery,
    host::lemma_passed_sources,
    names_sent::lemma_passed_names,
    path::lemma_path_of_run,
    readouts_noted::lemma_passed_outputs,
    readouts_sent::{lemma_owed_kept, lemma_passed_emitted},
    records_sent::lemma_passed_records,
    requests::lemma_passed_requests,
    slots::lemma_slots_of_run,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_runs_later;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{run_extends, same_inputs};
use vstd::prelude::*;

verus! {

/// What holds of a session that goes on, before a pass: the numbers of its path, its readouts and
/// its engine.
proof fn lemma_before_pass<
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
        t.before() && t.old.fault is None,
    ensures
        ({
            let (p0, d) = (t.old.path.view(), t.old.path.startup().served().d());
            &&& path_state(p0, d) && p0.sides.live() && t.old.kinds@.len() == p0.lists.2.len()
            &&& 1 <= t.old.reads.collected() <= p0.next && t.old.reads.next_record() == p0.next
            &&& t.old.handle.inv() && t.old.handle.steps().inv() && t.old.ran()
                == t.old.handle.steps().step_graph().steps.len() && t.old.handle.taken().len()
                <= p0.next
        }),
{
    let (p0, d) = (t.old.path.view(), t.old.path.startup().served().d());
    assert(path_state(p0, d) && numbers_right(t.old.reads, p0, false) && written_right(
        t.old.written(),
    ) && caught_up(t.old.handle, t.old.ran(), p0.next) && t.old.handle.inv()) by {
        t.old.lemma_path_state_and_numbers();
        t.old.lemma_written_right();
        t.old.lemma_caught_up();
        t.old.lemma_engine_right();
        reveal(engine_right);
    }
    reveal(written_right);
    reveal(numbers_right);
    reveal(caught_up);
    t.old.handle.lemma_steps();
}

/// A record that runs no step leaves the number of steps that ran as it was.
proof fn lemma_none_ran(l0: Seq<SubmittedInvocation>, l1: Seq<SubmittedInvocation>)
    requires
        l0.is_prefix_of(l1) && l1.len() <= l0.len() + 1 && (l1.len() == l0.len() + 1
            ==> l1.last().steps.len() == 0),
    ensures
        steps_ran(l1) == steps_ran(l0),
{
    assert(listed_of(l0, l1, 0, Seq::<StepId>::empty())) by {
        reveal(listed_of);
        assert forall|i: int| l0.len() <= i < l1.len() implies (#[trigger] l1[i]).steps == Seq::<
            StepId,
        >::empty() by {
            assert(l1[i] == l1.last());
            assert(l1.last().steps =~= Seq::empty());
        }
    }
    lemma_ran(l0, l1, 0, Seq::<StepId>::empty());
}

/// **The path before and after a pass, and what the engine has**: what the call's contracts give of
/// both, once. The session went on, so every listed record was submitted whole.
pub(in crate::execution_state) proof fn lemma_passed<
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
        t.before(),
        passed_out(t, s),
    ensures
        ({
            let (p0, p1, d) = (
                t.old.path.view(),
                t.new.path.view(),
                t.old.path.startup().served().d(),
            );
            let (l0, l1) = (p0.lists.2, p1.lists.2);
            &&& t.new.path.startup() == t.old.path.startup() && t.new.links() == t.old.links()
                && path_state(p0, d) && path_state(p1, d) && t.new.path.inv()
            &&& path_later(p0, p1) && p1.opened == p0.opened && p1.stores == p0.stores && p1.tables
                == p0.tables && p1.lists.1 == p0.lists.1
            &&& p1.landed == p0.landed && p1.finished_records == p0.finished_records
                && p1.sides.live() == (s.r is Ok)
            &&& 1 <= p0.next == l0.len() && t.old.kinds@.len() == l0.len() && p0.lists.0.len()
                == l0.len() && p1.lists.0.len() == l1.len()
            &&& l0.is_prefix_of(l1) && p0.lists.0.is_prefix_of(p1.lists.0) && l0.len() <= l1.len()
                <= l0.len() + 1 && t.new.kinds@.len() == l1.len()
            &&& pass_listed(t) ==> l1.last().steps == Seq::<StepId>::empty() && l1.last().plan
                == s.plan && s.plan < p1.opened.0.spec_plans().len()
            &&& pass_listed(t) ==> l1.last().names == match s.copy {
                Some(c) => c.steps().names,
                None => frame_names(Seq::empty(), StepId(0)),
            }
            &&& s.r is Ok ==> pass_listed(t) && p1.next == p0.next + 1 && p1.in_flight.len()
                == p0.in_flight.len() + 1
            &&& s.r is Err ==> p1.next == p0.next
            &&& t.new.ran() == t.old.ran() && t.new.reads.collected() == t.old.reads.collected()
            &&& t.old.fault is None && t.old.ran() == t.old.handle.steps().step_graph().steps.len()
                && t.old.handle.taken().len() <= p0.next
            &&& t.new.handle.steps() == t.old.handle.steps() && t.new.handle.name()
                == t.old.handle.name() && t.new.handle.outputs() == t.old.handle.outputs()
            &&& t.old.handle.steps().inv()
        }),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (l0, l1) = (p0.lists.2, p1.lists.2);
    reveal(passed_out);
    reveal(pass_sent);
    lemma_before_pass(t);
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    lemma_listed_number(p1.host, p1.sides, p1.lists, d);
    match s.copy {
        Some(c) => lemma_copy_listed(
            (p0, p1),
            s.tables,
            (s.plan as int, c.ints, c.steps()),
            s.r,
            d,
        ),
        None => lemma_pass_listed(
            (p0, p1),
            s.tables,
            (s.plan as int, s.made.params, (s.made.plan.places.parts@, s.block)),
            s.r,
            d,
        ),
    }
    lemma_no_steps();
    lemma_later_parts(p0, p1);
    lemma_none_ran(l0, l1);
}

/// **After a copy that brings something back, the stores of the library's own kinds hold what the
/// units then hold**: a state for one, and in each other store nothing.
proof fn lemma_stores_after_restore<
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
        t.before(),
        passed_out(t, s) && s.back() is Some,
    ensures
        own_stores_match_records(
            t.new.own,
            t.new.kinds@,
            t.new.path.view().lists.2,
            telling(t.new.handle.steps()),
        ),
        own_followed(
            t.new.own,
            t.new.recurrent_states,
            t.new.handle.states_name(),
            t.new.handle.steps().step_graph().steps.len(),
        ),
{
    let (c, k0, k1, n) = (
        s.back()->0,
        t.old.kinds@,
        t.new.kinds@,
        t.old.handle.steps().step_graph().steps.len(),
    );
    let (l0, l1) = (t.old.path.view().lists.2, t.new.path.view().lists.2);
    lemma_passed(t, s);
    reveal(passed_out);
    assert(own_stores_match_records(t.old.own, k0, l0, telling(t.old.handle.steps())) && own_right(
        t.old.own,
        t.old.path.view().next as nat,
        t.old.reads.collected() as nat,
        false,
    ) && own_followed(t.old.own, t.old.recurrent_states, t.old.handle.states_name(), n)) by {
        t.old.lemma_own_stores_match_records();
        t.old.lemma_own_right();
        t.old.lemma_own_followed();
    }
    assert(own_stores_match_records(t.new.own, k1, l1, telling(t.new.handle.steps()))) by {
        reveal(own_stores_match_records);
        assert forall|j: int| 0 <= j < k1.len() implies said_as(
            t.new.own,
            j,
            #[trigger] k1[j],
            l1[j].plan as int,
            telling(t.new.handle.steps()),
        ) by {
            if j < k0.len() {
                assert(said_as(
                    t.old.own,
                    j,
                    k0[j],
                    l0[j].plan as int,
                    telling(t.old.handle.steps()),
                ));
                assert(t.new.own.recorded_actions()[j] == t.old.own.recorded_actions()[j] && l1[j]
                    == l0[j]);
            } else {
                assert(t.new.own.recorded_actions()[j] == t.new.own.recorded_actions().last());
            }
        }
    }
    lemma_store_follows_restore(t, c, n);
}

/// The store follows the units that the request slots have after the copy: the same ones as before,
/// or with one state more.
proof fn lemma_store_follows_restore<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, c: RestoreContents, n: nat)
    requires
        engine_after_pass(t, Some(c)) && library_stores_after_pass(t, Some(c)) && n
            == t.old.handle.steps().step_graph().steps.len(),
        own_followed(t.old.own, t.old.recurrent_states, t.old.handle.states_name(), n),
    ensures
        own_followed(t.new.own, t.new.recurrent_states, t.old.handle.states_name(), n),
{
    let (x, y) = (t.old.handle.pages(), t.new.handle.pages());
    lemma_units_now(t.old.own, t.old.recurrent_states, t.old.handle.states_name(), x.units(), n);
    lemma_came_chain(t.old.handle, t.new.handle, c, (t.old.kinds@.len() + 1) as u64);
    if let Some(u) = y.units() {
        if c.recurrent_state is Some {
            assert(y.one_state_came(x, c.request_slot, c.last)) by {
                reveal(copy_was_restored);
            }
            assert(x.units() is Some) by {
                reveal(RequestSlotPages::one_state_came);
            }
            lemma_state_restored(x, y, c.request_slot, c.last as u64, n);
        } else {
            assert(y.adds_no_state(x)) by {
                reveal(copy_was_restored);
            }
            let a = x.units()->0;
            lemma_states_stay(a, u, n);
            t.old.own.lemma_follows(state_cells(a), state_cells(u));
        }
        // And no unit forgot a record: this one tells no kernel of any unit.
        let (had, seen) = (t.old.recurrent_states.seen()->0, x.units()->0);
        reveal(units_since);
        assert(stamps_rise(seen, u) && u.units() == seen.units()) by {
            reveal(RequestSlotPages::one_state_came);
        }
        lemma_stamps_twice(had, seen, u);
        let (a, b) = (t.old.own.recorded_actions(), t.new.own.recorded_actions());
        assert(b[a.len() as int] == b.last());
        lemma_untouched_names_no_unit::<DriverListOf<L>>();
        if let Some(x) = b.last() {
            let at = choose|at: RestoredStateAt| #[trigger]
                restores_one_state::<DriverListOf<L>>(x, t.new.own.drivers().units(), at);
            lemma_restore_names_no_unit::<DriverListOf<L>>(x, t.new.own.drivers().units(), at);
        }
        assert(a =~= b.subrange(0, a.len() as int));
        lemma_stamped_on::<DriverListOf<L>>(a, b, had, u);
    }
}

/// What the clause about the records' bytes reads goes on. Only the lists, the names and the
/// stores' entries changed, and the pages by the one batched request of a copy that brings
/// something back.
proof fn lemma_passed_goes_on<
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
        t.before(),
        passed_out(t, s),
    ensures
        goes_on(t.old.written(), t.new.written()),
        t.new.written().step_graph == t.old.written().step_graph,
        // No older record gets a batched request by this call. The list of what the records took
        // may have ended before them; the entries that it has for them now are empty.
        forall|k: int|
            t.old.written().taken.len() <= k < t.old.written().kinds.len() && k
                < t.new.written().taken.len() ==> (
            #[trigger] t.new.written().taken[k]).requests.len() == 0,
        s.back() is None ==> t.new.written().taken.len() <= t.old.written().kinds.len(),
{
    lemma_passed(t, s);
    let (x0, x1) = (t.old.written(), t.new.written());
    reveal(passed_out);
    if let Some(c) = s.back() {
        lemma_list_longer(t.old.handle, t.new.handle, c, (x0.kinds.len() + 1) as u64);
        assert forall|k: int| 0 <= k < x0.taken.len() implies #[trigger] x1.taken[k]
            == x0.taken[k] by {
            assert(t.new.handle.taken().subrange(0, x0.taken.len() as int)[k]
                == t.new.handle.taken()[k]);
        }
    }
    assert(x1.chain =~= x0.chain);
    assert forall|k: int, w: Seq<SpecUnitWords>| #[trigger] (x0.gave)(k, w) implies (x1.gave)(
        k,
        w,
    ) by {
        assert(t.old.own.gave(k, w));
        assert(t.new.own.recorded_actions()[k] == t.old.own.recorded_actions()[k]);
        assert(t.new.own.gave(k, w));
    }
    assert(x0.kinds.is_prefix_of(x1.kinds)) by {
        assert(x0.kinds =~= x1.kinds.subrange(0, x0.kinds.len() as int));
    }
    reveal(goes_on);
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    assert(x0.step_graph.steps.is_prefix_of(x0.step_graph.steps));
}

/// **What each record was given stays.** The pass took no cell and sends no run of a block table.
proof fn lemma_passed_written<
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
        t.before(),
        passed_out(t, s),
    ensures
        written_right(t.new.written()),
        feed_tables_checked(t.new.written(), t.new.handle.steps().schema()),
        plans_right(t.new.path.view().opened.1.raw, t.new.path.view().opened.0.spec_plans()),
{
    let (x0, x1, g) = (t.old.written(), t.new.written(), t.old.handle.steps().schema());
    let n = x0.kinds.len();
    lemma_passed(t, s);
    lemma_passed_goes_on(t, s);
    assert(written_right(x0) && feed_tables_checked(x0, g) && plans_right(x0.raw, x0.opened)) by {
        t.old.lemma_written_right();
        t.old.lemma_feed_tables_checked();
        t.old.lemma_plans_right();
    }
    assert(x1.stopped == (s.r is Err) && !x0.stopped && (x1.kinds.len() > n ==> x1.kinds[n as int]
        == s.kind()) && forall|k: int| 0 <= k < n ==> #[trigger] x1.kinds[k] == x0.kinds[k]) by {
        reveal(passed_out);
    }
    assert(feed_tables_checked(x1, g)) by {
        reveal(feed_tables_checked);
        assert forall|k: int|
            0 <= k < x1.kinds.len() && ((#[trigger] x1.kinds[k]) is Tokens
                || x1.kinds[k] is OneRequest) implies feed_table_checked(x1, g, k) by {
            assert(k < n && feed_table_checked(x0, g, k));
            lemma_steps_listed(t.old, t.w, k);
            lemma_feed_goes_on(x0, x1, g, k);
        }
    }
    reveal(written_right);
    assert forall|k: int|
        0 <= k < x1.kinds.len() && k < x1.taken.len() && ((#[trigger] x1.kinds[k]) is Load
            || x1.kinds[k] is Update || x1.kinds[k] is Proposes
            || x1.kinds[k] is Values) implies x1.taken[k].requests.len() == 0 by {
        assert(k < n);
        if k < x0.taken.len() {
            assert(x1.taken[k] == x0.taken[k]) by {
                reveal(goes_on);
            }
        }
    }
    assert forall|k: int|
        0 <= k < x1.kinds.len() && k < x1.taken.len() && ((#[trigger] x1.kinds[k]) is Tokens
            || x1.kinds[k] is OneRequest) && x1.taken[k].requests.len()
            > 0 implies !x1.taken[k].is_copy by {
        assert(k < n);
        if k < x0.taken.len() {
            assert(x1.taken[k] == x0.taken[k]) by {
                reveal(goes_on);
            }
        }
    }
    assert forall|k: int|
        0 <= k < x1.kinds.len() && ((#[trigger] x1.kinds[k]) is Tokens || x1.kinds[k] is OneRequest
            || x1.kinds[k] is Values) implies record_written(x1, k) by {
        assert(k < n && record_written(x0, k));
        lemma_record_goes_on(x0, x1, k);
    }
    assert forall|i: int| 0 <= i < x1.tables.len() implies notes_written(
        x1.kinds,
        (#[trigger] x1.tables[i]).notes,
    ) by {
        let notes = x0.tables[i].notes;
        assert(notes_written(x0.kinds, notes));
        reveal(notes_written);
        reveal(goes_on);
        assert forall|j: int| 0 <= j < notes.0.len() implies update_written(
            x1.kinds,
            (#[trigger] notes.0[j]).update,
            notes.2[j],
            notes.1[j],
        ) by {
            lemma_update_goes_on(x0.kinds, x1.kinds, notes.0[j].update, notes.2[j], notes.1[j]);
        }
    }
    assert(tables_later(x0.tables, x1.tables)) by {
        reveal(goes_on);
    }
    assert(updates_noted(x1.kinds, x1.tables, x1.next)) by {
        reveal(updates_noted);
        reveal(all_noted);
        assert forall|q: int, k: int|
            0 <= q < k < x1.next && k < x1.kinds.len() && (#[trigger] x1.kinds[q]) is Update && ((
            #[trigger] x1.kinds[k]) is Tokens || x1.kinds[k] is OneRequest) implies run_of_some(
            x1.tables,
            q,
            k,
        ) by {
            assert(x0.kinds[q] is Update && k < x0.next);
        }
    }
    assert(all_noted(x1.kinds, x1.tables)) by {
        assert(all_noted(x0.kinds, x0.tables));
        reveal(all_noted);
        assert forall|q: int|
            0 <= q < x1.kinds.len() && (#[trigger] x1.kinds[q]) is Update implies run_of_some(
            x1.tables,
            q,
            x1.kinds.len() as int,
        ) by {
            assert(q < n && x0.kinds[q] is Update);
            lemma_note_goes_on(x0.tables, x1.tables, q, n as int, x1.kinds.len() as int);
        }
    }
}

/// **The entry of a pass among the records in flight keeps `owed_right`**: the pass is the last
/// record of the list, and owes nothing.
proof fn lemma_pass_owes_none<U>(
    a: Readouts,
    b: Readouts,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
)
    requires
        owed_right(a, kinds, records, opened),
        b.owed() == a.owed() && b.collected() == a.collected() && b.flights() == a.flights().push(
            b.flights().last(),
        ),
        kinds.len() == records.len() == a.collected() + a.flights().len() + 1 && (
        kinds.last() is Proposes || kinds.last() is Copies),
        ({
            let f = b.flights().last();
            f.output_count == 0 && (f.plan matches Some(p) && p == records.last().plan)
                && f.steps_through as nat == steps_ran(records)
        }),
    ensures
        owed_right(b, kinds, records, opened),
{
    reveal(owed_right);
    let n = a.flights().len() as int;
    assert forall|j: int| 0 <= j < n implies #[trigger] b.flights()[j] == a.flights()[j] by {}
    assert(records.take(b.collected() + n + 1) =~= records);
}

/// **Each output owed is still of the batched request that emits it**: the pass owes none, and is
/// noted with its plan and the steps that had run by then.
proof fn lemma_passed_owed<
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
        t.before(),
        passed_out(t, s),
    ensures
        numbers_right(t.new.reads, t.new.path.view(), t.new.fault is Some),
        owed_right(
            t.new.reads,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
        places_named(t.new.reads) && notes_ran(t.new.reads, t.new.ran()) && readouts_holds(
            t.new.reads,
        ),
{
    let (a, b, k0, k1) = (t.old.reads, t.new.reads, t.old.kinds@, t.new.kinds@);
    let (l0, l1, opened) = (
        t.old.path.view().lists.2,
        t.new.path.view().lists.2,
        t.new.path.view().opened.0.spec_plans(),
    );
    lemma_passed(t, s);
    assert(numbers_right(a, t.old.path.view(), false) && owed_right(a, k0, l0, opened)
        && places_named(a) && notes_ran(a, t.old.ran())) by {
        t.old.lemma_numbers_right();
        t.old.lemma_owed_right();
        t.old.lemma_places_named();
        t.old.lemma_notes_ran();
    }
    reveal(passed_out);
    lemma_next_record(a);
    lemma_next_record(b);
    assert(numbers_right(b, t.new.path.view(), t.new.fault is Some)) by {
        reveal(numbers_right);
    }
    assert(places_named(b)) by {
        reveal(places_named);
    }
    assert(notes_ran(b, t.new.ran())) by {
        reveal(notes_ran);
    }
    assert(k1.subrange(0, k0.len() as int) =~= k0);
    lemma_owed_kept(a, (k0, k1), (l0, l1), opened);
    if s.r is Ok {
        assert(a.collected() + a.flights().len() == l0.len()) by {
            reveal(numbers_right);
        }
        lemma_pass_owes_none(a, b, k1, l1, opened);
    }
}

/// **The engine and the clients have what they had**, and the engine knows whether the session
/// stopped.
proof fn lemma_passed_engine<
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
        t.before(),
        passed_out(t, s),
    ensures
        ({
            let (new, p, o, emit, stopped) = (
                t.new,
                t.new.path.view(),
                t.new.path.startup(),
                t.new.delivery.emitter(),
                t.new.fault is Some,
            );
            &&& engine_right(
                new.handle,
                new.policy,
                o.step_rule(),
                o.opened_from().row_shape,
                new.ran(),
            ) && new.session_num == new.handle.name().number
            &&& watermark_right(new.handle, new.reads.collected(), stopped) && (!stopped
                ==> caught_up(new.handle, new.ran(), p.next))
            &&& queue_right(new.intake, emit, new.handle, o.spec_rule_index()) && stores_right(
                new.handle,
                p.stores,
                p.opened.0.spec_plans(),
            )
            &&& places_right(emit, new.reads.waits(), stopped) && ends_right(
                new.ends@,
                emit,
                new.reads.waits(),
            )
            &&& requests_admitted(emit, new.handle, new.later()) && gave_right(
                new.gave@,
                new.reads,
                new.handle,
            ) && begun_right(new.begun@, new.table@, emit, stopped)
        }),
{
    lemma_passed(t, s);
    reveal(passed_out);
    if let Some(c) = s.back() {
        lemma_list_longer(t.old.handle, t.new.handle, c, (t.old.kinds@.len() + 1) as u64);
        assert(t.new.handle.finished_record_count() == t.old.handle.finished_record_count()) by {
            reveal(copy_was_restored);
        }
    }
    t.old.lemma_engine_right();
    t.old.lemma_session_number();
    t.old.lemma_watermark_right();
    t.old.lemma_caught_up();
    t.old.lemma_queue_right();
    t.old.lemma_stores_right();
    t.old.lemma_places_right();
    t.old.lemma_ends_right();
    t.old.lemma_requests_admitted();
    t.old.lemma_gave_right();
    t.old.lemma_begun_right();
    reveal(engine_right);
    reveal(watermark_right);
    reveal(caught_up);
    reveal(stores_right);
    reveal(places_right);
    reveal(requests_admitted);
    reveal(gave_right);
    reveal(begun_right);
    assert(queue_right(
        t.new.intake,
        t.new.delivery.emitter(),
        t.new.handle,
        t.new.path.startup().spec_rule_index(),
    )) by {
        reveal(queue_right);
        assert(terms_of(t.new.delivery.emitter(), t.new.handle) == terms_of(
            t.old.delivery.emitter(),
            t.old.handle,
        ));
    }
}

/// **No buffer part and no kept output has anything of the pass, and a store of the library's own
/// kinds has only its entry.**
proof fn lemma_passed_stores<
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
        t.before(),
        passed_out(t, s),
    ensures
        ({
            let (new, p) = (t.new, t.new.path.view());
            &&& request_buffers_right(
                new.request_buffers,
                new.kinds@,
                new.handle.steps().requests(),
            ) && kept_right(new.last_picks, new.kinds@, p.lists.2, p.opened.0.spec_plans())
            &&& own_right(new.own, p.next as nat, new.reads.collected() as nat, new.fault is Some)
                && own_stores_match_records(
                new.own,
                new.kinds@,
                p.lists.2,
                telling(new.handle.steps()),
            )
            &&& own_opened::<L::Kinds, K::Unit>(
                p.opened.1.raw,
                p.opened.1.keys.parts,
                new.own.drivers().units(),
                new.own.plans(),
                p.opened.0.spec_plans(),
            )
            &&& own_followed(
                new.own,
                new.recurrent_states,
                new.handle.states_name(),
                new.handle.steps().step_graph().steps.len(),
            )
        }),
{
    let (p0, p1, k0, k1) = (t.old.path.view(), t.new.path.view(), t.old.kinds@, t.new.kinds@);
    let (l0, l1, opened, reqs) = (
        p0.lists.2,
        p1.lists.2,
        p1.opened.0.spec_plans(),
        t.old.handle.steps().requests(),
    );
    lemma_passed(t, s);
    lemma_state(p0, t.old.path.startup().served().d());
    reveal(passed_out);
    assert(request_buffers_right(t.old.request_buffers, k0, reqs) && kept_right(
        t.old.last_picks,
        k0,
        l0,
        opened,
    )) by {
        t.old.lemma_request_buffers_right();
        t.old.lemma_kept_right();
    }
    if pass_listed(t) {
        assert(t.old.request_buffers.inv()) by {
            reveal(request_buffers_right);
        }
        lemma_record_follows((t.old.request_buffers, t.old.request_buffers), k0, s.kind(), reqs);
        assert(!opened[s.plan as int].spec_writes_kept_outputs()) by {
            reveal(pass_sent);
            assert(verified(p0.opened.1.raw.den(), t.old.path.startup().served().pe())) by {
                t.old.lemma_verified();
                t.old.lemma_raw_is_deployment();
                t.old.path.lemma_view_opened();
            }
            if s.copy is None {
                lemma_pass_keeps_none::<B, K>(
                    p0.opened.0,
                    p0.opened.1,
                    p0.host.0,
                    t.old.path.startup().served().pe(),
                    s.plan as int,
                );
            } else {
                lemma_update_keeps_none::<B, K>(p0.opened.0, p0.opened.1, p0.host.0, s.plan as int);
            }
        }
        assert(k1.subrange(0, k0.len() as int) =~= k0);
        // As after one record of a block table: its plan leaves the buffer alone.
        lemma_kept_after(
            (t.old.last_picks, t.new.last_picks),
            (k0, k1),
            (l0, l1),
            opened,
            1,
            s.kind(),
        );
    } else {
        assert(k1 =~= k0 && l1 =~= l0);
    }
    if s.back() is Some {
        lemma_stores_after_restore(t, s);
    } else if let Some(u) = t.old.recurrent_states.seen() {
        assert(own_followed(
            t.old.own,
            t.old.recurrent_states,
            t.old.handle.states_name(),
            t.old.handle.steps().step_graph().steps.len(),
        )) by {
            t.old.lemma_own_followed();
        }
        lemma_stamped_silent::<DriverListOf<L>>(
            t.old.own.recorded_actions(),
            t.new.own.recorded_actions(),
            u,
        );
    }
    assert(own_stores_match_records(t.new.own, k1, l1, telling(t.new.handle.steps())) && own_right(
        t.new.own,
        p1.next as nat,
        t.new.reads.collected() as nat,
        t.new.fault is Some,
    )) by {
        assert(own_stores_match_records(t.old.own, k0, l0, telling(t.old.handle.steps()))
            && own_right(t.old.own, p0.next as nat, t.old.reads.collected() as nat, false)) by {
            t.old.lemma_own_stores_match_records();
            t.old.lemma_own_right();
        }
        reveal(own_stores_match_records);
        assert forall|j: int| 0 <= j < k1.len() implies said_as(
            t.new.own,
            j,
            #[trigger] k1[j],
            l1[j].plan as int,
            telling(t.new.handle.steps()),
        ) by {
            if j < k0.len() {
                assert(said_as(
                    t.old.own,
                    j,
                    k0[j],
                    l0[j].plan as int,
                    telling(t.old.handle.steps()),
                ));
                assert(t.new.own.recorded_actions()[j] == t.old.own.recorded_actions()[j] && l1[j]
                    == l0[j]);
            } else if s.back() is None {
                assert(t.new.own.recorded_actions()[j] == t.new.own.recorded_actions().last());
            }
        }
    }
    t.old.lemma_own_opened();
    t.old.lemma_own_followed();
}

/// **Every clause that names no run holds after a pass.**
pub(in crate::execution_state) proof fn lemma_passed_state<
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
        t.before(),
        passed_out(t, s),
    ensures
        t.new.state_holds(),
        t.new.grew(&t.old),
{
    lemma_passed(t, s);
    lemma_passed_written(t, s);
    lemma_passed_owed(t, s);
    lemma_passed_engine(t, s);
    lemma_passed_stores(t, s);
    lemma_passed_copies(t, s);
    super::values_kept::lemma_passed_values(t, s);
    assert(t.new.grew(&t.old)) by {
        reveal(passed_out);
        Emitter::lemma_extends_refl(&t.old.delivery.emitter());
        let (e, h, x, k) = (
            t.old.reads.emitted(),
            t.old.delivery.history(),
            t.old.handle.steps().step_graph().steps,
            t.old.kinds@,
        );
        assert(e.is_prefix_of(e) && h.is_prefix_of(h) && x.is_prefix_of(x));
        assert(k =~= t.new.kinds@.subrange(0, k.len() as int));
        assert(requests_kept(t.old.table@, t.old.table@)) by {
            reveal(requests_kept);
        }
        assert(took_later(t.old.took@, t.old.took@, t.old.ran())) by {
            reveal(took_later);
        }
        assert(reqs_later(t.old.handle.steps().requests(), t.old.handle.steps().requests())) by {
            reveal(reqs_later);
        }
    }
    assert(runs_right(
        t.new.runs,
        t.new.handle.outputs().client_by_later_run(),
        may_resume(t.new.links()),
        t.new.delivery.emitter().submitted(),
        t.new.delivery.emitter().next_id(),
    )) by {
        reveal(passed_out);
        t.old.lemma_runs_right();
    }
    assert(kept_noted(t.new.later(), t.new.delivery.history())) by {
        reveal(passed_out);
        t.old.lemma_kept_noted();
    }
    assert(delivered_matches_outputs(
        t.new.later(),
        t.new.handle.steps().requests(),
        t.new.path.startup().served().pe().codecs,
    )) by {
        reveal(passed_out);
        t.old.lemma_delivered_matches_outputs();
    }
    assert(passes_right(
        t.new.passes@,
        t.new.path.view().lists.2,
        t.new.path.startup().served().raw(),
    )) by {
        reveal(passed_out);
        t.old.lemma_passes_right();
        lemma_passes_later(
            t.old.passes@,
            t.old.path.view().lists.2,
            t.new.path.view().lists.2,
            t.old.path.startup().served().raw(),
        );
    }
    assert(pass_positions_by_passes(t.new.handle, t.new.kinds@)) by {
        reveal(passed_out);
        t.old.lemma_pass_positions_by_passes();
        let (k0, k1) = (t.old.kinds@, t.new.kinds@);
        assert(k0 =~= k1.subrange(0, k0.len() as int));
        let record = if s.copy is None && s.r is Ok {
            Some((k0.len() + 1) as nat)
        } else {
            None
        };
        if record is Some {
            // What was submitted is on the list, as a pass.
            assert(pass_listed(t) && s.kind() is Proposes);
        }
        lemma_rows_go_on((t.old.handle, t.new.handle), (k0, k1), record);
    }
    assert(tables_vouched(t.new.path.table(), t.new.handle.issuer())) by {
        t.old.lemma_tables_vouched();
        reveal(tables_vouched);
        reveal(passed_out);
        reveal(pass_sent);
        let (p, d) = ((t.old.path.view(), t.new.path.view()), t.old.path.startup().served().d());
        match s.copy {
            Some(c) => lemma_copy_listed(p, s.tables, (s.plan as int, c.ints, c.steps()), s.r, d),
            None => lemma_pass_listed(
                p,
                s.tables,
                (s.plan as int, s.made.params, (s.made.plan.places.parts@, s.block)),
                s.r,
                d,
            ),
        }
    }
    reveal(ExecutionState::state_holds);
}

/// **The run goes on**: the older records keep their steps, plans, arguments and names, and the
/// steps are the same.
proof fn lemma_passed_run<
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
    ensures
        run_later(t.w, t.w2),
{
    lemma_passed(t, s);
    let (w, w2) = (t.w, t.w2);
    reveal(passed_out);
    reveal(ExecutionState::is_run);
    assert(t.old.run_holds(w));
    lemma_runs_later(t.old.path.view(), t.new.path.view(), w.d, w.r, w2.r);
    assert(w2.r.step_graph == w.r.step_graph && w2.m == w.m && w2.r.ingress == w.r.ingress
        && w2.r.engine_fed == w.r.engine_fed && w2.r.emitted == w.r.emitted);
    assert(run_extends(w.r, w2.r)) by {
        reveal(run_extends);
        reveal(same_inputs);
        assert(w.r.step_graph.steps =~= w2.r.step_graph.steps.subrange(
            0,
            w.r.step_graph.steps.len() as int,
        ));
        assert(w.r.emitted =~= w2.r.emitted.subrange(0, w.r.emitted.len() as int));
    }
    assert(requests_kept(w.m, w2.m)) by {
        reveal(requests_kept);
    }
    reveal(run_later);
}

/// What a pass did does not read the run of the state after it.
proof fn lemma_passed_same<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, w2: Served)
    requires
        passed_out(t, s),
    ensures
        passed_out(SessionTransition { w2, ..t }, s),
{
    let t2 = SessionTransition { w2, ..t };
    reveal(passed_out);
    assert(pass_sent(t2, s)) by {
        reveal(pass_sent);
        reveal(restore_submitted_right);
    }
}

/// **A pass keeps the invariant**, whatever the devices answered: the proof of `propose` calls it
/// once, after the path's answer.
pub(in crate::execution_state) proof fn lemma_passed_holds<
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
        t.before(),
        passed_out(t, s),
    ensures
        t.new.holds(),
        t.new.grew(&t.old),
{
    lemma_passed_state(t, s);
    lemma_has_run(t.new);
    let w2 = choose|w2: Served| #[trigger] t.new.is_run(w2);
    lemma_passed_same(t, s, w2);
    let u = SessionTransition { w2, ..t };
    let (new, p, d) = (t.new, t.new.path.view(), t.new.path.startup().served().d());
    assert(path_state(p, d) && w2.d == d && is_run_of_path(p, w2.d, w2.r)) by {
        t.new.lemma_path_state();
        reveal(ExecutionState::is_run);
    }
    lemma_path_of_run::<B, K>(p, w2.d, w2.r);
    lemma_passed_run(u, s);
    lemma_passed_requests(u, s);
    lemma_passed_emitted(u, s);
    lemma_passed_outputs(u, s);
    lemma_passed_delivery(u, s);
    super::stitched::lemma_passed_stitched(u, s);
    lemma_passed_records(u, s);
    lemma_passed(u, s);
    assert(p.lists.2.len() > t.old.path.view().lists.2.len()
        ==> !super::records_upload::past::runs_steps(
        p.opened.0.spec_plans()[p.lists.2.last().plan as int].spec_plan_invocation_kind(),
    )) by {
        reveal(passed_out);
        reveal(pass_sent);
    }
    lemma_passed_goes_on(u, s);
    assert(u.w2.d == u.w.d) by {
        reveal(ExecutionState::is_run);
    }
    super::records_upload::past::lemma_turn_kept(u);
    lemma_passed_names(u, s);
    lemma_slots_of_run(new, w2);
    lemma_passed_sources(u, s);
    assert(new.run_holds(w2)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_holds_from_one(new, w2);
}

} // verus!
