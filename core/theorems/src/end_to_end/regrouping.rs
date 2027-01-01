//! **The grouped statements of the release claim say what the written out ones say, both ways and
//! on no condition.** Each spec function here whose name ends in `_flat` is the body of its
//! statement with every conjunct written out, so a reader can check the groups
//! (`coral_spec::claim`, `coral_spec::{claim, execution::session, serving::session}`) against it.
//! No other proof uses them.
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{rewrites_preserve_exact_reference, session_trace_consistent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::decisions::emitted_decisions_match;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{reference_names_full, rewrites_keep_reference};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::step_graph_wf;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::handles_cover_collectives;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    SessionTrace, calls_joined, calls_ok, emitted_once, execution_assumptions, kernel_assumption,
    outputs_owned, owned_once, computed_items_listed, device_handles_distinct, run_of,
    invocations_sent_and_emissions_read_back, steps_in_graph, steps_read_loaded_weights,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    client_output_valid_in_trace, fed_by_own_steps, inputs_whole, resumption_ids_unique_and_fresh,
    read_run, one_word_place, reads_own, seen_read, table_asked, word_place,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::join_right;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves, shown};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::calls_ran;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    contracts_declared, device_trace_ok, int_carry_ok, ops_in_events,
    unordered_invocations_disjoint, physical_safety_holds, reachable, run_wf, startup_ints_ok,
    invocations_args_ok,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
use vstd::prelude::*;

verus! {

/// `run_serves`, written out.
spec fn run_serves_flat(t: SessionTrace, w: Served) -> bool {
    let (d, c) = (t.opened.d, read_run(t, w));
    &&& execution_assumptions(t, w.r) ==> physical_safety_holds(d, c.r)
    &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> serve_holds(
        t.opened.sem,
        d,
        c.r,
    ) && serve_holds(t.opened.sem, d, seen_read(t, w).r) && calls_ran(t.opened.sem, d, c.r)
        && emitted_decisions_match(t, w)
    &&& forall|k: int| t.opened.rules.contains_key(k) ==> #[trigger] reads_own(t, w, k)
    &&& fed_by_own_steps(t, w)
    &&& forall|q: ReqId| #[trigger]
        t.client_outputs.contains_key(q) ==> client_output_valid_in_trace(t, w, q)
    &&& forall|k: int| t.opened.rules.contains_key(k) ==> #[trigger] inputs_whole(t, w, k)
    &&& table_asked(t, c.m)
    &&& calls_ok(d, w.r)
    &&& step_graph_wf(c.r.step_graph)
    &&& invocations_sent_and_emissions_read_back(d, w.r, t.world.ran, t.upto)
    &&& invocations_args_ok(d, w.r)
}

/// `shown`, written out.
spec fn shown_flat(t: SessionTrace, w: Served) -> bool {
    let (d, c) = (t.opened.d, read_run(t, w));
    &&& execution_assumptions(t, w.r) ==> run_wf(d, c.r) && device_trace_ok(d, c.r)
        && ops_in_events(d, c.r) && startup_ints_ok(d, c.r) && invocations_args_ok(d, c.r)
        && int_carry_ok(d, c.r) && unordered_invocations_disjoint(d, c.r)
    &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> reachable(
        t.opened.sem,
        d,
        c.r,
    ) && emitted_decisions_match(t, w)
    &&& forall|k: int| t.opened.rules.contains_key(k) ==> #[trigger] reads_own(t, w, k)
    &&& fed_by_own_steps(t, w)
    &&& forall|q: ReqId| #[trigger]
        t.client_outputs.contains_key(q) ==> client_output_valid_in_trace(t, w, q)
    &&& forall|k: int| t.opened.rules.contains_key(k) ==> #[trigger] inputs_whole(t, w, k)
    &&& table_asked(t, c.m)
    &&& calls_ok(d, w.r)
    &&& step_graph_wf(c.r.step_graph)
    &&& invocations_sent_and_emissions_read_back(d, w.r, t.world.ran, t.upto)
    &&& invocations_args_ok(d, w.r)
}

/// `release_claim`, written out, of runs that are written out too.
spec fn release_claim_flat(t: SessionTrace) -> bool {
    &&& exists|w: Served| #[trigger] run_of(t, w)
    &&& forall|w: Served| #[trigger] run_of(t, w) ==> run_serves_flat(t, w)
    &&& steps_in_graph(t) && computed_items_listed(t) && outputs_owned(t) && table_asked(t, t.table)
    &&& owned_once(t.table) && resumption_ids_unique_and_fresh(t) && emitted_once(t.emitted)
        && steps_read_loaded_weights(t)
    &&& handles_cover_collectives(t.opened.d, t.world.device_handles, t.world.joins)
        && device_handles_distinct(t.world.device_handles)
    &&& calls_joined(t.opened.d, t.world)
    &&& rewrites_keep_reference(t.opened.sem.policy, t.opened.d.reference_graph, t.opened.d.cert)
    &&& reference_names_full(t.opened.sem.policy, t.opened.d.reference_graph, t.opened.d.cert)
    &&& contracts_declared(t.opened.d, t.opened.declared)
    &&& one_word_place(t.opened)
    &&& join_right(t.opened.sem, t.opened.d, word_place(t.opened))
}

/// What `theorem_release` and `theorem_release_any` ask of the trace and of the rewrites, written
/// out.
spec fn release_premises_flat(t: SessionTrace) -> bool {
    &&& steps_in_graph(t) && outputs_owned(t) && owned_once(t.table)
        && resumption_ids_unique_and_fresh(t) && emitted_once(t.emitted)
    &&& steps_read_loaded_weights(t) && table_asked(t, t.table) && computed_items_listed(t)
    &&& rewrites_keep_reference(t.opened.sem.policy, t.opened.d.reference_graph, t.opened.d.cert)
    &&& reference_names_full(t.opened.sem.policy, t.opened.d.reference_graph, t.opened.d.cert)
}

/// The two premises of `theorem_release` and `theorem_release_any` that are groups: the same.
proof fn lemma_release_premises_iff_flat(t: SessionTrace)
    ensures
        session_trace_consistent(t) && rewrites_preserve_exact_reference(
            t.opened.sem.policy,
            t.opened.d.reference_graph,
            t.opened.d.cert,
        ) <==> release_premises_flat(t),
{
}

/// One run: the same.
proof fn lemma_run_serves_iff_flat(t: SessionTrace, w: Served)
    ensures
        run_serves(t, w) <==> run_serves_flat(t, w),
{
    reveal(run_serves);
}

/// What an engine shows: the same.
proof fn lemma_shown_iff_flat(t: SessionTrace, w: Served)
    ensures
        shown(t, w) <==> shown_flat(t, w),
{
    reveal(shown);
}

/// The claim: the same.
proof fn lemma_release_claim_iff_flat(t: SessionTrace)
    ensures
        release_claim(t) <==> release_claim_flat(t),
{
    reveal(release_claim);
    assert forall|w: Served| #[trigger] run_of(t, w) implies (run_serves(t, w) <==> run_serves_flat(
        t,
        w,
    )) by {
        lemma_run_serves_iff_flat(t, w);
    }
}

} // verus!
