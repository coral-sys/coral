//! **What the path's state says of a run of the path**: `groups::path_holds` follows from
//! `groups::path_state` for every run that `is_run_of_path` allows (`lemma_path_holds`), and such a
//! run exists (`lemma_path_run`).
//!
//! The groups are about one run, built from the path's own logs and records (`run_of`).
//! `lemma_two_runs` says what any two runs of the path agree on, and `path/run_same.rs` carries
//! each clause from one to the other. So no call of the path needs a quantifier over runs.
#[cfg(verus_keep_ghost)]
use {
    crate::session::args_given::{ranges_from_open, made_given, names_logged},
    crate::session::host_writes::placed::marked_ranges,
    crate::session::host_writes::records_placed,
    crate::session::inbox_log::{NameLog, lemma_names_logged, names_kept},
    crate::session::made_homes::lemma_made_given,
    crate::session::opened_ok::opened_ok,
    crate::session::path::groups::{
        args_fit, record_ranges_right, lemma_run_of, lemma_state, lemma_two_runs, lists_right,
        load_plan_only_loads, names_unique_to_records, names_right, path_holds, is_run_of_path,
        path_state, sides_match_deployment, run_of, same_steps, seen_right, run_with_records,
    },
    crate::session::path::run_same::{lemma_same_homes, lemma_same_seen},
    crate::session::path::view::{PathView, is_load_record},
    crate::session::pinned_ingress::{facts_given, lemma_same_facts},
    crate::session::pool_rows::{lemma_pools_held, pools_held},
    crate::session::producer::{
        captures_of, given_of, holds_run, lemma_captures_of, lemma_holds_run_intro,
        lemma_records_args_intro, lemma_steps_shape, lemma_steps_written, lemma_written_subs,
        records_args_ok,
    },
    crate::session::records_seen::seen_upto,
    crate::session::session_run::{lemma_records_are, lemma_records_are_of},
    crate::session::weights_sourced::loads_first,
    coral_runtime_runner::runner::record::between::lemma_runs_on,
    coral_runtime_session_tables::lineage::Lineage,
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_spec::execution::plan_verifier::{Deployment, invocation_args_ok},
    coral_spec::execution::run::written::{BodyValues, plans_run, written},
    coral_spec::execution::run::Run,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One clause at a time
/// The load runs first, and only once.
proof fn lemma_load_half<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    load: int,
)
    requires
        load_plan_only_loads(d, p.lists.2, load),
        is_run_of_path(p, d, r),
    ensures
        r.invocations.len() > 0 ==> r.invocations[0].plan == load,
        loads_first(r, load),
{
    reveal(is_run_of_path);
    lemma_records_are(p.lists.2, r);
    reveal(load_plan_only_loads);
    reveal(loads_first);
    let l = p.lists.2;
    assert forall|k: int| 0 < k < r.invocations.len() implies (#[trigger] r.invocations[k]).plan
        != load by {
        assert(l[k].plan == r.invocations[k].plan);
        assert(!is_load_record(d, k));
    }
    if r.invocations.len() > 0 {
        assert(is_load_record(d, 0));
        assert(l[0].plan == load);
    }
}

/// The records of `run_of` have the plans and arguments of those of `r`.
proof fn lemma_steps_half<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        plans_run(d, p.lists.2),
        is_run_of_path(p, d, r),
    ensures
        same_steps(run_with_records(d, p.lists.2), r),
{
    let (r0, l) = (run_with_records(d, p.lists.2), p.lists.2);
    lemma_written_shape(d, l, r0.trace, arbitrary::<BodyValues>());
    reveal(is_run_of_path);
    lemma_records_are(l, r);
    reveal(same_steps);
    assert forall|k: int|
        #![trigger r.invocations[k]]
        #![trigger r0.invocations[k]]
        0 <= k < r0.invocations.len() implies r.invocations[k].plan == r0.invocations[k].plan
        && r.invocations[k].args == r0.invocations[k].args && r.invocations[k].steps
        == r0.invocations[k].steps && r.invocations[k].names == r0.invocations[k].names by {
        let x = l[k];
        assert(x.plan == r.invocations[k].plan);
    }
}

/// The homes, the names and the pools: each record's buffers lie in the homes made at startup.
proof fn lemma_homes_half<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        p.opened.1.raw.den() == d,
        plans_run(d, p.lists.2),
        record_ranges_right(
            d,
            p.opened.1.raw,
            p.opened.1.load_plan,
            p.homes,
            p.placed,
            p.lists.2,
            (p.pools, p.stores),
        ),
        is_run_of_path(p, d, r),
    ensures
        ranges_from_open(p.opened.1.raw, r, p.placed, p.homes.at_open()) && records_placed(
            d,
            r,
            p.placed,
        ),
        names_logged(r, p.placed, p.homes.log()) && marked_ranges(r, p.placed, p.homes.at_open()),
        pools_held(d, r, p.pools),
{
    let raw = p.opened.1.raw;
    reveal(record_ranges_right);
    assert(names_logged(run_with_records(d, p.lists.2), p.placed, p.homes.log())) by {
        reveal(names_unique_to_records);
        let marks = choose|marks: Seq<int>| #[trigger]
            names_kept(
                run_with_records(d, p.lists.2),
                p.placed,
                NameLog { names: p.homes.log(), marks },
            );
        lemma_names_logged(
            run_with_records(d, p.lists.2),
            p.placed,
            NameLog { names: p.homes.log(), marks },
        );
    }
    lemma_steps_half(p, d, r);
    lemma_same_homes(
        raw,
        run_with_records(d, p.lists.2),
        r,
        p.placed,
        p.homes.at_open(),
        p.homes.log(),
        p.pools,
    );
    lemma_pools_held(raw, r, p.placed, p.homes.allocation_ranges_of_plans(), p.pools);
}

/// What was seen finished, and the weights that the hosts read.
proof fn lemma_seen_half<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_state(p, d),
        p.sides.inv(),
        is_run_of_path(p, d, r),
    ensures
        p.finished_records >= 1 ==> seen_upto(d, r, (p.finished_records - 1) as nat),
        facts_given(d, r, p.sides.ran(), p.load),
{
    let r0 = run_of(d, p.sides, p.lists.2);
    lemma_run_of(p, d);
    lemma_two_runs(p, d, r0, r);
    reveal(path_state);
    if p.finished_records >= 1 {
        assert(seen_upto(d, r0, (p.finished_records - 1) as nat)) by {
            reveal(seen_right);
        }
        lemma_same_seen(d, r0, r, (p.finished_records - 1) as nat);
    }
    assert(facts_given(d, r0, p.sides.ran(), p.load)) by {
        reveal(names_right);
    }
    lemma_same_facts(d, r0, r, p.sides.ran(), p.load);
}

// ---------------------------------------------------------------- What the session takes
/// **What the path's state gives for every run of the path.**
pub proof fn lemma_path_holds<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_state(p, d),
        is_run_of_path(p, d, r),
    ensures
        path_holds(p, d, r),
{
    let (raw, made) = (p.opened.1.raw, p.homes.at_open());
    assert(p.sides.inv() && made_given(raw, r, made)) by {
        reveal(path_state);
        reveal(sides_match_deployment);
        reveal(is_run_of_path);
        lemma_made_given(raw, &p.sides, r, made);
    }
    assert(raw.den() == d && plans_run(d, p.lists.2) && load_plan_only_loads(
        d,
        p.lists.2,
        p.opened.1.load_plan,
    )) by {
        reveal(path_state);
        reveal(lists_right);
        reveal(opened_ok);
    }
    lemma_load_half(p, d, r, p.opened.1.load_plan);
    lemma_seen_half(p, d, r);
    assert(record_ranges_right(
        d,
        raw,
        p.opened.1.load_plan,
        p.homes,
        p.placed,
        p.lists.2,
        (p.pools, p.stores),
    )) by {
        reveal(path_state);
    }
    lemma_homes_half(p, d, r);
    reveal(path_holds);
}

/// **Builds a run of the path**: with the path's own logs, memory and captures, and its records
/// over any trace `r.trace` with any inner values `bodies`. A session chooses the trace, the values
/// and every field that the path does not determine (`ExecutionState::is_run`).
pub proof fn lemma_path_run<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    bodies: BodyValues,
)
    requires
        path_state(p, d),
        r.sid == p.sides.sid() && r.logs == p.sides.logs(),
        r.given == given_of(&p.sides) && r.captured == captures_of(&p.sides),
        r.invocations == written(d, p.lists.2, r.trace, bodies),
    ensures
        is_run_of_path(p, d, r),
{
    assert(plans_run(d, p.lists.2)) by {
        reveal(path_state);
        reveal(lists_right);
    }
    assert(p.sides.inv()) by {
        reveal(path_state);
        reveal(sides_match_deployment);
    }
    p.sides.lemma_logs_are_logs(p.sides.logs());
    lemma_written_shape(d, p.lists.2, r.trace, bodies);
    lemma_records_are_of(p.lists.2, r);
    lemma_steps_written(d, r, p.lists.2, bodies);
    lemma_captures_of(&p.sides, r);
    reveal(is_run_of_path);
}

/// **The converse**: a run of the path has the path's logs, and its records are the path's, written
/// over its own trace with some inner values.
pub proof fn lemma_path_run_written<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
) -> (bodies: BodyValues)
    requires
        path_state(p, d),
        is_run_of_path(p, d, r),
    ensures
        r.sid == p.sides.sid() && r.logs == p.sides.logs() && r.given == given_of(&p.sides),
        plans_run(d, p.lists.2) && r.invocations == written(d, p.lists.2, r.trace, bodies),
{
    assert(p.sides.inv()) by {
        reveal(path_state);
        reveal(sides_match_deployment);
    }
    reveal(is_run_of_path);
    p.sides.lemma_logs_are_logs(r.logs);
    lemma_written_subs(d, r, p.lists.2)
}

/// **Such a run is the session's in the sense of the producer's premises** (`holds_run`), with the
/// lineage `steps` whose first steps it ran.
pub proof fn lemma_path_holds_run<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    steps: &Lineage,
)
    requires
        path_state(p, d),
        is_run_of_path(p, d, r),
        steps.inv() && r.step_graph.steps.is_prefix_of(steps.step_graph().steps)
            && r.step_graph.group == steps.step_graph().group,
        steps.no_group_crosses(r.step_graph.steps.len()),
    ensures
        holds_run(&p.sides, steps, d, r),
{
    lemma_state(p, d);
    lemma_runs_on(p.sides, d);
    reveal(is_run_of_path);
    lemma_holds_run_intro(&p.sides, steps, d, r);
}

/// **Each record's arguments fit its plan**, in every run of the path. The session's clause
/// `records_right` uses this.
pub proof fn lemma_path_args<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_state(p, d),
        is_run_of_path(p, d, r),
    ensures
        records_args_ok(d, r),
{
    assert(args_fit(d, p.lists.2)) by {
        reveal(path_state);
        reveal(lists_right);
    }
    reveal(is_run_of_path);
    lemma_records_are(p.lists.2, r);
    reveal(args_fit);
    lemma_steps_shape(d, r);
    let l = p.lists.2;
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r.invocations[k],
    ) by {
        assert(l[k].plan == r.invocations[k].plan && l[k].args == r.invocations[k].args);
    }
    lemma_records_args_intro(d, r);
}

// ---------------------------------------------------------------- Controls
/// Control: a run with a log that differs from what the handles and the hosts keep is no run
/// of the path.
proof fn lemma_other_log_refused<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        p.sides.inv(),
        r.logs != p.sides.logs(),
    ensures
        !is_run_of_path(p, d, r),
{
    reveal(is_run_of_path);
    if is_run_of_path(p, d, r) {
        p.sides.lemma_logs_are_logs(r.logs);
        p.sides.lemma_logs_are_logs(p.sides.logs());
    }
}

/// Control: a run whose record `k` had other arguments than the path submitted is no run of the
/// path.
proof fn lemma_other_args_refused<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
)
    requires
        0 <= k < r.invocations.len() && k < p.lists.2.len(),
        r.invocations[k].args != p.lists.2[k].args,
    ensures
        !is_run_of_path(p, d, r),
{
    reveal(is_run_of_path);
    if is_run_of_path(p, d, r) {
        lemma_records_are(p.lists.2, r);
        assert(p.lists.2[k].args == r.invocations[k].args);
    }
}

} // verus!
