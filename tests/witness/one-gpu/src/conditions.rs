//! **The conditions of the assumptions, shown true of the example's run** (`conditions_met`). Two
//! of the claim's assumptions, `device_safe` and `host_memory_truthful`, promise something only of
//! a run in which the engine kept its rules. Of another run they hold and say nothing. So the
//! result names those conditions, and this file shows the ones that read the run alone.
#[cfg(verus_keep_ghost)]
use super::like::*;
#[cfg(verus_keep_ghost)]
use super::plans::*;
#[cfg(verus_keep_ghost)]
use super::rules::lemma_op_done;
#[cfg(verus_keep_ghost)]
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::stated::lemma_decides_in_past;
#[cfg(verus_keep_ghost)]
use super::world::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::control::PageReusePolicy,
    coral_runtime_execution::session::concurrent_copies::{
        lemma_pages_waited_on_one_stream, lemma_pages_waited, pages_waited,
    },
    coral_runtime_execution::session::log_order_facts::log_order_facts,
    coral_runtime_execution::session::opened::leaf_shapes,
    coral_runtime_execution::session::opened_ok::ctx_of,
    coral_runtime_execution::session::path::{ends_kept::lemma_handed_len, groups::path_state},
    coral_runtime_execution::session::producer::{lemma_duties_met, plans_accepted, ran_physical},
    coral_runtime_execution::session::rules::copy_stream::lemma_off_step_stream_item,
    coral_runtime_execution::session::session_run::session_runs,
    coral_runtime_runner::runner::order::two_queues::off_step_stream,
    coral_runtime_execution::session::step_records::{
        lemma_in_turn_added, lemma_in_turn_none, steps_in_turn,
    },
    coral_runtime_execution::session::upload_checks::entries_checked,
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_ir::plugin::decode::DecodeSpec,
    coral_runtime_plugin::plugin::serving::seal::declared_of,
    coral_runtime_plugin::plugin::backend::Backend,
    coral_runtime_plugin::plugin::checkpoint::CheckpointFormat,
    super::host::{lemma_range, work_of},
    coral_runtime_plugin::plugin::request_map::steps_lone,
    coral_runtime_plugin::plugin::StepRule,
    coral_spec::model::graph::{StepGraph, StepId},
    super::deploy::one_d,
    super::env::one_env,
    super::fit::lemma_no_copy_plan,
    super::fits::lemma_runs_on,
    super::is_run::OneParts,
    super::linked::{OneLinked, OneOps, OneRule},
    super::opens::{lemma_no_kinds, startup_is, Opens},
    super::path_run::{run_subs, submitted},
    coral_runtime_session::execution_state::built_of::{lemma_steps_count, steps_count},
    super::sealed::lemma_startup_gives,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    host_entries_own, host_works_in_views, names_honest, source_byte, source_contract_unwritten,
    sources_apart, HostWorkEntry,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::{lemma_apart_all, lemma_graphs_apart};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_buffers_have_one_use;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **What the assumptions about `r` ask before they promise anything**: the engine's duties; every
/// op's integer facts, read of each op on its own past, and no two calls that race there; and, of
/// the host's work `ran`, that each buffer of the host has one use, each entry of a host row is
/// that row's own event, and the work kept to the bytes that its event names. The last lines are
/// what `host_memory_truthful` asks before it says that a fill's source held the bytes that the row
/// names: each name has one content, no slot lies over one, and no event that the fill does not
/// come before may write one.
pub open spec fn conditions_met(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& engine_duties(d, r)
    &&& entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int)
        && unordered_ops_apart_before(d, past_run(d, r), r.trace.ops.len() as int)
    &&& host_buffers_have_one_use(d) && host_entries_own(d, r) && host_works_in_views(d, r, ran)
    &&& names_honest(ran) && sources_apart(ran) && sources_unwritten(d, r, ran)
}

/// The third of them, of the op of every entry of a host row.
pub open spec fn sources_unwritten(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|x: DeviceId, n: int, i: int|
        is_host(d.devices, x) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            x,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((x, n)) ==> source_contract_unwritten(d, r, ran[(x, n)], i)
}

/// The bytes that the contract of op `j` may write are its slot's, at any memory, so also read on
/// its own past; and no slot that an event writes is a name's.
proof fn lemma_writes_no_name(d: Deployment, r: Run, j: int, k: nat, a: Addr)
    requires
        runs_on(d) && run_like(r),
        0 <= j < r.trace.ops.len() && k < n_records(),
        contract_writes(d, past_run(d, r), j).contains(a),
    ensures
        !in_slot(a, name_slot(k)),
{
    let (i, p) = (j as nat, past_run(d, r));
    lemma_op_done(j);
    lemma_op_event(i);
    lemma_event_in(d, r, i);
    assert(p.trace.ops[j] == past_op(d, r, j));
    lemma_event_bytes(d, i, p.trace.ops[j].event.m0);
    assert(stores_of(i).contains(a));
}

/// **No event writes a name that a fill read.**
proof fn lemma_sources_unwritten(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        runs_on(d) && run_like(r) && ran_fits(r, ran),
    ensures
        sources_unwritten(d, r, ran),
{
    assert forall|x: DeviceId, n: int, i: int|
        is_host(d.devices, x) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            x,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((x, n)) implies source_contract_unwritten(d, r, ran[(x, n)], i) by {
        let j = i as nat;
        lemma_op_done(i);
        lemma_like_entry(r, x, n, ref_of(j));
        lemma_event_at(j);
        assert(ran[(x, n)] == work_of(j)) by {
            reveal(ran_fits);
        }
        reveal(source_contract_unwritten);
        assert forall|j2: int, a: Addr|
            0 <= j2 < r.trace.ops.len() && #[trigger] source_byte(ran[(x, n)], a) is Some implies !(
        #[trigger] contract_writes(d, past_run(d, r), j2).contains(a)) by {
            let k = record_of(j);
            lemma_range(name_slot(k));
            assert(in_slot(a, name_slot(k)));
            if contract_writes(d, past_run(d, r), j2).contains(a) {
                lemma_writes_no_name(d, r, j2, k, a);
            }
        }
    }
}

/// **Every op's integer facts hold on its own past.**
pub proof fn lemma_ints_met(d: Deployment, r: Run)
    requires
        runs_on(d) && run_like(r),
    ensures
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int),
{
    let p = past_run(d, r);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_entry_facts_hold(
        d,
        p,
        i,
    ) by {
        let j = i as nat;
        lemma_op_done(i);
        lemma_op_event(j);
        lemma_event_in(d, r, j);
        lemma_decides_in_past(d, r, i);
        assert(p.trace.ops[i] == past_op(d, r, i));
        assert(event_right(d, j)) by {
            assert(j < n_events());
        }
        reveal(event_right);
        assert(ints_hold(event_in(d, j).int_pre, p.trace.ops[i].event.m0, run_args(record_of(j))));
    }
    reveal(entry_facts_hold_below);
}

/// **The session `x` was opened by `o`**, a startup of this deployment: its plans were opened with
/// what `o` was, it has `o`'s rule, row shape and load plan, and the declared contracts are the
/// ones that the library's kernels and the copies give.
pub open spec fn opened_by<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    x: OneParts<P, B, W>,
    o: Opens<'a, F, B>,
) -> bool {
    let (v, rule, from) = (o.served(), o.step_rule(), o.opened_from());
    &&& startup_is(o)
    &&& x.path.opened.1 == ctx_of(
        v,
        from.load_plan,
        (
            <OneRule as DecodeSpec<OneOps>>::links(<OneRule as DecodeSpec<OneOps>>::words(&rule)),
            leaf_shapes::<OneOps, OneRule>(rule, from.row_shape),
        ),
    )
    &&& x.startup.d == v.d() && x.startup.pe == v.pe() && x.startup.rule == rule
        && x.startup.row_shape == from.row_shape
    &&& x.startup.plan == from.load_plan && x.startup.declared == declared_of::<OneLinked>(v.raw())
}

/// How many steps the records before record `k` run.
spec fn steps_before(k: nat) -> nat {
    steps_count(run_subs().take(k as int))
}

/// Record `k` adds its own.
proof fn lemma_steps_next(k: nat)
    requires
        k < n_records(),
    ensures
        steps_before(k + 1) == steps_before(k) + run_invocation(k).steps.len(),
{
    let l = run_subs().take((k + 1) as int);
    lemma_steps_count(l);
    assert(l.drop_last() =~= run_subs().take(k as int));
    assert(l.last() == submitted(k));
}

/// **The steps of record `k` are numbered on from those of the records before it**, one or several,
/// and its names are of no later step.
proof fn lemma_record_numbers(k: nat)
    requires
        k < n_records(),
    ensures
        run_invocation(k).steps.len() > 0,
        forall|i: int|
            0 <= i < run_invocation(k).steps.len() ==> #[trigger] run_invocation(k).steps[i]
                == StepId((steps_before(k) + i) as nat),
        forall|key: ItemKey| #[trigger]
            run_names(k).contains_key(key) ==> run_names(k)[key].0 < steps_before(k + 1),
    decreases k,
{
    lemma_steps_next(k);
    if k == 0 {
        lemma_steps_count(run_subs().take(0));
    } else {
        let j = (k - 1) as nat;
        lemma_record_numbers(j);
        lemma_steps_next(j);
        assert(run_invocation(j).steps[0] == StepId(steps_before(j)));
    }
}

/// The first `k` records of `r`, with their steps.
spec fn first_records(r: Run, k: nat) -> Run {
    Run {
        step_graph: StepGraph {
            steps: Seq::new(steps_before(k), |i: int| r.step_graph.steps[i]),
            ..r.step_graph
        },
        invocations: r.invocations.take(k as int),
        ..r
    }
}

/// The first `n` records run their steps in turn, and name no later one.
proof fn lemma_in_turn_upto(r: Run, n: nat)
    requires
        steps_like(r) && n <= n_records(),
        // Each step is computed alone, so each record runs its groups whole.
        steps_lone(r.step_graph) && steps_before(n) <= r.step_graph.steps.len(),
    ensures
        steps_in_turn(first_records(r, n)),
    decreases n,
{
    if n == 0 {
        lemma_steps_count(run_subs().take(0));
        lemma_in_turn_none(first_records(r, 0));
    } else {
        let k = (n - 1) as nat;
        lemma_steps_next(k);
        lemma_in_turn_upto(r, k);
        lemma_record_numbers(k);
        assert(first_records(r, n).invocations.last() == run_invocation(k));
        reveal(steps_lone);
        assert forall|i: int| 0 <= i < steps_before(n) implies (#[trigger] first_records(
            r,
            n,
        ).step_graph.steps[i]).last == StepId(i as nat) by {
            assert(first_records(r, n).step_graph.steps[i] == r.step_graph.steps[i]);
        }
        lemma_in_turn_added(first_records(r, k), first_records(r, n));
    }
}

/// So do all of them, in a run that has as many steps as they run.
proof fn lemma_in_turn(r: Run)
    requires
        steps_like(r) && r.step_graph.steps.len() == steps_count(run_subs()) && steps_lone(
            r.step_graph,
        ),
    ensures
        steps_in_turn(r),
{
    let n = n_records();
    assert(run_subs().take(n as int) =~= run_subs());
    lemma_in_turn_upto(r, n);
    assert(first_records(r, n).step_graph.steps =~= r.step_graph.steps && r.invocations.take(
        n as int,
    ) =~= r.invocations);
}

/// **The run has the session's structure**, and each host read waited for its plan's readback.
proof fn lemma_structure<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    x: OneParts<P, B, W>,
    o: Opens<'a, F, B>,
    w: Served,
)
    requires
        path_state(x.path, one_d()) && x.engine_right() && x.is_run(w) && w.d == one_d(),
        opened_by(x, o) && x.path.lists.2 == run_subs() && steps_like(w.r),
    ensures
        session_runs(x.producer_session_parts(), one_env(), one_d(), w.r) && log_order_facts(
            x.producer_session_parts(),
            w.r,
        ),
{
    hide(one_d);
    x.lemma_steps_there(w);
    lemma_no_kinds(x.startup.rule);
    x.lemma_steps_lone(w);
    lemma_in_turn(w.r);
    x.lemma_session_runs(w);
    assert(input_bounds_ok(o.served().raw())) by {
        reveal(plans_accepted);
    }
    x.lemma_reads_waited(w);
}

/// **No entry of the example's run stands beside the steps**: none of its records is of a plan that
/// copies, so each entry is on the steps' queue.
proof fn lemma_none_off_step_stream<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
)
    requires
        path_state(x.path, one_d()) && x.path.lists.2 == run_subs() && x.path.opened.1.raw.den()
            == one_d(),
        session_runs(x.producer_session_parts(), one_env(), one_d(), w.r),
    ensures
        pages_waited(one_d(), w.r),
{
    hide(one_d);
    let (d, r, h) = (one_d(), w.r, x.producer_session_parts());
    x.lemma_producer_session_parts();
    lemma_handed_len(x.path, d);
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n
            < r.logs[dev].len() implies !off_step_stream(#[trigger] r.logs[dev][n]) by {
        if off_step_stream(r.logs[dev][n]) {
            let qi = lemma_off_step_stream_item(h, one_env(), r, dev, n);
            assert(h.lists.2[qi.0] == submitted(qi.0 as nat));
            lemma_no_copy_plan(x.path, qi.0 as nat);
        }
    }
    lemma_pages_waited_on_one_stream(d, r);
}

/// **The conditions hold of the session's run**, by the engine's own lemma about its rules
/// (`producer::lemma_duties_met`): the rows are shown first, whatever the conditions, and from
/// them, the path's invariant and verified startup the engine shows that it kept its rules.
pub proof fn lemma_conditions<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    x: OneParts<P, B, W>,
    o: Opens<'a, F, B>,
    w: Served,
)
    requires
        path_state(x.path, one_d()) && x.engine_right() && x.is_run(w) && w.d == one_d(),
        opened_by(x, o) && x.path.lists.2 == run_subs(),
        run_like(w.r) && ran_fits(w.r, x.path.sides.ran()) && ran_physical(
            x.producer_session_parts(),
            one_d(),
            w.r,
        ),
        // Each entry is its plan's call, and the host's work kept to its events' bytes.
        submitted_launches_ok(one_d(), w.r) && entries_checked(one_d(), w.r),
        host_works_in_views(one_d(), w.r, x.path.sides.ran()),
    ensures
        conditions_met(one_d(), w.r, x.path.sides.ran()),
{
    hide(one_d);
    let (d, r, h) = (one_d(), w.r, x.producer_session_parts());
    x.lemma_producer_session_parts();
    lemma_runs_on();
    lemma_structure(x, o, w);
    lemma_startup_gives(o, x.path.opened.1.raw, r);
    assert(events_touch_own_devices(d)) by {
        reveal(seal_physical);
    }
    x.lemma_open_rules(w);
    lemma_duties_met(h, one_env(), d, r, last_record());
    lemma_ints_met(d, r);
    lemma_none_off_step_stream(x, w);
    lemma_pages_waited(d, r);
    lemma_graphs_apart(d, r);
    lemma_apart_all(d, r, r.trace.ops.len() as int);
    x.lemma_sources(w);
    lemma_sources_unwritten(d, r, x.path.sides.ran());
}

} // verus!
