//! Proofs about what `coral_spec::execution::run` defines, and what only they name.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::replay;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use crate::optimization::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::{ev_of, past_run as run_on_past};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::entry_facts_hold_below;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
use vstd::prelude::*;

mod select_proof;
pub(crate) mod serialization;
mod carry_proof;
pub mod staged_tables;
pub mod unfinished_run;
pub mod written;
pub mod plan_edges;
pub mod read_back;
pub mod host_static;
pub mod lone_controls;
pub mod early_part_conflict;
pub mod past_run;
pub mod run_miss;
pub mod meet_proof;
pub mod order_meet_proof;
pub mod emissions_explained;
mod submit;
mod physical_safety;

#[cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec and proof items, erased by plain cargo")
)]
pub use submit::*;
#[cfg(verus_keep_ghost)]
pub use physical_safety::{
    apart_ctx, host_built_given, int_carry_next, lemma_carry_next_from_plans,
    lemma_edge_submission, lemma_hb_submission, lemma_ownership_live, lemma_entry_facts_hold_at,
    lemma_entry_facts_hold_below_smaller, neighbour_args_agree, invocation_physical,
};

verus! {

/// A sealed plan set and a run whose waits point forward give `hb_forward`.
pub proof fn lemma_hb_forward(d: Deployment, r: Run)
    requires
        plans_forward(d),
        fences_forward(r),
    ensures
        hb_forward(d, run_fences(r)),
{
}

/// Serialization: a race-free overlapped trace whose happens-before points forward has the same
/// final memory as its replay in submission order, and every op loads the same bytes in both.
/// Relational contracts need no deterministic re-execution: each op's stored bytes are reused as
/// observed.
pub proof fn theorem_serialization(d: Deployment, fences: Fences, t: DeviceTrace, perm: Seq<nat>)
    requires
        plans_have_contracts(d),
        device_trace_ops_wf(d, t),
        device_trace_wf(t),
        race_free(d, fences, t),
        hb_forward(d, fences),
        serial_perm(t, perm),
    ensures
        replay(t.mem0, permute(t.ops, perm), perm.len()) == device_trace_final(t),
        forall|j: int|
            0 <= j < perm.len() ==> agree_on(
                #[trigger] replay(t.mem0, permute(t.ops, perm), j as nat),
                t.ops[perm[j] as int].event.m0,
                t.ops[perm[j] as int].event.loads,
            ),
{
    serialization::serial::theorem_serialization_proof(d, fences, t, perm);
}

/// The carry rule: a `Stores` fact re-attached by `selects` still holds.
pub proof fn lemma_select(
    cx: CodecEnv,
    m: Mem,
    args0: Args,
    names0: Names,
    v0: View,
    t0: TargetName,
    args1: Args,
    names1: Names,
    v1: View,
    t1: TargetName,
    env: Env,
)
    requires
        holds(cx, m, args0, names0, MemAssert::Stores { view: v0, target: t0 }, env),
        selects(m, args0, names0, v0, t0, args1, names1, v1, t1),
    ensures
        holds(cx, m, args1, names1, MemAssert::Stores { view: v1, target: t1 }, env),
{
    select_proof::lemma_select_proof(cx, m, args0, names0, v0, t0, args1, names1, v1, t1, env);
}

/// An op that stayed inside its contract event made only stores its write views cover
/// (`event_partial_ok`), finished or not.
pub proof fn lemma_op_partial(d: Deployment, r: Run, i: int)
    requires
        0 <= i < r.trace.ops.len(),
        op_event_ok(d, r, i),
    ensures
        event_partial_ok(
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            r.trace.ops[i].event,
        ),
{
}

/// **An op that stayed inside its contract event gives the whole `event_ok`** when it finished, or
/// when its event states no integer fact at its end (then the partial form says all). The consumers
/// that read an op's `int_post` (a source of an integer fact) show it finished: by
/// `invocations_complete`, or by `lemma_post_op_finished` on a live run.
pub proof fn lemma_op_event_full(d: Deployment, r: Run, i: int)
    requires
        0 <= i < r.trace.ops.len(),
        op_event_ok(d, r, i),
        finished(r.trace.ops[i]) || contract_of(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ).events[r.trace.ops[i].local as int].int_post.len() == 0,
    ensures
        event_ok(
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            r.trace.ops[i].event,
        ),
{
    let o = r.trace.ops[i];
    let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    if !finished(o) {
        assert(ints_hold(ae.int_post, o.event.m1, r.invocations[o.step as int].args));
    }
}

/// Every trace op loaded, at its own start memory, the bytes its invocation event's start memory
/// holds there: the invocation side and the device side agree on what was read. It is never
/// assumed: `lemma_loads_agree` proves it from the premises of `lemma_physical_safety`, by the
/// `race_free` which that lemma gives and by `theorem_serialization`.
pub open spec fn loads_agree(d: Deployment, r: Run) -> bool {
    forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step < r.invocations.len()
            && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
            && r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len()
            ==> op_loads_agree(r, i)
}

/// Every trace op stayed inside its contract event at its invocation's arguments.
pub open spec fn ops_event_ok(d: Deployment, r: Run) -> bool {
    forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() ==> event_ok(
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            r.trace.ops[i].event,
        )
}

/// In a run whose invocations all ran to the end, every op's whole event holds at its invocation's
/// arguments.
pub proof fn lemma_ops_event_ok(d: Deployment, r: Run)
    requires
        invocations_args_ok(d, r),
        seal_physical(d),
        device_trace_ok(d, r),
        ops_in_events(d, r),
    ensures
        ops_event_ok(d, r),
{
    reveal(ops_in_events);
    lemma_invocations_complete(d, r, r.invocations.len() - 1);
    lemma_submission_prefix_rules(d, r);
    assert forall|i: int| #![trigger r.trace.ops[i]] 0 <= i < r.trace.ops.len() implies event_ok(
        contract_of(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ).events[r.trace.ops[i].local as int],
        r.invocations[r.trace.ops[i].step as int].args,
        r.trace.ops[i].event,
    ) by {
        assert(op_event_ok(d, r, i));
    }
}

/// `kernel_units_ok` (kernel units) and `host_built_ok` (host-built units) give that every unit
/// kept to its bytes and copied exactly.
pub proof fn lemma_steps_meet(sem: Sem, d: Deployment, r: Run)
    requires
        invocations_args_ok(d, r),
        kernel_units_ok(sem, d, r),
        host_built_ok(sem, d, r),
        loads_agree(d, r),
        invocations_replay(d, r),
        invocations_ok(d, r),
        submission_prefix_rules(d, r),
        invocations_complete(d, r, r.invocations.len() - 1),
    ensures
        forall|k: int|
            0 <= k < r.invocations.len() ==> invocation_framed(sem, d, #[trigger] r.invocations[k]),
{
    reveal(invocation_framed);
    reveal(kernel_units_ok);
    lemma_ops_name_events(d, r);
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_framed(
        sem,
        d,
        #[trigger] r.invocations[k],
    ) by {
        assert forall|u: int| 0 <= u < r.invocations[k].units.len() implies meets_frame(
            contract_of(d, r.invocations[k].plan, u),
            sem.codecs,
            #[trigger] r.invocations[k].units[u],
        ) by {
            lemma_unit_finished(d, r, k, u);
            assert(unit_ops_agree(r, k, u)) by {
                reveal(unit_ops_agree);
            }
            assert(unit_finished(r, k, u));
            if unit_engine_built(d, r, k, u) {
                lemma_meets_split(
                    contract_of(d, r.invocations[k].plan, u),
                    sem,
                    r.invocations[k].units[u],
                );
            }
        }
    }
}

/// A unit of an invocation that ran to the end ran to the end.
pub proof fn lemma_unit_finished(d: Deployment, r: Run, k: int, u: int)
    requires
        invocations_complete(d, r, r.invocations.len() - 1),
        0 <= k < r.invocations.len(),
        0 <= u < r.invocations[k].units.len(),
    ensures
        unit_finished(r, k, u),
{
    reveal(unit_finished);
    reveal(event_finished);
    lemma_invocations_complete(d, r, r.invocations.len() - 1);
    assert forall|j: int|
        0 <= j < r.invocations[k].units[u].events.len() implies #[trigger] event_finished(
        r,
        k,
        u,
        j,
    ) by {
        lemma_event_op(d, r, r.invocations.len() - 1, k, u, j);
        let i = choose|i: int|
            0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
                == u && r.trace.ops[i].local == j;
        assert(r.trace.ops[i].step <= r.invocations.len() - 1);
        assert(finished(r.trace.ops[i]));
    }
}

/// The undivided statement: every leaf value has its length, and every leaf entry assertion holds
/// where it arrives.
pub open spec fn ingress_whole(cx: CodecEnv, d: Deployment, r: Run) -> bool {
    &&& forall|id: ValueId| #[trigger]
        leaf_env(d, r).contains_key(id) ==> ok_value(leaf_env(d, r)[id]).len() == (optimized_graph(
            d,
        ).lens)(id)
    &&& forall|k: int, x: int|
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, r, k)[x],
        ) && arrives(d, r, k, entry_of(d, r, k)[x]) ==> holds(
            cx,
            invocation_entry(#[trigger] r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            entry_of(d, r, k)[x],
            leaf_env(d, r),
        )
}

/// A `Stores` that holds, holds for any values.
proof fn lemma_holds_for(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
    of: spec_fn(ValueId) -> bool,
)
    requires
        a is Stores,
        holds(cx, m, args, names, a, env),
    ensures
        holds_for(cx, m, args, names, a, env, of),
{
}

/// A `Stores` whose every named value is of kind `f` or `h` holds when it holds for both kinds.
proof fn lemma_holds_join(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
    f: spec_fn(ValueId) -> bool,
    h: spec_fn(ValueId) -> bool,
)
    requires
        holds_for(cx, m, args, names, a, env, f),
        holds_for(cx, m, args, names, a, env, h),
        forall|id: ValueId| id.node == assert_node(a) ==> #[trigger] f(id) || h(id),
    ensures
        holds(cx, m, args, names, a, env),
{
}

/// The undivided statement gives any part.
proof fn lemma_whole_part(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    on: spec_fn(GraphNodeId) -> bool,
    of: spec_fn(ValueId) -> bool,
)
    requires
        ingress_whole(cx, d, r),
    ensures
        leaf_ingress_ok(cx, d, r, on, of),
{
    let env = leaf_env(d, r);
    assert forall|k: int, x: int|
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, r, k)[x],
        ) && on(assert_node(entry_of(d, r, k)[x])) && arrives(
            d,
            r,
            k,
            entry_of(d, r, k)[x],
        ) implies holds_for(
        cx,
        invocation_entry(#[trigger] r.invocations[k]),
        r.invocations[k].args,
        r.invocations[k].names,
        entry_of(d, r, k)[x],
        env,
        of,
    ) by {
        lemma_holds_for(
            cx,
            invocation_entry(r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            entry_of(d, r, k)[x],
            env,
            of,
        );
    }
}

/// **The split drops nothing and adds nothing**, whatever `engine_fed` is.
pub proof fn lemma_ingress_parts(cx: CodecEnv, d: Deployment, r: Run)
    ensures
        ingress_ok(cx, d, r) <==> ingress_whole(cx, d, r),
{
    let env = leaf_env(d, r);
    let e = |id: ValueId| !client_value(d, r, id);
    let c = |id: ValueId| client_value(d, r, id);
    if ingress_ok(cx, d, r) {
        assert forall|id: ValueId| #[trigger] env.contains_key(id) implies ok_value(env[id]).len()
            == (optimized_graph(d).lens)(id) by {
            assert(e(id) || c(id));
        }
        assert forall|k: int, x: int|
            0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && is_ingress_assert(
                d,
                #[trigger] entry_of(d, r, k)[x],
            ) && arrives(d, r, k, entry_of(d, r, k)[x]) implies holds(
            cx,
            invocation_entry(#[trigger] r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            entry_of(d, r, k)[x],
            env,
        ) by {
            let (st, a) = (r.invocations[k], entry_of(d, r, k)[x]);
            if input_node(d, assert_node(a)) {
                lemma_holds_join(cx, invocation_entry(st), st.args, st.names, a, env, e, c);
            } else {
                assert forall|id: ValueId| id.node == assert_node(a) implies #[trigger] e(id) by {}
                lemma_holds_join(cx, invocation_entry(st), st.args, st.names, a, env, e, e);
            }
        }
    }
    if ingress_whole(cx, d, r) {
        lemma_whole_part(cx, d, r, |n: GraphNodeId| true, e);
        lemma_whole_part(cx, d, r, |n: GraphNodeId| input_node(d, n), c);
    }
}

/// **The engine half from its plugins' parts**: the weights, and the values the engine fed back
/// into input nodes.
pub proof fn lemma_engine_ingress(cx: CodecEnv, d: Deployment, r: Run)
    requires
        leaf_ingress_ok(
            cx,
            d,
            r,
            |n: GraphNodeId| !input_node(d, n),
            |id: ValueId| !input_node(d, id.node),
        ),
        leaf_ingress_ok(
            cx,
            d,
            r,
            |n: GraphNodeId| input_node(d, n),
            |id: ValueId| input_node(d, id.node) && r.engine_fed.contains(id),
        ),
    ensures
        engine_ingress_ok(cx, d, r),
{
    let env = leaf_env(d, r);
    let w = |id: ValueId| !input_node(d, id.node);
    let f = |id: ValueId| input_node(d, id.node) && r.engine_fed.contains(id);
    let e = |id: ValueId| !client_value(d, r, id);
    assert forall|id: ValueId| #[trigger] env.contains_key(id) && e(id) implies ok_value(
        env[id],
    ).len() == (optimized_graph(d).lens)(id) by {
        assert(w(id) || f(id));
    }
    assert forall|k: int, x: int|
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, r, k)[x],
        ) && arrives(d, r, k, entry_of(d, r, k)[x]) implies holds_for(
        cx,
        invocation_entry(#[trigger] r.invocations[k]),
        r.invocations[k].args,
        r.invocations[k].names,
        entry_of(d, r, k)[x],
        env,
        e,
    ) by {
        let (st, a) = (r.invocations[k], entry_of(d, r, k)[x]);
        let g = if input_node(d, assert_node(a)) {
            f
        } else {
            w
        };
        assert(holds_for(cx, invocation_entry(st), st.args, st.names, a, env, g));
        assert forall|id: ValueId| id.node == assert_node(a) && #[trigger] e(id) implies g(id) by {}
        lemma_holds_widen(cx, invocation_entry(st), st.args, st.names, a, env, g, e);
    }
}

/// `holds_for` depends on `of` only at the assertion's own node.
pub proof fn lemma_holds_widen(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
    g: spec_fn(ValueId) -> bool,
    e: spec_fn(ValueId) -> bool,
)
    requires
        holds_for(cx, m, args, names, a, env, g),
        forall|id: ValueId| id.node == assert_node(a) && #[trigger] e(id) ==> g(id),
    ensures
        holds_for(cx, m, args, names, a, env, e),
{
}

/// The plan-switch rule: a fact reaches step `k` from step `j` (whatever plans they run, for
/// example prefill then decode) exactly when `carried` holds: memory agrees on its whole footprint
/// in between and its names re-attach by `selects` (an integer fact carries verbatim under equal
/// arguments). Nothing else survives a plan switch.
pub proof fn lemma_carry(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    j: int,
    y: int,
    k: int,
    x: int,
    env: Env,
)
    requires
        run_wf(d, r),
        device_trace_wf(r.trace),
        device_trace_submits_ok(d, r),
        0 <= j < k < r.invocations.len(),
        0 <= y < exit_of(d, r, j).len(),
        0 <= x < entry_of(d, r, k).len(),
        carried(d, r, j, y, k, x),
        holds(
            cx,
            invocation_exit(r.invocations[j]),
            r.invocations[j].args,
            r.invocations[j].names,
            exit_of(d, r, j)[y],
            env,
        ),
    ensures
        holds(
            cx,
            invocation_entry(r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            entry_of(d, r, k)[x],
            env,
        ),
{
    carry_proof::lemma_carry_proof(cx, d, r, j, y, k, x, env);
}

/// Occurrences `e` and `e2` were handed to one stream of `dev`.
#[verifier::opaque]
pub open spec fn one_line(r: Run, dev: DeviceId, e: EventRef, e2: EventRef) -> bool {
    exists|n: int, n2: int| #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, dev, n2, e2) && entry_stream(
            r.logs[dev][n],
        ) == entry_stream(r.logs[dev][n2])
}

/// Two trace ops have a part on GPU `dev`, on two streams of it: a step's call, and a copy that may
/// run beside it.
// verus-lint: allow(no-new-open-spec-theorems): two memberships and one opaque word, which each reader takes apart
pub open spec fn two_lines(d: Deployment, r: Run, i: int, i2: int, dev: DeviceId) -> bool {
    &&& !is_host(d.devices, dev) && !one_line(
        r,
        dev,
        op_ref(r.trace.ops[i]),
        op_ref(r.trace.ops[i2]),
    )
    &&& parts(d, r, op_ref(r.trace.ops[i])).contains(dev) && parts(
        d,
        r,
        op_ref(r.trace.ops[i2]),
    ).contains(dev)
}

/// **Side by side in one graph**: occurrences `e` and `e2` of one invocation stand in one entry of
/// the log of GPU `dev`, and the plan orders neither before the other. A graph keeps the plan's
/// order of its calls and no more, so the two may run at one time.
// verus-lint: allow(no-new-open-spec-theorems): opaque: one quantifier; a proof reveals it
#[verifier::opaque]
pub open spec fn side_by_side(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    e: EventRef,
    e2: EventRef,
) -> bool {
    e != e2 && e.step == e2.step && !plan_ordered(d, r, e, e2) && exists|n: int| #[trigger]
        logged(r.logs, dev, n, e) && logged(r.logs, dev, n, e2)
}

/// The plan's order of two events, one way or the other, has no direction.
pub proof fn lemma_plan_ordered_sym(d: Deployment, r: Run, e: EventRef, e2: EventRef)
    ensures
        plan_ordered(d, r, e, e2) == plan_ordered(d, r, e2, e),
{
    reveal(plan_ordered);
}

/// Nor has standing side by side.
pub proof fn lemma_side_by_side_sym(d: Deployment, r: Run, dev: DeviceId, e: EventRef, e2: EventRef)
    ensures
        side_by_side(d, r, dev, e, e2) == side_by_side(d, r, dev, e2, e),
{
    reveal(side_by_side);
    lemma_plan_ordered_sym(d, r, e, e2);
}

/// The runner's order on one device (what the engine shows; one log per host, and a replay whose
/// edges keep the plan's order of its events): two trace ops that have a part on one host, or on
/// one stream of a GPU, are joined by happens-before, the earlier occurrence's first, whether they
/// are of one invocation or of two. Of two on two streams of a GPU it says nothing (`two_lines`):
/// what they may not do is `cross_stream_conflict_free`'s to say. Nor of two that stand side by
/// side in one graph (`side_by_side`): that they race nowhere is the plan's own conflict check
/// (`graphs_apart`).
#[verifier::opaque]
pub open spec fn parts_ordered(d: Deployment, r: Run) -> bool {
    forall|i: int, i2: int, dev: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && ref_lt(
            op_ref(r.trace.ops[i]),
            op_ref(r.trace.ops[i2]),
        ) && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(dev) && #[trigger] parts(
            d,
            r,
            op_ref(r.trace.ops[i2]),
        ).contains(dev) && !two_lines(d, r, i, i2, dev) && !side_by_side(
            d,
            r,
            dev,
            op_ref(r.trace.ops[i]),
            op_ref(r.trace.ops[i2]),
        ) ==> hb(d, run_fences(r), r.trace, i, i2)
}

/// **The parts of collectives are in one line on each GPU**: a copy that runs concurrently with a
/// step is one launch (`at_most_two_streams`), so of two collectives neither is one; and the plan
/// orders any two that share a GPU (`joints_ordered`), so none runs side by side with another in a
/// graph.
#[verifier::opaque]
pub open spec fn joints_in_line(d: Deployment, r: Run) -> bool {
    forall|i: int, i2: int, dev: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && ev_of(d, r, i).launches.len()
            > 1 && ev_of(d, r, i2).launches.len() > 1 ==> !#[trigger] two_lines(d, r, i, i2, dev)
            && !side_by_side(d, r, dev, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]))
}

/// **Two calls that stand side by side in one graph race nowhere**, each read on its own past;
/// conditional, as `cross_stream_conflict_free` is. No engine owes it: the plan's conflict check
/// gives it once op `n` and each op before it met its facts (`lemma_graphs_apart`).
#[verifier::opaque]
pub open spec fn graphs_apart(d: Deployment, r: Run) -> bool {
    let p = run_on_past(d, r);
    forall|i: int, n: int, x: Addr|
        0 <= i < r.trace.ops.len() && 0 <= n < r.trace.ops.len() && i != n && started_by(d, p, i, n)
            && ops_unordered(d, p, i, n) && side_by_side(
            d,
            r,
            x.device,
            op_ref(r.trace.ops[i]),
            op_ref(r.trace.ops[n]),
        ) && entry_facts_hold_below(d, p, n + 1) && unordered_ops_apart_before(d, p, n)
            && #[trigger] contract_consults(d, p, i).contains(x) && #[trigger] contract_consults(
            d,
            p,
            n,
        ).contains(x) ==> !contract_writes(d, p, i).contains(x) && !contract_writes(
            d,
            p,
            n,
        ).contains(x)
}

/// **As far as op `n` the run is in order**: every op below `n` met its integer facts on its own
/// past, and no two calls race that may have started before `n`.
// verus-lint: allow(no-new-open-spec-theorems): two opaque words up to one op
pub open spec fn in_order_before(d: Deployment, r: Run, n: int) -> bool {
    entry_facts_hold_below(d, run_on_past(d, r), n) && unordered_ops_apart_before(
        d,
        run_on_past(d, r),
        n,
    )
}

/// **What runs concurrently with a step names none of its bytes** (the engine's; conditional, as
/// `host_built_given` is). Let op `n` and an op `i` that may have started before it stand on two
/// streams of one GPU, and let nothing order them. Then neither writes a byte of that GPU which the
/// other's contract names, each on its own past.
///
/// It is asked once op `n` and each op before it met its facts and no two that had started before
/// `n` race. Which pages a step names is in words of its table, and only then is it known that
/// those are the words which were sent.
#[verifier::opaque]
pub open spec fn cross_stream_conflict_free(d: Deployment, r: Run) -> bool {
    let p = run_on_past(d, r);
    forall|i: int, n: int, x: Addr|
        0 <= i < r.trace.ops.len() && 0 <= n < r.trace.ops.len() && i != n && started_by(d, p, i, n)
            && ops_unordered(d, p, i, n) && two_lines(d, r, i, n, x.device)
            && entry_facts_hold_below(d, p, n + 1) && unordered_ops_apart_before(d, p, n)
            && #[trigger] contract_consults(d, p, i).contains(x) && #[trigger] contract_consults(
            d,
            p,
            n,
        ).contains(x) ==> !contract_writes(d, p, i).contains(x) && !contract_writes(
            d,
            p,
            n,
        ).contains(x)
}

/// Trace op `i` touches host buffer `b` of its plan's frame or states a fact about it (writing it
/// when `w`), and `x` is a byte of the buffer's whole range at its invocation's arguments.
pub open spec fn op_host_buffer(
    d: Deployment,
    r: Run,
    i: int,
    b: BufferId,
    w: bool,
    x: Addr,
) -> bool {
    let o = r.trace.ops[i];
    let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    let f = d.plans[o.plan as int].frame;
    &&& f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b))
    &&& (event_touches(ae, b) || event_states(ae, b)) && (w ==> event_writes_buffer(ae, b))
    &&& buffer_bytes(r.invocations[o.step as int].args, f, b).contains(x)
}

/// The host chain rule over whole buffers (what the runner shows from its waits: fill, upload,
/// readback and host read of a slot or outbox, chained): two trace ops of different invocations
/// that touch host buffers whose whole ranges share a byte, one of them writing its buffer, are
/// joined by happens-before, the earlier invocation's op first. Whole buffers, not the bytes a
/// memory word picks, so it holds at any memory.
#[verifier::opaque]
pub open spec fn host_buffers_ordered(d: Deployment, r: Run) -> bool {
    forall|i: int, i2: int, b: BufferId, b2: BufferId, w: bool, w2: bool, x: Addr|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && r.trace.ops[i].step
            < r.trace.ops[i2].step && (w || w2) && #[trigger] op_host_buffer(d, r, i, b, w, x)
            && #[trigger] op_host_buffer(d, r, i2, b2, w2, x) ==> hb(
            d,
            run_fences(r),
            r.trace,
            i,
            i2,
        )
}

/// **Refused: a base off by 128.** A device buffer whose base is 128 past a multiple of 256 breaks
/// `buffers_aligned_in_allocations`.
pub proof fn lemma_given_refuses_misaligned(d: Deployment, r: Run, k: int, b: BufferId)
    requires
        0 <= k < r.invocations.len(),
        is_placed_device_buffer(d, r, k, b),
        r.invocations[k].args.base[b].offset % 256 == 128,
    ensures
        !buffers_aligned_in_allocations(d, r),
{
    reveal(buffers_aligned_in_allocations);
    reveal(bases_aligned);
    let args = r.invocations[k].args;
    assert(args.base[b] == args.base[b]);
}

/// **Refused: a buffer past its allocation, or across two allocations that touch.** A device buffer
/// that reaches past the end of every given allocation that holds its first byte breaks
/// `buffers_aligned_in_allocations`; two touching allocations are not one.
pub proof fn lemma_given_refuses_outside(d: Deployment, r: Run, k: int, b: BufferId)
    requires
        0 <= k < r.invocations.len(),
        is_placed_device_buffer(d, r, k, b),
        ({
            let f = d.plans[r.invocations[k].plan as int].frame;
            let args = r.invocations[k].args;
            let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
            let (dev, lo, hi) = (
                args.base[b].device,
                args.base[b].offset,
                args.base[b].offset + (e - a),
            );
            forall|g: int|
                0 <= g < r.given.len() && r.given[g].0 == dev && r.given[g].1 <= lo ==> r.given[g].1
                    + r.given[g].2 < hi
        }),
    ensures
        !buffers_aligned_in_allocations(d, r),
{
    reveal(buffers_aligned_in_allocations);
    reveal(in_one_allocation);
}

/// A served run carries every integer entry fact after invocation 0 from an earlier exit fact:
/// `runtime_ok`'s `entry_sourced` gives it, since an integer fact is no ingress and only invocation
/// 0 takes startup facts.
pub proof fn lemma_reachable_int_carry(sem: Sem, d: Deployment, r: Run)
    requires
        reachable(sem, d, r),
    ensures
        int_carry_ok(d, r),
{
    reveal(reachable);
    assert forall|k: int, x: int|
        0 < k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && !((#[trigger] entry_of(
            d,
            r,
            k,
        )[x]) is Stores) implies exists|j: int, y: int|
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k, x) by {
        assert(entry_sourced(d, r, k, x));
        emissions_explained::points::lemma_entry_int(d, r, k, x);
    }
}

// ---------------------------------------------------------------- Serving refinement and fault
// containment, and physical safety
/// **One valuation for all emissions** explains the optimized graph against the run's taint, the
/// values of the items that faulted or missed (so every leaf equals the actual client input or
/// pinned weight, and every other value that is no fault is related to its actual inputs, prior
/// outputs included). It names the value of every emission, and gives it the emitted result
/// whenever its dependency cone holds no fault and no miss (`run_miss::lemma_clean_taint`).
///
/// `declared`: the contracts that are vouched for, and every unit runs one of them, but one whose
/// launches are all a host's (`contracts_declared`). What is trusted of devices and kernels stands
/// inside `reachable`, and it is asked only under that line, as in the claim
/// (`execution_assumptions`, `kernel_assumption`).
pub proof fn theorem_serve(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    declared: ISet<(nat, ContractId)>,
    r: Run,
)
    requires
        seal_data(d, pe),
        policy_env_ok(pe),
        env_matches(pe, sem),
        contracts_declared(d, declared),
        contracts_declared(d, declared) ==> reachable(sem, d, r),
    ensures
        serve_holds(sem, d, r),
{
    emissions_explained::serve_holds::lemma_serve_holds(pe, sem, d, r);
}

/// **Physical safety**: on every float bit pattern (no valuation, finiteness, fault or selection
/// premise), over the device trace (the ops the GPU runs; `device_trace_submits_ok` makes them
/// exactly the submitted events): every executed event had its integer precondition and valid,
/// initialized index words in every read and write view, stayed inside the plan's allocated buffer
/// bytes (so an index one past a pool is refused), framed untouched memory, and no two conflicting
/// accesses were unordered.
///
/// `declared` as in `theorem_serve`: what is trusted of the devices is asked only under it.
pub proof fn theorem_physical_safety(d: Deployment, declared: ISet<(nat, ContractId)>, r: Run)
    requires
        seal_physical(d),
        run_wf(d, r),
        contracts_declared(d, declared),
        contracts_declared(d, declared) ==> device_trace_ok(d, r),
        ops_in_events(d, r),
        startup_ints_ok(d, r),
        invocations_args_ok(d, r),
        int_carry_ok(d, r),
        unordered_invocations_disjoint(d, r),
    ensures
        physical_safety_holds(d, r),
{
    lemma_physical_safety(d, r);
    reveal(physical_safety_holds);
}

/// The same for a proof below the claim, which has what is trusted of the devices from its own
/// caller.
pub proof fn lemma_physical_safety(d: Deployment, r: Run)
    requires
        seal_physical(d),
        run_wf(d, r),
        device_trace_ok(d, r),
        ops_in_events(d, r),
        startup_ints_ok(d, r),
        invocations_args_ok(d, r),
        int_carry_ok(d, r),
        unordered_invocations_disjoint(d, r),
    ensures
        forall|i: int|
            #![trigger r.trace.ops[i]]
            0 <= i < r.trace.ops.len() ==> {
                let o = r.trace.ops[i];
                let se = o.event;
                let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
                let args = r.invocations[o.step as int].args;
                &&& ints_hold(ae.int_pre, se.m0, args)
                &&& views_defined(se.m0, args, ae.reads)
                &&& views_defined(se.m0, args, ae.writes)
                &&& se.loads.subset_of(frame_bytes(d, o.plan, args))
                &&& se.stores.subset_of(frame_bytes(d, o.plan, args))
                &&& same_outside(se.m0, se.m1, se.stores)
            },
        race_free(d, run_fences(r), r.trace),
{
    physical_safety::lemma_physical_safety_holds(d, r);
}

} // verus!
