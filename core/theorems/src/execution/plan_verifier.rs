//! Proofs about what `coral_spec::execution::plan_verifier` defines, and what only they name.
//! `lemma_compose` composes `lemma_unit_step` along the unit order.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
use coral_spec::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
use crate::optimization::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use vstd::prelude::*;

pub(crate) mod compose_proof;
mod device_examples;
mod device_proof;
mod misnamed_refused;

verus! {

/// The exec mirror of `stream_cap()`, for the plan verifier (one source of truth, next to the spec
/// constant).
pub const STREAM_CAP_EXEC: u64 = 64;

/// The exec mirror equals the spec constant.
pub proof fn lemma_stream_cap_exec()
    ensures
        STREAM_CAP_EXEC as nat == stream_cap(),
{
}

/// One event stays within its buffers, from `plan_accesses_safe`.
pub proof fn lemma_events_within_buffers(d: Deployment, q: nat, u: int, j: int, args: Args, m: Mem)
    requires
        plan_accesses_safe(d),
        args_ok(d, q, args),
        0 <= u < d.plans[q as int].units.len(),
        0 <= j < contract_of(d, q, u).events.len(),
        ints_hold(contract_of(d, q, u).events[j].int_pre, m, args),
    ensures
        views_footprint(m, args, contract_of(d, q, u).events[j].reads).subset_of(
            frame_bytes(d, q, args),
        ),
        views_write_bytes(m, args, contract_of(d, q, u).events[j].writes).subset_of(
            frame_bytes(d, q, args),
        ),
        views_defined(m, args, contract_of(d, q, u).events[j].reads),
        views_defined(m, args, contract_of(d, q, u).events[j].writes),
{
    reveal(plan_accesses_safe);
    assert(event_within_buffers(d, q, u, j, args, m));
}

/// From `plan_accesses_safe`: an event writes no table that an unordered event's facts read.
pub proof fn lemma_unordered_spare_index_words(
    d: Deployment,
    q: nat,
    args: Args,
    u: int,
    j: int,
    u2: int,
    j2: int,
    m1: Mem,
    m2: Mem,
)
    requires
        plan_accesses_safe(d),
        args_ok(d, q, args),
        plan_unordered(d, q, u, j, u2, j2),
        facts_place(contract_of(d, q, u).events[j], m1, args),
    ensures
        views_write_bytes(m1, args, contract_of(d, q, u).events[j].writes).disjoint(
            pre_tables(m2, args, contract_of(d, q, u2).events[j2]),
        ),
        views_write_bytes(m1, args, contract_of(d, q, u).events[j].writes).disjoint(
            asserts_footprint(m2, args, contract_of(d, q, u2).events[j2].int_post),
        ),
{
    reveal(plan_accesses_safe);
    assert(spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2));
}

/// From `plan_accesses_safe`: two unordered events have no conflicting data accesses.
pub proof fn lemma_unordered_writes_disjoint(
    d: Deployment,
    q: nat,
    args: Args,
    u: int,
    j: int,
    u2: int,
    j2: int,
    m1: Mem,
    m2: Mem,
)
    requires
        plan_accesses_safe(d),
        args_ok(d, q, args),
        plan_unordered(d, q, u, j, u2, j2),
        facts_place(contract_of(d, q, u).events[j], m1, args),
        facts_place(contract_of(d, q, u2).events[j2], m2, args),
    ensures
        views_write_bytes(m1, args, contract_of(d, q, u).events[j].writes).disjoint(
            views_footprint(m2, args, contract_of(d, q, u2).events[j2].reads),
        ),
        views_write_bytes(m1, args, contract_of(d, q, u).events[j].writes).disjoint(
            views_write_bytes(m2, args, contract_of(d, q, u2).events[j2].writes),
        ),
{
    reveal(plan_accesses_safe);
    assert(writes_disjoint_from(d, q, args, u, j, u2, j2, m1, m2));
}

/// An event touches every buffer it accesses, or states a fact about it.
pub proof fn lemma_access_touches(e: AtomicEvent, b: BufferId)
    requires
        event_accesses(e, b),
    ensures
        event_touches(e, b) || event_states(e, b),
{
    reveal(event_accesses);
    if exists|k: int|
        0 <= k < e.reads.len() && (cells_in((#[trigger] e.reads[k]).cells, b) || view_loads(
            e.reads[k],
            b,
        )) {
        let k = choose|k: int|
            0 <= k < e.reads.len() && (cells_in((#[trigger] e.reads[k]).cells, b) || view_loads(
                e.reads[k],
                b,
            ));
        lemma_view_accessed(e.reads[k], b);
    } else if !event_states(e, b) {
        let k = choose|k: int|
            0 <= k < e.writes.len() && (cells_in((#[trigger] e.writes[k]).write_units, b)
                || view_loads(e.writes[k], b));
        lemma_view_accessed(e.writes[k], b);
    }
}

/// An event accesses what it touches, or states a fact about, where a read view has a cell wherever
/// it has a write unit, and a write view a write unit wherever it has a cell. (A write view's cells
/// say how the stored element decodes, and no byte moves through them.)
pub proof fn lemma_touch_accesses(e: AtomicEvent, b: BufferId)
    requires
        event_touches(e, b) || event_states(e, b),
        forall|k: int|
            0 <= k < e.reads.len() && cells_in((#[trigger] e.reads[k]).write_units, b) ==> cells_in(
                e.reads[k].cells,
                b,
            ),
        forall|k: int|
            0 <= k < e.writes.len() && cells_in((#[trigger] e.writes[k]).cells, b) ==> cells_in(
                e.writes[k].write_units,
                b,
            ),
    ensures
        event_accesses(e, b),
{
    reveal(event_accesses);
    if !event_states(e, b) {
        if exists|k: int| 0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b) {
            let k = choose|k: int| 0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b);
            lemma_view_parts(e.reads[k], b);
            assert(cells_in(e.reads[k].cells, b) || view_loads(e.reads[k], b));
        } else {
            let k = choose|k: int|
                0 <= k < e.writes.len() && view_touches(#[trigger] e.writes[k], b);
            lemma_view_parts(e.writes[k], b);
            assert(cells_in(e.writes[k].write_units, b) || view_loads(e.writes[k], b));
        }
    }
}

/// What an event of a contract accesses, the contract's unit touches: so a pointer that lies in a
/// buffer its own event accesses (`event_launches_ok`) lies in one that the unit touches, and to
/// ask for the event's own access is the stronger demand.
pub proof fn lemma_access_unit(k: KernelContract, j: int, b: BufferId)
    requires
        0 <= j < k.events.len(),
        event_accesses(k.events[j], b),
    ensures
        unit_touches(k, b),
{
    lemma_access_touches(k.events[j], b);
    reveal(unit_touches);
}

/// A view that touches a buffer has a cell or a write unit there, or loads an index word of it.
proof fn lemma_view_parts(v: View, b: BufferId)
    requires
        view_touches(v, b),
    ensures
        cells_in(v.cells, b) || cells_in(v.write_units, b) || view_loads(v, b),
{
}

/// A view touches the buffers of its cells and write units, and the ones it loads index words from.
proof fn lemma_view_accessed(v: View, b: BufferId)
    requires
        cells_in(v.cells, b) || cells_in(v.write_units, b) || view_loads(v, b),
    ensures
        view_touches(v, b),
{
    if cells_in(v.cells, b) {
        let c = choose|c: int| 0 <= c < v.cells.len() && (#[trigger] v.cells[c]).buffer == b;
        assert(cells_touch(v.cells, b));
    } else if cells_in(v.write_units, b) {
        let c = choose|c: int|
            0 <= c < v.write_units.len() && (#[trigger] v.write_units[c]).buffer == b;
        assert(cells_touch(v.write_units, b));
    } else if exists|k: int|
        0 <= k < v.cells.len() && affine_uses_buffer((#[trigger] v.cells[k]).offset, b) {
        assert(cells_touch(v.cells, b));
    } else if exists|k: int|
        0 <= k < v.write_units.len() && affine_uses_buffer(
            (#[trigger] v.write_units[k]).offset,
            b,
        ) {
        assert(cells_touch(v.write_units, b));
    }
}

/// An event with one launch takes part on exactly that launch's device.
pub proof fn lemma_one_launch_one_part(e: AtomicEvent, dev: DeviceId)
    requires
        e.launches.len() == 1,
    ensures
        launched_on(e, dev) <==> dev == e.launches[0].device,
{
    if launched_on(e, dev) {
        let l = choose|l: int|
            0 <= l < e.launches.len() && (#[trigger] e.launches[l]).device == dev;
        assert(l == 0);
    }
}

/// **Every byte a met event loads or stores is on a device it may touch**, for every argument the
/// plan's frame admits.
pub proof fn lemma_event_on_devices(
    d: Deployment,
    q: nat,
    args: Args,
    e: AtomicEvent,
    se: EventExecution,
    x: Addr,
)
    requires
        args_ok(d, q, args),
        event_on_devices(d.plans[q as int].frame, e),
        event_ok(e, args, se),
        ints_hold(e.int_pre, se.m0, args),
    ensures
        se.loads.contains(x) || se.stores.contains(x) ==> may_touch(e, x.device),
{
    device_proof::lemma_event_devices(d, q, args, e, se, x);
}

/// **A byte an integer fact's footprint covers, at any memory, is a byte of a buffer the fact
/// loads, on that buffer's base device.**
pub proof fn lemma_fact_byte_buffer(m: Mem, args: Args, a: MemAssert, x: Addr) -> (b: BufferId)
    requires
        footprint(m, args, a).contains(x),
    ensures
        fact_loads(a, b),
        args.base.contains_key(b),
        x.device == args.base[b].device,
{
    device_proof::lemma_fact_device(m, args, a, x)
}

/// **Every byte an event's contract names is on a device it may touch**, at any memory, for every
/// argument the plan's frame admits: its read views' footprint, its write views' bytes and index
/// words, and its `int_pre` and `int_post` footprints. A byte takes its device from its buffer's
/// base, never from a word, so no memory value moves it to another device. (The base of
/// `contracts_apart`'s proof from one stream per device.)
pub proof fn lemma_contract_bytes_on_devices(
    d: Deployment,
    q: nat,
    args: Args,
    e: AtomicEvent,
    m: Mem,
    x: Addr,
)
    requires
        args_ok(d, q, args),
        event_on_devices(d.plans[q as int].frame, e),
    ensures
        views_footprint(m, args, e.reads).contains(x) || views_write_bytes(
            m,
            args,
            e.writes,
        ).contains(x) || views_index_words(args, e.writes).contains(x) || asserts_footprint(
            m,
            args,
            e.int_pre,
        ).contains(x) || asserts_footprint(m, args, e.int_post).contains(x) ==> may_touch(
            e,
            x.device,
        ),
{
    device_proof::lemma_contract_bytes_devices(d, q, args, e, m, x);
}

/// Plans whose collectives all run on the devices `on`, one launch on each, keep the rule. With
/// `on` empty: plans of no collective.
pub proof fn lemma_comms_whole(d: Deployment, on: ISet<DeviceId>)
    requires
        forall|q: nat, u: int, j: int| #[trigger]
            plan_event(d, q, u, j) && q < d.plans.len() ==> {
                let e = contract_of(d, q, u).events[j];
                one_launch_each(e) && (event_comm(e) is Some ==> forall|x: DeviceId| #[trigger]
                    launched_on(e, x) <==> on.contains(x))
            },
    ensures
        collectives_call_every_device(d),
{
    reveal(collectives_call_every_device);
    reveal(same_devices);
}

/// An event of at most one launch has no two on one device.
pub proof fn lemma_lone_launch(e: AtomicEvent)
    requires
        e.launches.len() <= 1,
    ensures
        one_launch_each(e),
{
    reveal(one_launch_each);
}

/// Views that load no index word (`view_loads`: a guard's, or a cell's or write unit's offset's)
/// read none at any arguments.
pub proof fn lemma_no_index_words(vs: Seq<View>)
    requires
        forall|k: int, b: BufferId| 0 <= k < vs.len() ==> !#[trigger] view_loads(vs[k], b),
    ensures
        forall|args: Args, x: Addr| !#[trigger] views_index_words(args, vs).contains(x),
{
    assert forall|args: Args, x: Addr| !#[trigger] views_index_words(args, vs).contains(x) by {
        if views_index_words(args, vs).contains(x) {
            let k = choose|k: int|
                0 <= k < vs.len() && #[trigger] view_index_words(args, vs[k]).contains(x);
            device_proof::lemma_index_word_loaded(args, vs[k], x);
        }
    }
}

/// The data check plus the library soundness premise give the full seal.
pub proof fn lemma_seal_split(pe: SemanticsEnv, d: Deployment)
    requires
        seal_data(d, pe),
        policy_env_ok(pe),
    ensures
        seal(pe.policy, d),
{
}

/// What must hold of a deployment before it serves: its rewrite certificate is admissible for the
/// reference graph under `p` (`certificate_admissible`), and its plans are sound (their bindings,
/// where each fact that a unit needs comes from, their devices and communicators, and which
/// accesses may overlap).
pub open spec fn seal(p: OperatorSemantics, d: Deployment) -> bool {
    &&& certificate_admissible(d.reference_graph, d.cert, p)
    &&& plans_have_contracts(d)
    &&& plans_forward(d)
    &&& plans_closed(d)
    &&& bindings_static_ok(d)
    &&& reaching_defs_ok(d)
    &&& devices_ok(d)
    &&& events_touch_own_devices(d)
    &&& plan_accesses_safe(d)
    &&& joints_plain(d)
    &&& collectives_call_every_device(d)
}

/// Each of the first `n` units was given what `env` says of the values that the graph names for it.
#[verifier::opaque]
pub open spec fn inputs_before(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    n: int,
) -> bool {
    forall|u: int|
        0 <= u < n ==> inputs_hold(
            cx,
            entry(#[trigger] st.units[u]),
            st.args,
            st.names,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            env,
        )
}

/// **What the invocation was given and stored**: at each unit's entry the places that its ports
/// read hold what `env` says of the values the graph names for them, and at its exit the places
/// that it stored hold what `env` says of those. A `Fault` says nothing of a place.
#[verifier::opaque]
pub open spec fn invocation_matches_env(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
) -> bool {
    &&& inputs_before(cx, d, st, env, st.units.len() as int)
    &&& outputs_before(cx, d, st, env, st.units.len() as int)
}

/// `mk` has the marks of each unit of the invocation.
#[verifier::opaque]
pub open spec fn invocation_has(sem: Sem, d: Deployment, st: PlanInvocation, mk: Marks) -> bool {
    forall|u: int| 0 <= u < st.units.len() ==> #[trigger] unit_has(sem, d, st, u, mk)
}

/// `mk` has the marks of unit `u`.
#[verifier::opaque]
pub open spec fn unit_has(sem: Sem, d: Deployment, st: PlanInvocation, u: int, mk: Marks) -> bool {
    has_marks(
        true,
        sem,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.units[u],
        st.names,
        mk,
    )
}

/// The valuation after the first `n` units.
pub open spec fn fold_env(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env0: Env,
    n: nat,
) -> Env
    decreases n,
{
    if n == 0 {
        env0
    } else {
        extend_at(
            true,
            w,
            plan_unit(d, st.plan, n - 1),
            contract_of(d, st.plan, n - 1),
            st.units[n - 1],
            st.names,
            fold_env(w, d, st, env0, (n - 1) as nat),
        )
    }
}

/// The valuation after every unit of the step.
pub open spec fn invocation_env(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env0: Env,
) -> Env {
    fold_env(w, d, st, env0, st.units.len())
}

/// No value any unit defines is in `env0`.
pub open spec fn invocation_fresh(d: Deployment, st: PlanInvocation, env0: Env) -> bool {
    forall|u: int, id: ValueId|
        0 <= u < st.units.len() && #[trigger] defines(
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        ) ==> !env0.contains_key(id)
}

/// Every instantiated value at a padding step is in `env` (a padding value is zero by definition
/// and stored nowhere, so the run's valuation names it from the start: `leaf_env`, with which the
/// proof of `theorem_serve` begins, holds them).
pub open spec fn pads_present(w: EvaluationContext, env: Env) -> bool {
    forall|id: ValueId|
        #![trigger instantiated(w.operator_graph, w.step_graph, id)]
        instantiated(w.operator_graph, w.step_graph, id) && is_pad(
            w.operator_graph,
            w.step_graph,
            id.step,
        ) ==> env.contains_key(id)
}

/// Composition: if `seal` succeeds and every unit keeps to its contract's bytes and copies exactly,
/// the step satisfies the execution plan's composed contract: from the entry assertions to the exit
/// assertions, extending the valuation by exactly the step's values.
pub proof fn lemma_compose(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
)
    requires
        seal(w.policy, d),
        w.operator_graph == optimized_graph(d),
        step_graph_wf(w.step_graph),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        invocation_names_ok(w, d, st),
        invocation_framed(sem_of(w), d, st),
        explains_named(w, mk, env0),
        entry_holds(w.codecs, d, st, env0),
        invocation_fresh(d, st, env0),
        invocation_has(sem_of(w), d, st, mk),
        pads_present(w, env0),
    ensures
        env0.submap_of(invocation_env(w, d, st, env0)),
        explains_named(w, mk, invocation_env(w, d, st, env0)),
        exit_holds(w.codecs, d, st, invocation_env(w, d, st, env0)),
        invocation_matches_env(w.codecs, d, st, invocation_env(w, d, st, env0)),
{
    compose_proof::compose_top::lemma_compose_top(w, d, st, mk, env0);
}

/// Composition, per unit: under `lemma_compose`'s premises, every unit's entry valuation
/// (`fold_env`) holds its inputs, the unit's integer preconditions held, its binding is valid, and
/// the valuation explains the optimized graph.
pub proof fn lemma_compose_units(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
)
    requires
        seal(w.policy, d),
        w.operator_graph == optimized_graph(d),
        step_graph_wf(w.step_graph),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        invocation_names_ok(w, d, st),
        invocation_framed(sem_of(w), d, st),
        explains_named(w, mk, env0),
        entry_holds(w.codecs, d, st, env0),
        invocation_fresh(d, st, env0),
        invocation_has(sem_of(w), d, st, mk),
        pads_present(w, env0),
    ensures
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] inputs_hold(
                w.codecs,
                entry(st.units[u]),
                st.args,
                st.names,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                fold_env(w, d, st, env0, u as nat),
            ),
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] all_int_pre(
                contract_of(d, st.plan, u),
                st.units[u],
            ),
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] binding_ok(
                w,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.args,
                st.names,
                entry(st.units[u]),
            ),
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] explains_named(
                w,
                mk,
                fold_env(w, d, st, env0, u as nat),
            ),
{
    compose_proof::compose_top::lemma_compose_units(w, d, st, mk, env0);
}

} // verus!
