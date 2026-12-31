//! Controls of `calls_ran`: servers whose own fault would pass as a kernel's miss, and so excuse
//! every word computed from it. Each is refused.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    contract_of, is_host, optimized_graph, plan_unit, unit_host_built,
};
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::kernel_contract::ContractId;
use coral_spec::model::eval::Sem;
use coral_spec::model::graph::ValueId;
use coral_spec::execution::run::{EventRef, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    copies_exact, copy_source, entry, exit, item_count, item_inputs, member_count, member_id,
    member_tensor, members_exact, mirrors_ok, copied_values_exact, numbers_stay, output_nonfinite,
    ports_used, unit_misses,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Scalar, clean, no_codecs};
use coral_spec::execution::memory::{DeviceId, Point};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{holds, point_ok, view_scalar};
use coral_spec::execution::session::{PinnedStartup, SessionTrace};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    calls_ok, copies, copy_alone, kernel_assumption, run_of, execution_assumptions,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{kernel_results_allowed, contract_items_isolated};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::{
    call_ran, calls_ran, entry_fact, entry_int_pre_holds, inputs_named, missing_inputs_explained,
    tainted_before, reads_tainted_value,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::device_assumptions::{
    device_ok, device_safe, unit_ops_agree, contracts_declared,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    event_finished, event_of, finished, logged, op_loads_agree, peer_is_host, unit_engine_built,
    unit_finished, evaluation_context_of,
};
use vstd::prelude::*;

verus! {

/// Unit `u` of invocation `k` is one of a run that the trace can be, among the invocations that
/// were read, and the assumptions about devices, host and kernels hold of the run.
spec fn a_call(t: SessionTrace, w: Served, k: int, u: int) -> bool {
    let r = read_run(t, w).r;
    &&& run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
    &&& 0 <= k < r.invocations.len() && 0 <= u
        < t.opened.d.plans[r.invocations[k].plan as int].units.len()
}

/// What the claim says of that call.
proof fn lemma_claimed_call(t: SessionTrace, w: Served, k: int, u: int)
    requires
        release_claim(t) && a_call(t, w, k, u),
    ensures
        call_ran(t.opened.sem, t.opened.d, read_run(t, w).r, k, u),
{
    assert(run_serves(t, w)) by {
        reveal(release_claim);
    }
    reveal(run_serves);
    reveal(calls_ran);
}

/// Control: **a call that never ended**, as one that was left out: no finished op of the trace is
/// event `j` of the unit. Its items would be missed ones, and each word computed from them excused.
proof fn control_call_never_ran(t: SessionTrace, w: Served, k: int, u: int, j: int)
    requires
        a_call(t, w, k, u),
        0 <= j < contract_of(t.opened.d, read_run(t, w).r.invocations[k].plan, u).events.len(),
        ({
            let ops = read_run(t, w).r.trace.ops;
            forall|i: int|
                0 <= i < ops.len() && #[trigger] ops[i].step == k && ops[i].unit == u
                    && ops[i].local == j ==> !finished(ops[i])
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claimed_call(t, w, k, u);
        reveal(call_ran);
        reveal(unit_finished);
        reveal(event_finished);
        assert(event_finished(read_run(t, w).r, k, u, j));
    }
}

/// Control: **a call that started from a memory without a fact of its contract**, as one whose
/// table names a page past the pool: event `e` asks fact `x` of it, no event before writes a byte
/// of the fact, and it is false there. What a kernel does then no declaration says, so nothing that
/// is trusted of a kernel could be used of the call.
proof fn control_fact_false_at_start(t: SessionTrace, w: Served, k: int, u: int, e: int, x: int)
    requires
        a_call(t, w, k, u),
        ({
            let r = read_run(t, w).r;
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            );
            &&& 0 <= e < c.events.len() && 0 <= x < c.events[e].int_pre.len() && entry_fact(
                c,
                ev.args,
                e,
                c.events[e].int_pre[x],
            )
            &&& !holds(
                no_codecs(),
                entry(ev),
                ev.args,
                IMap::empty(),
                c.events[e].int_pre[x],
                IMap::empty(),
            )
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claimed_call(t, w, k, u);
        reveal(call_ran);
        reveal(entry_int_pre_holds);
    }
}

/// Control: **an invocation that shows no event of a call**: its list of the unit's events is
/// empty, so nothing could be asked of each of them. It is said of `call_ran` alone: a run that a
/// trace can be has every event of its contracts (`run_of`), so no claimed trace has such an
/// invocation.
proof fn control_call_not_recorded(sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        contract_of(d, r.invocations[k].plan, u).events.len() > 0
            && r.invocations[k].units[u].events.len() == 0,
    ensures
        !call_ran(sem, d, r, k, u),
{
    reveal(call_ran);
}

/// Control: **a table that the host built wrong**: the bytes of the unit are the server's own, and
/// value `v` of it is a miss.
proof fn control_host_table_wrong(t: SessionTrace, w: Served, k: int, u: int, v: ValueId)
    requires
        a_call(t, w, k, u),
        ({
            let r = read_run(t, w).r;
            let st = r.invocations[k];
            &&& unit_engine_built(t.opened.d, r, k, u)
            &&& unit_misses(
                t.opened.sem,
                contract_of(t.opened.d, st.plan, u),
                plan_unit(t.opened.d, st.plan, u).binding,
                st.units[u],
                st.names,
            ).contains(v)
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claimed_call(t, w, k, u);
        reveal(call_ran);
    }
}

/// Control: **an infinity that the host made**: the bytes of the unit are the server's own, item
/// `i` of it has all its inputs, each a finite number, and stored one that is not. The words
/// computed from it would be excused as if from a fault.
proof fn control_host_made_infinity(t: SessionTrace, w: Served, k: int, u: int, i: int)
    requires
        a_call(t, w, k, u),
        ({
            let r = read_run(t, w).r;
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            );
            &&& unit_engine_built(t.opened.d, r, k, u) && c.body.len() > 0
            &&& 0 <= i < item_count(entry(ev), ev.args, c)
            &&& item_inputs(t.opened.sem.codecs, entry(ev), ev.args, c, i) is Some
                && output_nonfinite(t.opened.sem.codecs, c, ev, i)
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claimed_call(t, w, k, u);
        reveal(call_ran);
        reveal(numbers_stay);
    }
}

/// Control: **an upload that spoils a number**: the unit's bytes are the server's own, as those of
/// a staged upload are. Member `pt[1]` of item `i` of its port was all finite numbers, and at point
/// `pt` of the output that copies it stands a NaN or an infinity. The unit computes nothing, so
/// nothing of it is a fault; the next kernel would read it and fault.
proof fn control_upload_spoiled(
    t: SessionTrace,
    w: Served,
    k: int,
    u: int,
    i: int,
    o: int,
    pt: Point,
)
    requires
        a_call(t, w, k, u),
        ({
            let r = read_run(t, w).r;
            let (c, ev, cx) = (
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
                t.opened.sem.codecs,
            );
            let p = copy_source(c, o);
            &&& unit_engine_built(t.opened.d, r, k, u)
            &&& 0 <= i < item_count(entry(ev), ev.args, c) && 0 <= o < c.outputs.len() && 0 <= p
                < c.inputs.len()
            &&& point_ok(exit(ev), ev.args, c.outputs[o].view, pt) && pt.len() >= 3 && pt[0] == i
            &&& 0 <= pt[1] < member_count(entry(ev), ev.args, c.inputs[p], i) && member_tensor(
                cx,
                entry(ev),
                ev.args,
                c.inputs[p],
                i,
                pt[1],
            ) is Some
            &&& view_scalar(cx, exit(ev), ev.args, c.outputs[o].view, pt) == Some(Scalar::NonFinite)
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claimed_call(t, w, k, u);
        reveal(call_ran);
        reveal(copied_values_exact);
        let r = read_run(t, w).r;
        assert(copies_exact(
            t.opened.sem.codecs,
            contract_of(t.opened.d, r.invocations[k].plan, u),
            r.invocations[k].units[u],
            i,
        ));
    }
}

/// Control: **a kernel was handed bytes that nobody wrote**: item `i` of the unit found an input
/// missing or not finite, and all that its ports name for it is clean of what earlier calls lost.
/// The item would have faulted, and every word computed from it would be excused. What the call
/// itself lost, or a later one, is no excuse.
proof fn control_unwritten_bytes(t: SessionTrace, w: Served, k: int, u: int, i: int)
    requires
        a_call(t, w, k, u),
        ({
            let r = read_run(t, w).r;
            let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
            let (c, b) = (
                contract_of(t.opened.d, st.plan, u),
                plan_unit(t.opened.d, st.plan, u).binding,
            );
            &&& 0 <= i < item_count(entry(ev), ev.args, c) && item_inputs(
                t.opened.sem.codecs,
                entry(ev),
                ev.args,
                c,
                i,
            ) is None
            &&& forall|p: int, j: int|
                0 <= p < c.inputs.len() && 0 <= j < member_count(entry(ev), ev.args, c.inputs[p], i)
                    ==> match #[trigger] member_id(
                    entry(ev),
                    ev.args,
                    st.names,
                    b.inputs[p],
                    i,
                    j,
                ) {
                    Some(x) => clean(
                        evaluation_context_of(t.opened.sem, t.opened.d, r),
                        tainted_before(t.opened.sem, t.opened.d, r, k, u),
                        x,
                    ),
                    None => true,
                }
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claimed_call(t, w, k, u);
        reveal(call_ran);
        reveal(missing_inputs_explained);
        assert(reads_tainted_value(t.opened.sem, t.opened.d, read_run(t, w).r, k, u, i));
        reveal(reads_tainted_value);
    }
}

/// Control: **another value was named in the place of an input**, as a neighbour's lost one: what
/// operand `a` of body node `bi` reads for item `i` is not the list that the graph gives that node.
/// Or a port is read by nobody, or a mirror names what the port that it copies does not.
proof fn control_other_input_named(
    t: SessionTrace,
    w: Served,
    k: int,
    u: int,
    i: int,
    bi: int,
    a: int,
)
    requires
        a_call(t, w, k, u),
        ({
            let r = read_run(t, w).r;
            let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
            let (c, b) = (
                contract_of(t.opened.d, st.plan, u),
                plan_unit(t.opened.d, st.plan, u).binding,
            );
            ||| 0 <= i < item_count(entry(ev), ev.args, c) && 0 <= bi < c.body.len() && 0 <= a
                < c.body[bi].args.len() && !members_exact(
                evaluation_context_of(t.opened.sem, t.opened.d, r),
                c,
                b,
                ev.args,
                st.names,
                entry(ev),
                i,
                bi,
                a,
            )
            ||| !(ports_used(c) && mirrors_ok(
                optimized_graph(t.opened.d).nodes,
                optimized_graph(t.opened.d).kinds,
                c,
                b,
            ))
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claimed_call(t, w, k, u);
        reveal(call_ran);
        reveal(inputs_named);
    }
}

/// Control: **a kernel that no declaration gives**: unit `u` of plan `p` is not the host's own
/// work, and its contract as this plan runs it is not among the declared ones. No claim is made of
/// such a session, whether the unit ever ran or not.
proof fn control_kernel_undeclared(t: SessionTrace, p: int, u: int)
    requires
        0 <= p < t.opened.d.plans.len() && 0 <= u < t.opened.d.plans[p].units.len()
            && !unit_host_built(t.opened.d, p as nat, u),
        !t.opened.declared.contains((p as nat, t.opened.d.plans[p].units[u].contract)),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        reveal(release_claim);
        reveal(contracts_declared);
    }
}

/// And **nothing is assumed of its devices**: the trusted assumptions hold of any run of it,
/// whatever the devices did, so they give nothing.
proof fn control_undeclared_says_nothing(t: SessionTrace, w: Served, r: Run, p: int, u: int)
    requires
        0 <= p < t.opened.d.plans.len() && 0 <= u < t.opened.d.plans[p].units.len()
            && !unit_host_built(t.opened.d, p as nat, u),
        !t.opened.declared.contains((p as nat, t.opened.d.plans[p].units[u].contract)),
    ensures
        execution_assumptions(t, r) && kernel_assumption(t, r) && kernel_results_allowed(t, w)
            && forall|at: (nat, ContractId)| #[trigger] contract_items_isolated(t, at),
{
    reveal(contracts_declared);
    reveal(kernel_results_allowed);
    reveal(contract_items_isolated);
}

/// Its twin: the same session with that one contract declared, where every other unit was. Now the
/// assumptions say what they say of its devices.
proof fn witness_declared_says_it(t: SessionTrace, r: Run, p: int, u: int)
    requires
        0 <= p < t.opened.d.plans.len() && 0 <= u < t.opened.d.plans[p].units.len(),
        contracts_declared(
            t.opened.d,
            t.opened.declared.insert((p as nat, t.opened.d.plans[p].units[u].contract)),
        ),
    ensures
        ({
            let t2 = SessionTrace {
                opened: PinnedStartup {
                    declared: t.opened.declared.insert(
                        (p as nat, t.opened.d.plans[p].units[u].contract),
                    ),
                    ..t.opened
                },
                ..t
            };
            execution_assumptions(t2, r) && kernel_assumption(t2, r) ==> device_safe(t.opened.d, r)
                && device_ok(t.opened.sem, t.opened.d, r)
        }),
{
}

/// Control: **a call that read other bytes than its invocation says**, as one that ran before the
/// write that it needs: op `i` of the trace is of the unit, and what it loaded is not what the
/// invocation holds there.
proof fn control_call_read_other_bytes(t: SessionTrace, w: Served, k: int, u: int, i: int)
    requires
        a_call(t, w, k, u),
        ({
            let r = read_run(t, w).r;
            0 <= i < r.trace.ops.len() && r.trace.ops[i].step == k && r.trace.ops[i].unit == u
                && !op_loads_agree(r, i)
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claimed_call(t, w, k, u);
        reveal(call_ran);
        reveal(unit_ops_agree);
    }
}

/// Control: **a copy that is not with a host**: an entry of a GPU's log is a copy, and the other
/// end is another GPU's memory. A copy has no kernel's declaration, so its form is all that the
/// claim says of it, and one between two GPUs is outside the form.
proof fn control_copy_with_no_host(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        !is_host(d.devices, dev) && logged(r.logs, dev, n, e),
        copies(event_of(d, r, e).launches) && !peer_is_host(d, event_of(d, r, e).launches[0]),
    ensures
        !calls_ok(d, r),
{
    if calls_ok(d, r) {
        reveal(calls_ok);
        assert(copy_alone(d, r, dev, n, e));
        reveal(copy_alone);
    }
}

} // verus!
